import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from transformers import BlipProcessor, BlipForConditionalGeneration

st.set_page_config(page_title="AI Vision Toolkit", page_icon="👁️")

st.title("👁️ AI Vision Toolkit")
st.write("Upload an image to generate a natural caption and detect specific objects simultaneously.")

# ----------------------------------------------------
# Model Loading (Cached for Performance)
# ----------------------------------------------------
@st.cache_resource
def load_models():
    # Load YOLOv8 for Object Detection
    yolo_model = YOLO("yolov8n.pt")
    
    # Load BLIP for Image Captioning
    blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    
    return yolo_model, blip_processor, blip_model

with st.spinner("Loading AI models into memory... Please wait."):
    yolo_model, blip_processor, blip_model = load_models()

# ----------------------------------------------------
# UI / File Uploader
# ----------------------------------------------------
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # Convert uploaded file to PIL Image
    image = Image.open(uploaded_file).convert("RGB")
    
    # Display the original image
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Analyze Image"):
        # Create two visual columns for the output results
        caption_col, detection_col = st.columns(2)
        
        # --- 1. GENERATE CAPTION (BLIP) ---
        with caption_col:
            st.subheader("📝 Image Caption")
            with st.spinner("Generating description..."):
                inputs = blip_processor(image, return_tensors="pt")
                out = blip_model.generate(**inputs)
                caption = blip_processor.decode(out[0], skip_special_tokens=True)
            
            st.info(f"**Description:** {caption.capitalize()}.")

        # --- 2. DETECT OBJECTS (YOLOv8) ---
        with detection_col:
            st.subheader("🔍 Object Detection")
            with st.spinner("Analyzing objects..."):
                # Convert PIL image to OpenCV format (numpy array)
                img_array = np.array(image)
                
                # Run YOLOv8 inference
                results = yolo_model(img_array)
                result = results[0]
                
                # Plot bounding boxes (returns BGR numpy array)
                annotated_frame = result.plot()
                
                # Convert BGR back to RGB for Streamlit
                annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                
            # Display processed image
            st.image(annotated_frame_rgb, caption="Detected Objects Map", use_container_width=True)
            
            # Display detailed breakdown list
            if len(result.boxes) > 0:
                counts = {}
                for box in result.boxes:
                    class_id = int(box.cls[0])
                    class_name = yolo_model.names[class_id]
                    counts[class_name] = counts.get(class_name, 0) + 1
                
                # Format counts into a clean text display
                st.write("**Detected Breakdown:**")
                for obj, count in counts.items():
                    st.write(f"- {obj.capitalize()}: **{count}**")
            else:
                st.write("_No explicit objects isolated._")
