import streamlit as st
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
    # Load YOLOv8
    yolo_model = YOLO("yolov8n.pt")

    # Load BLIP
    blip_processor = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    blip_model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    return yolo_model, blip_processor, blip_model


with st.spinner("Loading AI models into memory... Please wait."):
    yolo_model, blip_processor, blip_model = load_models()

# ----------------------------------------------------
# File Upload
# ----------------------------------------------------
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Read uploaded image
    image = Image.open(uploaded_file).convert("RGB")

    # Display uploaded image
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Analyze Image"):

        caption_col, detection_col = st.columns(2)

        # ------------------------------------------------
        # BLIP Caption
        # ------------------------------------------------
        with caption_col:
            st.subheader("📝 Image Caption")

            with st.spinner("Generating description..."):
                inputs = blip_processor(image, return_tensors="pt")
                output = blip_model.generate(**inputs)
                caption = blip_processor.decode(
                    output[0],
                    skip_special_tokens=True
                )

            st.success(caption.capitalize())

        # ------------------------------------------------
        # YOLO Detection
        # ------------------------------------------------
        with detection_col:
            st.subheader("🔍 Object Detection")

            with st.spinner("Detecting objects..."):

                img_array = np.array(image)

                results = yolo_model(img_array)

                result = results[0]

                # Draw bounding boxes
                annotated_frame = result.plot()

                # Convert BGR -> RGB (No OpenCV)
                annotated_frame_rgb = annotated_frame[:, :, ::-1]

            st.image(
                annotated_frame_rgb,
                caption="Detected Objects",
                use_container_width=True
            )

            if len(result.boxes) > 0:

                counts = {}

                for box in result.boxes:
                    class_id = int(box.cls[0])
                    class_name = yolo_model.names[class_id]
                    counts[class_name] = counts.get(class_name, 0) + 1

                st.write("### Detected Objects")

                for obj, count in counts.items():
                    st.write(f"• **{obj.capitalize()}** : {count}")

            else:
                st.info("No objects detected.")
