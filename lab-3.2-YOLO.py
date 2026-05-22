import streamlit as st
import torch
from PIL import Image

st.title("YOLO Object Detection")
st.write("Upload an image and the model will try to detect objects in it.")


def load_model():
    return torch.hub.load("ultralytics/yolov5","yolov5s",pretrained=True,trust_repo=True,)
model = load_model()


uploaded_file = st.file_uploader(
    "Upload an image",
    type=["png", "jpg", "jpeg"]
)


if uploaded_file is not None:
    
    image = Image.open(uploaded_file).convert("RGB")

    
    st.subheader("Original Image")
    st.image(image, use_container_width=True)

    
    results = model(image)

    #boundary boxes drawn
    results.render()
    detected_image = Image.fromarray(results.ims[0])

    
    st.subheader("Detected Objects")
    st.image(detected_image, use_container_width=True)

    
    st.subheader("Detection Details")
    st.dataframe(results.pandas().xyxy[0])
