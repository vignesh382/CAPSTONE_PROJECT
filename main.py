from modules.preprocessing import preprocess_image
from modules.ocr_engine import extract_text
import cv2
import pytesseract
import numpy as np
import streamlit as st
from PIL import Image
import os

# Uncomment and set path if you are on Windows
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Streamlit app setup
st.set_page_config(page_title="Handwritten Text Recognition", page_icon="📝", layout="centered")
st.title("📝 HANDWRITTEN TEXT RECOGNITION")
st.write("Upload an image containing handwritten text to extract and convert it into editable text.")

# File upload
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read image
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_container_width=True)

    # Convert to OpenCV format
    img_cv = np.array(img)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    # Enhance low contrast / light handwriting
    gray = cv2.convertScaleAbs(gray, alpha=1.3, beta=10)  # Brightness + contrast improvement

    # Preprocessing
    gray = cv2.medianBlur(gray, 3)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    st.image(thresh, caption="Preprocessed Image", use_container_width=True)

    # OCR recognition (Improved)
    with st.spinner("Recognizing text..."):
        # Resize and blur for better recognition
        processed = cv2.resize(thresh, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        processed = cv2.GaussianBlur(processed, (3, 3), 0)

        # Use advanced OCR configuration
        custom_config = r'--oem 3 --psm 6 -l eng'
        extracted_text = pytesseract.image_to_string(processed, config=custom_config)

    # Display results
    st.subheader("📄 EXTRACTED TEXT:")
    st.write(extracted_text if extracted_text.strip() else "NO READABLE TEXT FOUND.")

    # Ensure output directory exists
    os.makedirs("output", exist_ok=True)

    # Save to file
    output_path = "output/recognized_text.txt"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(extracted_text)

    # Download option
    st.download_button(
        label="📥 DOWNLOAD RECOGNIZED TEXT",
        data=extracted_text,
        file_name="recognized_text.txt",
        mime="text/plain"
    )

    st.success("✅ TEXT SUCCESSFULLY EXTRACTED AND SAVED!")

# Footer / Developer Information
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; background-color: #f5f5f5; padding: 10px; 
                border-radius: 10px; margin-top: 20px; font-size: 14px;'>
        <p style='margin: 0; font-weight: bold;'>CAPSTONE PROJECT – HANDWRITTEN TEXT RECOGNITION</p>
        <p style='margin: 0;'>DEVELOPED BY: <b>VIGNESH K V</b></p>
        <p style='margin: 0;'>DEPARTMENT OF COMPUTER SCIENCE</p>
        <p style='margin: 0;'><b>SREE NARAYANA GURU COLLEGE, COIMBATORE</b></p>
    </div>
    """,
    unsafe_allow_html=True
)