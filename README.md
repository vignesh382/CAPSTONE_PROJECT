# Handwritten Text Recognition (HTR) using CRNN

## 📌 Project Overview
This project implements a Handwritten Text Recognition (HTR) system using a deep learning approach.  
It uses a CRNN (Convolutional Recurrent Neural Network) model to recognize handwritten words from images.

The system takes an image as input and outputs the predicted text.

---

## 🧠 Model Architecture
The model consists of three main components:

1. CNN (Convolutional Neural Network)  
   Extracts features from the input image.

2. RNN (BiLSTM Layers)  
   Captures sequential dependencies in the features.

3. CTC Loss (Connectionist Temporal Classification)  
   Used for sequence prediction without exact alignment.

---

## 📂 Project Structure

HTR_Project/
│
├── dataset/
│   └── iam_words/
│       ├── words/
│       └── words.txt
│
├── static/
├── templates/
│   └── index.html
│
├── app.py
├── model.py
├── train_model.py
├── utils.py
├── extract_dataset.py
├── requirements.txt
└── README.md

---

## ⚙️ Setup Instructions

### 1. Clone the Repository
git clone <repository_link>  
cd HTR_Project  

### 2. Install Dependencies
pip install -r requirements.txt  

### 3. Prepare Dataset
- Download IAM dataset  
- Place it inside: dataset/iam_words/  
- Make sure folders and words.txt exist  

Run dataset extraction:
python extract_dataset.py  

---

## 🚀 Training the Model

Run:
python train_model.py  

Before running, ensure:
- Dataset path is correct  
- Images are properly loaded  
- No missing files  

---

## 🌐 Running the Web Application

Run:
python app.py  

Open browser:
http://127.0.0.1:5000/  

Upload an image and check prediction.

---

## ⚠️ Common Issues & Fixes

1. No samples loaded  
- Check dataset path  
- Ensure images exist  

2. Image loading error (cv2.imread failed)  
- Incorrect file paths  
- Missing image files  

3. Height mismatch error in model  
- Ensure image height is resized to 32  
- Verify CNN pooling layers  

---

## 🛠 Technologies Used

- Python  
- PyTorch  
- OpenCV  
- Flask  

---

## 📈 Future Improvements

- Improve model accuracy  
- Add sentence recognition  
- Deploy as a web service  
- Improve UI  

---

## 🙌 Acknowledgement

IAM Handwriting Dataset is used for training.

---

## 👤 Author

Vignesh K V  
B.Sc Computer Science (AI & Data Science)
