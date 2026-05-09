# 🩺 Pneumonia Detection AI & Medical Web Application

An end-to-end medical artificial intelligence system designed to automate the diagnosis of Pneumonia from Chest X-Ray images. This project leverages Deep Learning (ResNet) and provides a professional, interactive web application for healthcare professionals and users to easily analyze medical imagery, manage patient records, and generate clinical reports.

## 🌟 Key Features

Our system transforms raw machine learning models into a production-ready medical tool:

- **AI-Powered Diagnostics:** Instantly predicts the presence of Pneumonia from chest X-rays (JPG, JPEG, PNG) using a pre-trained ResNet deep learning model.
- **Explainable AI (Grad-CAM):** Demystifies the AI's "Black Box" by generating visual heatmaps. It highlights the exact regions of the lungs (opacities, fluid) that the model focused on to make its diagnosis.
- **Automated Medical Reports:** Generates downloadable, hospital-grade PDF Medical Reports containing the patient's information, AI diagnosis, confidence scores, embedded X-rays, and customized clinical recommendations.
- **Patient Registry Dashboard:** Includes an integrated SQLite database to securely save, search, and track past patient predictions and confidence scores over time.
- **Interactive UI Enhancements:** Features real-time image brightness and contrast adjustments and a session history gallery for quick side-by-side comparison.

## 🛠️ Technology Stack

- **Frontend & Web App:** Streamlit
- **Machine Learning & AI:** Python, TensorFlow, Keras (ResNet Architecture)
- **Computer Vision:** OpenCV, PIL (Pillow)
- **Database:** SQLite3
- **PDF Generation:** FPDF2
- **Training Environment:** Google Colab GPU & TensorBoard

## 🚀 How to Run Locally

1. **Clone this repository** to your local machine.
2. **Create and activate a virtual environment** (recommended).
3. **Install the required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Run the Streamlit web application:**
   ```bash
   streamlit run xray_web.py
   ```
5. **Open the provided URL** (usually `http://localhost:8501`) in your web browser.

## 📊 The Dataset & Training

The AI was trained on a dataset containing 5,863 X-ray images (JPEG) categorized into two classes: **Pneumonia** and **Normal**. 

Chest X-ray images (anterior-posterior) were obtained from pediatric patients between the ages of one to five years old, sourced from the Guangzhou Women and Children’s Medical Center. Prior to training, all chest radiographs underwent quality control screening. Expert physicians graded the images for diagnosis, with a third expert reviewing the evaluation set to account for grading errors.

- **Dataset Source:** Available on Kaggle: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia)

## 🏆 Achievement & Motivation

The motivation behind this project is to leverage artificial intelligence to aid healthcare professionals in providing timely and accurate treatment. The developed system successfully distinguishes between normal lungs and pneumonia on chest X-ray images, serving as a powerful prototype for biomedical imaging applications.

**Dataset Credit:** Kermany, Daniel; Zhang, Kang; Goldbaum, Michael (2018), "Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification", Mendeley Data, V2, doi: 10.17632/rscbjbr9sj.2
