
import streamlit as st

st.set_page_config(page_title="Pneumonia Detection System", page_icon="🩺", layout="wide")

st.markdown("""
<style>
    .main-title {
        font-size: 45px;
        font-weight: 800;
        color: #1e3a8a;
        text-align: center;
        margin-bottom: 10px;
    }
    .sub-text {
        font-size: 18px;
        color: #4b5563;
        text-align: center;
        margin-bottom: 40px;
    }
</style>
""", unsafe_allow_html=True)

import tensorflow as tf
import cv2
from PIL import Image, ImageOps, ImageEnhance
import numpy as np
import datetime
import os
import sqlite3
import tempfile
from fpdf import FPDF

def create_pdf_report(patient_name, timestamp, prediction, confidence, img_original, img_heatmap, brightness, contrast):
    pdf = FPDF()
    pdf.add_page()
    
    pdf.set_font("Helvetica", 'B', 16)
    pdf.cell(0, 10, "Pneumonia Detection AI - Medical Report", border=0, align='C', new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)
    
    pdf.set_font("Helvetica", '', 12)
    pdf.cell(0, 8, f"Date & Time: {timestamp}", border=0, new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Patient Name/ID: {patient_name if patient_name else 'Not Provided'}", border=0, new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Image Settings: Brightness ({brightness}x), Contrast ({contrast}x)", border=0, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)
    
    pdf.set_font("Helvetica", 'B', 14)
    pdf.cell(0, 10, "Diagnosis Results:", border=0, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", '', 12)
    pdf.cell(0, 8, f"AI Prediction: {prediction}", border=0, new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Confidence Score: {confidence:.2f}%", border=0, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(10)
    
    pdf.set_font("Helvetica", 'B', 14)
    pdf.cell(0, 10, "Medical Imaging & AI Heatmap:", border=0, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_orig:
        img_original.save(tmp_orig.name)
        orig_path = tmp_orig.name
        
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_heat:
        img_heatmap.save(tmp_heat.name)
        heat_path = tmp_heat.name
        
    y_pos = pdf.get_y()
    pdf.image(orig_path, x=15, y=y_pos, w=80)
    pdf.image(heat_path, x=110, y=y_pos, w=80)
    
    pdf.set_y(y_pos + 85)
    pdf.set_font("Helvetica", 'I', 10)
    pdf.set_x(15)
    pdf.cell(80, 10, "Original X-Ray", border=0, align='C')
    pdf.set_x(110)
    pdf.cell(80, 10, "AI Focus Area (Grad-CAM)", border=0, align='C', new_x="LMARGIN", new_y="NEXT")
    
    pdf.ln(5)
    pdf.set_font("Helvetica", 'B', 14)
    pdf.cell(0, 10, "Clinical Recommendations & Next Steps:", border=0, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", '', 11)
    
    if "PNEUMONIA" in prediction.upper():
        recommendations = [
            "- Urgent Medical Review: Please consult a physician or pulmonologist immediately for a formal diagnosis.",
            "- Further Testing: A doctor may recommend blood tests, a sputum test, or a CT scan to determine the exact cause (viral vs bacterial).",
            "- Treatment: Do not self-medicate. A doctor will prescribe antibiotics (if bacterial) or antiviral/symptomatic treatment (if viral).",
            "- Rest & Hydration: Ensure adequate rest and fluid intake to help your body recover."
        ]
    else:
        recommendations = [
            "- Routine Follow-up: No significant signs of pneumonia were detected in this scan.",
            "- Symptom Monitoring: If you are experiencing symptoms like chronic cough, fever, or shortness of breath, please consult a doctor as other conditions may not be visible on this X-Ray.",
            "- Preventive Care: Maintain a healthy lifestyle, stay vaccinated (e.g., flu, pneumococcal), and avoid smoking."
        ]
        
    for rec in recommendations:
        pdf.multi_cell(0, 6, txt=rec)
        pdf.ln(2)
    
    try:
        os.remove(orig_path)
        os.remove(heat_path)
    except:
        pass
        
    return bytes(pdf.output())

def init_db():
    conn = sqlite3.connect('patients.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT,
            timestamp TEXT,
            prediction TEXT,
            confidence REAL
        )
    ''')
    conn.commit()
    conn.close()

init_db()

if "history" not in st.session_state:
    st.session_state.history = []


@st.cache_resource(show_spinner=False)
def load_model():
    # Newer Keras versions may fail to deserialize/compile legacy losses stored in .hdf5.
    # For inference we only need the model weights + architecture, so skip compilation.
    model = tf.keras.models.load_model("model/xray_model.hdf5", compile=False)
    return model


with st.spinner('Model is being loaded...'):
    model = load_model()

# Sidebar Setup
st.sidebar.title("🩺 Control Panel")
st.sidebar.info("Upload a chest X-ray image and the AI model will predict if it shows signs of Pneumonia.")

st.sidebar.markdown("---")
st.sidebar.subheader("Quick Test (Sample Images)")
sample_choice = st.sidebar.selectbox("Choose a sample image:", ["None", "Normal Sample", "Pneumonia Sample"])

st.sidebar.markdown("---")
st.sidebar.subheader("Image Enhancements")
brightness = st.sidebar.slider("Brightness", 0.5, 2.0, 1.0)
contrast = st.sidebar.slider("Contrast", 0.5, 2.0, 1.0)

st.sidebar.markdown("---")
st.sidebar.write("**Supported Formats:** JPG, JPEG, PNG")
st.sidebar.write("**Model Classes:** NORMAL, PNEUMONIA")

# Main Page Header
st.markdown("<div class='main-title'>Pneumonia Identification System</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-text'>An AI-powered tool for assisting in the detection of pneumonia from chest X-rays.</div>", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["🩺 AI Analysis", "🏥 Patient Registry Dashboard"])

with tab2:
    st.markdown("### 🏥 Patient Database Registry")
    search_query = st.text_input("🔍 Search Patient Name or ID:")
    
    conn = sqlite3.connect('patients.db')
    c = conn.cursor()
    if search_query:
        c.execute("SELECT id, patient_name, timestamp, prediction, confidence FROM predictions WHERE patient_name LIKE ? ORDER BY timestamp DESC", ('%' + search_query + '%',))
    else:
        c.execute("SELECT id, patient_name, timestamp, prediction, confidence FROM predictions ORDER BY timestamp DESC")
    rows = c.fetchall()
    conn.close()
    
    data = [{"Scan ID": r[0], "Patient Name/ID": r[1], "Date & Time": r[2], "AI Diagnosis": r[3], "Confidence (%)": r[4]} for r in rows]
    
    if len(data) == 0:
        st.info("No patient records found in the database.")
    else:
        st.dataframe(data, use_container_width=True)

with tab1:
    st.markdown("### Run New Analysis")
    patient_name = st.text_input("👤 Patient Name / ID (for Database Record)", placeholder="e.g. John Doe or P-1002")
    st.markdown("---")

    col_upload_1, col_upload_2, col_upload_3 = st.columns([1,2,1])
    with col_upload_2:
        sample_path = None
        if sample_choice == "Normal Sample":
            sample_path = "sample images/NORMAL/IM-0019-0001.jpeg"
        elif sample_choice == "Pneumonia Sample":
            sample_path = "sample images/NEUMONIA/person14_virus_44.jpeg"
            
        if sample_path:
            st.info(f"Using sample image: {sample_choice}")
            file = sample_path # Use the path instead of file object
        else:
            file = st.file_uploader("Upload a chest X-ray scan below:", type=["jpg","jpeg", "png"])

    @st.cache_resource(show_spinner=False)
    def get_grad_model(_model):
        last_conv_layer_name = None
        for layer in reversed(_model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer_name = layer.name
                break
        x = tf.keras.Input(shape=(180, 180, 3))
        y = x
        last_conv_output = None
        for layer in _model.layers:
            y = layer(y)
            if layer.name == last_conv_layer_name:
                last_conv_output = y
        return tf.keras.Model(x, [last_conv_output, y])

    def make_gradcam_heatmap(img_array, grad_model, pred_index=None):
        with tf.GradientTape() as tape:
            last_conv_layer_output, preds = grad_model(img_array)
            if pred_index is None:
                pred_index = tf.argmax(preds[0])
            class_channel = preds[:, pred_index]

        grads = tape.gradient(class_channel, last_conv_layer_output)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        last_conv_layer_output = last_conv_layer_output[0]
        heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        return heatmap.numpy()

    def overlay_heatmap(img, heatmap, alpha=0.4):
        img_cv = np.array(img.convert('RGB'))
        heatmap = np.uint8(255 * heatmap)
        jet = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        jet = cv2.cvtColor(jet, cv2.COLOR_BGR2RGB)
        jet = cv2.resize(jet, (img_cv.shape[1], img_cv.shape[0]))
        superimposed_img = cv2.addWeighted(jet, alpha, img_cv, 1 - alpha, 0)
        return Image.fromarray(superimposed_img)

    # Load class labels for the final prediction display
    with open("model/model_classes.txt", "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f if line.strip()]

    def import_and_predict(image_data, model):
        size = (180, 180)
        try:
            method = Image.Resampling.LANCZOS
        except AttributeError:
            method = Image.LANCZOS
        image_resized = ImageOps.fit(image_data, size, method)
        image_arr = np.asarray(image_resized)
        img = cv2.cvtColor(image_arr, cv2.COLOR_BGR2RGB)
        img_reshape = img[np.newaxis, ...]
        prediction = model.predict(img_reshape)
        return prediction, img_reshape

    st.markdown("---")

    if file is None and sample_path is None:
        st.info("Please upload an image file or select a sample to begin analysis.")
    else:
        if sample_path:
            image = Image.open(sample_path).convert('RGB')
        else:
            image = Image.open(file).convert('RGB')
            
        # Apply Enhancements
        if brightness != 1.0:
            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(brightness)
        if contrast != 1.0:
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(contrast)
            
        with st.spinner('Analyzing the image and generating AI Heatmap...'):
            predictions, img_reshape = import_and_predict(image, model)
            score = tf.nn.softmax(predictions[0])
            pred_index = np.argmax(score)
            predicted_class = class_names[pred_index]
            confidence = 100 * np.max(score)
            
            # Generate Grad-CAM Heatmap
            grad_model = get_grad_model(model)
            heatmap = make_gradcam_heatmap(img_reshape, grad_model, pred_index)
            superimposed_image = overlay_heatmap(image, heatmap)

        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### X-Ray & AI Heatmap")
            img_col1, img_col2 = st.columns(2)
            with img_col1:
                st.image(image, use_container_width=True, caption="Original X-Ray")
            with img_col2:
                st.image(superimposed_image, use_container_width=True, caption="AI Focus Area")
            
        with col2:
            st.markdown("### Analysis Results")
            if "PNEUMONIA" in predicted_class:
                st.error(f"**Prediction: {predicted_class}**")
                st.metric(label="Confidence Level", value=f"{confidence:.2f}%")
                st.warning("⚠️ Please consult with a healthcare professional for a formal diagnosis and treatment.")
            else:
                st.success(f"**Prediction: {predicted_class}**")
                st.metric(label="Confidence Level", value=f"{confidence:.2f}%")
                st.info("✅ A normal result indicates no significant signs of pneumonia detected by the AI in this X-ray.")

            # Save to Database logic
            if patient_name:
                # Check session state to avoid spam saving on slider adjustments
                is_new_db_entry = True
                if st.session_state.history:
                    last_entry = st.session_state.history[-1]
                    if last_entry.get("patient_name") == patient_name and last_entry["class"] == predicted_class and abs(last_entry["confidence"] - confidence) < 0.01:
                        is_new_db_entry = False
                        
                if is_new_db_entry:
                    conn = sqlite3.connect('patients.db')
                    c = conn.cursor()
                    c.execute("INSERT INTO predictions (patient_name, timestamp, prediction, confidence) VALUES (?, ?, ?, ?)",
                              (patient_name, datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), predicted_class, round(confidence, 2)))
                    conn.commit()
                    conn.close()
                    st.success(f"💾 Record saved to Patient Database for **{patient_name}**")
            else:
                st.warning("⚠️ Enter a Patient Name/ID above to save this record to the database.")

            # PDF Report Generation
            timestamp_str = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            pdf_bytes = create_pdf_report(
                patient_name, timestamp_str, predicted_class, confidence, 
                image, superimposed_image, brightness, contrast
            )
            
            st.download_button(
                label="📥 Download PDF Medical Report",
                data=pdf_bytes,
                file_name=f"medical_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf"
            )
            
            # Session History Logic
            thumb = image.copy()
            thumb.thumbnail((150, 150))
            
            is_new = True
            if st.session_state.history:
                last_entry = st.session_state.history[-1]
                if last_entry["class"] == predicted_class and abs(last_entry["confidence"] - confidence) < 0.01 and last_entry.get("patient_name") == patient_name:
                    is_new = False
                    
            if is_new:
                st.session_state.history.append({
                    "image": thumb,
                    "class": predicted_class,
                    "confidence": confidence,
                    "time": datetime.datetime.now().strftime("%H:%M:%S"),
                    "patient_name": patient_name
                })

    # History Gallery
    if len(st.session_state.history) > 0:
        st.markdown("---")
        st.markdown("### 📜 Session History")
        
        recent = st.session_state.history[-5:]
        cols = st.columns(len(recent))
        
        for i, entry in enumerate(recent):
            with cols[i]:
                name_display = entry.get('patient_name', '')
                if name_display:
                    name_display = f" | {name_display}"
                st.image(entry["image"], caption=f"{entry['time']}{name_display} | {entry['class']} ({entry['confidence']:.1f}%)")

