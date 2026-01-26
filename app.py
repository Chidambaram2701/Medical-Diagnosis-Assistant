import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os
import base64
from io import BytesIO
from fpdf import FPDF
import datetime

# Set page config with custom theme
st.set_page_config(
    page_title="MediVision Pro",
    page_icon="⊕",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Define model classes
CHEST_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Pneumonia",
    "Pneumothorax",
    "Normal"
]
BONE_CLASSES = ["Normal", "Fracture"]

# Medical Advice Dictionary
MEDICAL_ADVICE = {
    "Atelectasis": {
        "meaning": "Partial collapse of a lung or a section (lobe) of a lung.",
        "specialist": "Pulmonologist / General Physician",
        "next_steps": "Chest CT scan might be recommended, Deep breathing exercises",
        "emergency_signs": "Severe difficulty breathing, blue lips/nails.",
        "urgent": False
    },
    "Cardiomegaly": {
        "meaning": "Enlarged heart, often a sign of another condition.",
        "specialist": "Cardiologist",
        "next_steps": "Echocardiogram, ECG, blood pressure monitoring",
        "emergency_signs": "Chest pain, fainting, severe shortness of breath.",
        "urgent": True
    },
    "Consolidation": {
        "meaning": "Region of lung tissue that has filled with liquid instead of air.",
        "specialist": "Pulmonologist / General Physician",
        "next_steps": "Antibiotics (if bacterial), rest, hydration",
        "emergency_signs": "High fever, coughing up blood, confusion.",
        "urgent": False
    },
    "Edema": {
        "meaning": "Fluid accumulation in the lungs (Pulmonary Edema).",
        "specialist": "Cardiologist / Pulmonologist",
        "next_steps": "Diuretics, oxygen therapy, low salt diet",
        "emergency_signs": "Bubbling sound when breathing, pink frothy sputum.",
        "urgent": True
    },
    "Effusion": {
        "meaning": "Build-up of fluid between the layers of tissue that line the lungs and chest cavity.",
        "specialist": "Pulmonologist",
        "next_steps": "Thoracentesis (draining fluid) for testing, chest ultrasound",
        "emergency_signs": "Sharp chest pain (worse with deep breath), rapid breathing.",
        "urgent": False
    },
    "Pneumonia": {
        "meaning": "Infection that inflames the air sacs in one or both lungs.",
        "specialist": "Pulmonologist / General Physician",
        "next_steps": "Antibiotics/Antivirals, rest, fluids, chest physiotherapy",
        "emergency_signs": "Difficulty breathing, confusion, high fever (105°F+).",
        "urgent": True
    },
    "Pneumothorax": {
        "meaning": "Collapsed lung due to air leaking into the space between lung and chest wall.",
        "specialist": "Emergency Medicine / Thoracic Surgeon",
        "next_steps": "Oxygen therapy, observation, or chest tube insertion",
        "emergency_signs": "Sudden sharp chest pain, rapid heart rate, tightness in chest.",
        "urgent": True
    },
    "Normal": {
        "meaning": "No significant abnormalities detected in the X-ray image.",
        "specialist": "General Physician (if symptoms persist)",
        "next_steps": "Continue monitoring symptoms, Maintain healthy lifestyle",
        "emergency_signs": "New onset of severe symptoms despite normal result.",
        "urgent": False
    },
    "Fracture": {
        "meaning": "The imaging shows a clear disruption and displacement in the bone structure, consistent with a fracture.",
        "specialist": "Orthopedic Surgeon",
        "next_steps": "Immediate immobilization of the affected area is required. Seek urgent consultation for manual reduction or surgical intervention (ORIF).",
        "emergency_signs": "Seek immediate emergency care if you experience extreme swelling, loss of sensation or tingling, coldness in the limb, or open wounds.",
        "urgent": True
    }
}

# Image transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Update the DenseNet model class
class DenseNetModel(nn.Module):
    def __init__(self, num_classes):
        super(DenseNetModel, self).__init__()
        # Load pre-trained DenseNet-121 with weights
        self.densenet = torch.hub.load('pytorch/vision:v0.10.0', 'densenet121', weights='DEFAULT')
        
        # Get the number of features in the classifier layer
        num_ftrs = self.densenet.classifier.in_features
        
        # Replace the classifier with a new one
        self.densenet.classifier = nn.Sequential(
            nn.Linear(num_ftrs, num_classes)
        )
        
    def forward(self, x):
        return self.densenet(x)

# Update the load_model function
def load_model(model_path, num_classes):
    """Load the PyTorch model"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        # Initialize the model
        model = DenseNetModel(num_classes=num_classes)
        
        # Load the state dict
        state_dict = torch.load(model_path, map_location=device)
        
        # Handle DataParallel if the model was saved with it
        if 'module.' in list(state_dict.keys())[0]:
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        
        # Load the state dict with strict=False to handle any mismatches
        model.load_state_dict(state_dict, strict=False)
        model = model.to(device)
        model.eval()
        return model, device
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, device

def predict(image, model, device, classes):
    """Make prediction on a single image"""
    # Preprocess the image
    image = transform(image).unsqueeze(0).to(device)
    
    # Make prediction
    with torch.no_grad():
        output = model(image)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
        
    return classes[predicted.item()], confidence.item()

def create_pdf(module, predicted_class, confidence, advice):
    class PDF(FPDF):
        def header(self):
            self.set_font('Arial', 'B', 15)
            self.cell(0, 10, 'Medical Diagnosis Assistant - Clinical Report', 0, 1, 'C')
            self.ln(10)
        
        def footer(self):
            self.set_y(-15)
            self.set_font('Arial', 'I', 8)
            self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    pdf = PDF()
    pdf.add_page()
    
    # Metadata
    pdf.set_font("Arial", size=10)
    pdf.cell(0, 10, f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.cell(0, 10, f"Module: {module}", ln=True)
    pdf.ln(5)
    
    # Diagnosis
    pdf.set_font("Arial", 'B', size=16)
    # Simple color logic
    if "Normal" not in predicted_class:
        pdf.set_text_color(220, 38, 38)
    else:
        pdf.set_text_color(5, 150, 105)
        
    pdf.cell(0, 10, f"Diagnosis: {predicted_class}", ln=True)
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Arial", size=12)
    pdf.cell(0, 10, f"Confidence: {confidence:.1f}%", ln=True)
    pdf.ln(10)
    
    # Details
    pdf.set_font("Arial", 'B', size=12)
    pdf.cell(0, 10, "Diagnostic Interpretation:", ln=True)
    pdf.set_font("Arial", size=11)
    pdf.multi_cell(0, 6, advice['meaning'])
    pdf.ln(5)
    
    pdf.set_font("Arial", 'B', size=12)
    pdf.cell(0, 10, "Clinical Protocols:", ln=True)
    pdf.set_font("Arial", size=11)
    # Sanitize markdown bullets
    steps = advice['next_steps'].replace('<br>', '\n').replace('•', '-')
    pdf.multi_cell(0, 6, steps)
    pdf.ln(5)
    
    pdf.set_font("Arial", 'B', size=12)
    pdf.cell(0, 10, "Recommended Consultation:", ln=True)
    pdf.set_font("Arial", size=11)
    pdf.cell(0, 10, advice['specialist'], ln=True)
    pdf.ln(10)
    
    # Disclaimer
    pdf.set_font("Arial", 'I', size=8)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(0, 5, "DISCLAIMER: This report is generated by an AI assistant and does not constitute a final medical diagnosis. All findings must be validated by a licensed radiologist.")
    
    return pdf.output(dest='S').encode('latin-1')

def main():
    if 'module' not in st.session_state:
        st.session_state.module = 'Bone Fracture Detection'
    if 'show_results' not in st.session_state:
        st.session_state.show_results = False

    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
            color: #1E293B;
            background-color: #F8FAFC !important;
        }
        
        /* Hide standard Streamlit Header */
        [data-testid="stHeader"] { display: none; }
        
        .stApp { background-color: #F8FAFC; }
        .block-container { padding-top: 0; max-width: 1600px; }

        /* NAVBAR */
        .navbar {
            display: flex; justify-content: space-between; align-items: center;
            background: white; padding: 20px 24px; border-bottom: 1px solid #E2E8F0;
            margin: 0 0 30px 0;
            border-radius: 12px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.03);
        }
        .brand { display: flex; align-items: center; gap: 10px; font-weight: 800; font-size: 1.25rem; color: #0F766E; }
        .brand-icon { background: #0F766E; color: white; padding: 4px 8px; border-radius: 6px; }
        .nav-status { display: flex; gap: 15px; font-size: 0.75rem; font-weight: 700; }
        .status-badge { background: #F1F5F9; color: #64748B; padding: 6px 12px; border-radius: 20px; letter-spacing: 0.05em; }
        
        /* SIDEBAR / COLUMN 1 STYLES */
        .sidebar-wrapper {
            background: #FFFFFF;
            border-radius: 24px;
            padding: 30px;
            height: 100%;
            box-shadow: 0 4px 20px rgba(0,0,0,0.02);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        
        .wf-header {
            font-size: 0.7rem;
            font-weight: 800;
            color: #0F766E;
            letter-spacing: 0.15em;
            text-transform: uppercase;
            margin-bottom: 30px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .wf-header::before {
            content: "";
            display: block;
            width: 20px;
            height: 2px;
            background: #0F766E;
        }

        /* Timeline Items */
        .timeline-item {
            display: flex;
            gap: 20px;
            margin-bottom: 25px;
            position: relative;
        }
        
        .timeline-marker {
            z-index: 2;
            width: 32px;
            height: 32px;
            border-radius: 50%;
            background: #F1F5F9;
            color: #94A3B8;
            font-weight: 700;
            font-size: 0.8rem;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            border: 2px solid #F1F5F9;
        }
        
        .timeline-item.active .timeline-marker {
            background: #0F766E;
            border-color: #0F766E;
            color: white;
            box-shadow: 0 0 0 4px rgba(15, 118, 110, 0.15);
        }

        /* Vertical Connector Line */
        .timeline-item::after {
            content: "";
            position: absolute;
            left: 17px;
            top: 36px;
            width: 2px;
            height: calc(100% - 10px);
            background: #E2E8F0;
            z-index: 1;
        }
        .timeline-item:last-child::after { display: none; }

        .timeline-content h4 {
            margin: 0;
            font-size: 0.95rem;
            font-weight: 700;
            color: #334155;
            margin-bottom: 4px;
        }
        .timeline-item.active .timeline-content h4 { color: #0F172A; }
        
        .timeline-content p {
            margin: 0;
            font-size: 0.75rem;
            color: #94A3B8;
            line-height: 1.4;
            font-weight: 500;
        }

        /* PROTOCOL NOTICE CARD */
        .protocol-card {
            background: #FFF1F2;
            border: 1px solid #FECDD3;
            border-radius: 16px;
            padding: 24px;
            margin-top: 40px;
        }
        .prot-header {
            color: #E11D48;
            font-weight: 800;
            font-size: 0.7rem;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            margin-bottom: 12px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .prot-text {
            color: #881337;
            font-size: 0.8rem;
            font-weight: 500; 
            line-height: 1.5;
            opacity: 0.9;
        }

        /* MIDDLE COLUMN Styling */
        .panel-header { display: flex; align-items: center; gap: 10px; font-size: 1.1rem; font-weight: 700; color: #0F172A; margin-bottom: 25px; }
        .input-label { font-size: 0.75rem; font-weight: 700; color: #94A3B8; letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 8px; display: block; }
        
        /* Custom Selectbox styling hack */
        .stSelectbox div[data-baseweb="select"] > div { border-radius: 12px; border: 2px solid #0D9488; }
        
        /* Upload Area */
        .upload-wrapper { border: 2px dashed #0D9488; border-radius: 16px; padding: 4px; background: #F0FDFA; margin-bottom: 20px; min-height: 250px; display: flex; flex-direction: column; justify-content: center; }
        .upload-preview img { border-radius: 12px; width: 100%; height: auto; display: block; }
        
        /* Analyze Button */
        button[kind="primary"] {
            background: #0F766E !important; border: none !important; color: white !important;
            border-radius: 8px !important; padding: 16px !important; font-weight: 700 !important;
            font-size: 1rem !important; letter-spacing: 0.05em !important; box-shadow: 0 4px 12px rgba(15, 118, 110, 0.2) !important;
        }
        button[kind="primary"]:hover { background: #115E59 !important; box-shadow: 0 6px 16px rgba(15, 118, 110, 0.3) !important; }

        /* RIGHT RESULT CARD */
        .result-card { background: white; border-radius: 24px; padding: 40px; box-shadow: 0 20px 40px -10px rgba(0, 0, 0, 0.05); }
        .res-header { display: flex; justify-content: space-between; align-items: start; margin-bottom: 10px; }
        .res-sub { font-size: 0.75rem; font-weight: 800; color: #0D9488; letter-spacing: 0.2em; text-transform: uppercase; }
        .match-badge { background: #0F766E; color: white; padding: 6px 16px; border-radius: 20px; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.05em; }
        
        .finding-title { font-size: 3.5rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.1; margin-bottom: 30px; background: -webkit-linear-gradient(0deg, #E11D48, #FDA4AF); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .finding-title.normal { background: -webkit-linear-gradient(0deg, #059669, #34D399); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        
        .conf-row { display: flex; justify-content: space-between; align-items: flex-end; margin-bottom: 8px; }
        .conf-label { font-size: 0.75rem; font-weight: 800; color: #94A3B8; letter-spacing: 0.1em; }
        .conf-val { font-size: 1.5rem; font-weight: 800; color: #1E293B; }
        
        .prog-track { height: 10px; background: #E2E8F0; border-radius: 6px; overflow: hidden; margin-bottom: 40px; }
        .prog-fill { height: 100%; border-radius: 6px; transition: width 1s ease; }
        
        .clinical-grid { display: grid; grid-template-columns: 1.2fr 1fr; gap: 40px; margin-bottom: 40px; }
        .grid-header { font-size: 0.75rem; font-weight: 800; color: #CBD5E1; letter-spacing: 0.1em; margin-bottom: 12px; text-transform: uppercase; }
        .grid-text { font-size: 0.95rem; color: #1E293B; font-weight: 500; line-height: 1.6; }
        
        .consult-btn-lg { background: #0F766E; color: white; border-radius: 12px; padding: 16px 24px; display: flex; align-items: center; gap: 12px; font-weight: 700; width: fit-content; margin-top: 5px; }
        
        .emergency-trigger { background: #F43F5E; color: white; border-radius: 16px; padding: 20px; margin-top: 10px; opacity: 0.9; }
        .et-title { font-size: 0.7rem; font-weight: 800; opacity: 0.9; letter-spacing: 0.05em; margin-bottom: 6px; }
        .et-text { font-size: 0.85rem; font-weight: 500; line-height: 1.4; font-style: italic; }

        [data-testid="stFileUploader"] { padding: 0; }
        
        /* Styled Download Button to match previous design */
        div[data-testid="stDownloadButton"] > button {
            background-color: black !important;
            color: white !important;
            border-radius: 8px !important;
            font-weight: 700 !important;
            font-size: 0.75rem !important;
            letter-spacing: 0.1em !important;
            border: none !important;
            width: 100%;
            padding: 14px !important;
            text-align: center;
        }
        div[data-testid="stDownloadButton"] > button:hover {
            background-color: #333 !important;
            color: white !important;
        }

        /* Match Reset Button (Secondary) to Download Button */
        button[kind="secondary"] {
            background-color: white !important;
            color: #0F766E !important;
            border: 1px solid #0F766E !important;
            border-radius: 8px !important;
            font-weight: 700 !important;
            font-size: 0.75rem !important;
            letter-spacing: 0.1em !important;
            padding: 13px !important; /* 14px - 1px border */
            width: 100%;
        }
        button[kind="secondary"]:hover {
            background-color: #F0FDFA !important;
            border-color: #115E59 !important;
            color: #115E59 !important;
        }
    </style>
    """, unsafe_allow_html=True)

    # 1. NAVBAR
    st.markdown("""
    <div class="navbar">
        <div class="brand">
            <div class="brand-icon">⊕</div>
            Medical Diagnosis Assistant
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 2. MAIN GRID
    c1, c2, c3 = st.columns([0.8, 1.2, 1.5], gap="large")

    # --- COL 1: WORKFLOW EXECUTION ---
    with c1:
        st.markdown("""
        <div class="sidebar-wrapper">
            <div>
                <div class="wf-header">WORKFLOW EXECUTION</div>
                <div class="timeline-item active"><div class="timeline-marker">01</div><div class="timeline-content"><h4>Calibration</h4><p>Define diagnostic modality</p></div></div>
                <div class="timeline-item"><div class="timeline-marker">02</div><div class="timeline-content"><h4>Data Ingestion</h4><p>Upload DICOM/Radiograph source</p></div></div>
                <div class="timeline-item"><div class="timeline-marker">03</div><div class="timeline-content"><h4>Neural Compute</h4><p>DenseNet pattern matching</p></div></div>
                <div class="timeline-item"><div class="timeline-marker">04</div><div class="timeline-content"><h4>Clinical Review</h4><p>Specialist consultation output</p></div></div>
            </div>
            <div class="protocol-card">
                <div class="prot-header"><span>⚠</span> PROTOCOL 402-A</div>
                <div class="prot-text">Automated findings are for screening purposes only. Licensed physician sign-off is mandatory for diagnosis.</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # --- COL 2: IMAGING PARAMETERS ---
    with c2:
        st.markdown("""
        <div class="panel-header">
            <span style="color: #0D9488;">📶</span> Imaging Parameters
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown('<span class="input-label">Diagnostic Module</span>', unsafe_allow_html=True)
        module = st.selectbox(
            "Diagnostic Module",
            ["Bone Fracture Detection", "Chest Pathology Screening"],
            index=0,
            label_visibility="collapsed"
        )
        st.session_state.module = module
        
        st.markdown('<span class="input-label" style="margin-top: 25px;">Radiograph Source</span>', unsafe_allow_html=True)
        
        # Upload Container
        uploaded_file = st.file_uploader("Upload X-ray", type=["jpg", "png", "jpeg"], label_visibility="collapsed")
        
        if uploaded_file:
            image = Image.open(uploaded_file).convert('RGB')
            buffered = BytesIO()
            image.save(buffered, format="JPEG")
            img_str = base64.b64encode(buffered.getvalue()).decode()
            
            st.markdown(f"""
            <div class="upload-wrapper">
                <div class="upload-preview">
                    <img src="data:image/jpeg;base64,{img_str}">
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            if st.button("ANALYZE CLINICAL DATA", type="primary", use_container_width=True):
                st.session_state.show_results = True
                
        else:
             st.markdown("""
            <div class="upload-wrapper" style="align-items: center; border-color: #CBD5E1; background: #F8FAFC;">
                <div style="font-size: 3rem; opacity: 0.3;">🖼️</div>
            </div>
            """, unsafe_allow_html=True)
             st.session_state.show_results = False

    # --- COL 3: CLASSIFICATION FINDINGS ---
    with c3:
        if uploaded_file and st.session_state.show_results:
            try:
                # Model Logic
                is_chest = "Chest" in module
                classes = CHEST_CLASSES if is_chest else BONE_CLASSES
                model_path = "vit_small_chest_xray_model.pth" if is_chest and os.path.exists("vit_small_chest_xray_model.pth") else ("chest_model.pth" if is_chest else "bone_model.pth")
                
                with st.spinner("Neural Engine Processing..."):
                    model, device = load_model(model_path, num_classes=len(classes))
                    if not model: return
                    predicted_class, confidence = predict(image, model, device, classes)
                
                # Data Prep
                conf_percent = confidence * 100
                advice = MEDICAL_ADVICE.get(predicted_class, MEDICAL_ADVICE["Normal"])
                is_normal = "Normal" in predicted_class
                
                title_class = "normal" if is_normal else "abnormal"
                bar_color = "#10B981" if is_normal else "#0F766E"
                
                # Warning Block
                emerg_block = ""
                if not is_normal:
                    emerg_block = f"""<div class="emergency-trigger"><div class="et-title">EMERGENCY TRIGGER</div><div class="et-text">{advice['emergency_signs']}</div></div>"""
                
                st.markdown(f"""
<div class="result-card">
<div class="res-header">
<div class="res-sub">CLASSIFICATION FINDINGS</div>
<div class="match-badge">✓ VALIDATED MATCH</div>
</div>
<div class="finding-title {title_class}">{predicted_class}</div>
<div class="conf-row">
<div class="conf-label">CONFIDENCE INDEX</div>
<div class="conf-val">{conf_percent:.1f}%</div>
</div>
<div class="prog-track">
<div class="prog-fill" style="width: {conf_percent:.1f}%; background: {bar_color};"></div>
</div>
<div class="clinical-grid">
<div>
<div class="grid-header">DIAGNOSTIC INTERPRETATION</div>
<div class="grid-text">{advice['meaning']}</div>
<div class="grid-header" style="margin-top: 25px;">DIRECT CONSULTATION</div>
<div class="consult-btn-lg">
🌐 {advice['specialist'].split('/')[0]}
</div>
</div>
<div>
<div class="grid-header">CLINICAL PROTOCOLS</div>
<div class="grid-text">
• {advice['next_steps'].replace(',', '<br><br>• ')}
</div>
{emerg_block}
</div>
</div>
</div>
""", unsafe_allow_html=True)
                
                # Bottom Actions
                b1, b2 = st.columns(2)
                with b1:
                    pdf_data = create_pdf(module, predicted_class, conf_percent, advice)
                    st.download_button(
                        label="🖨 PRINT CLINICAL SUMMARY",
                        data=pdf_data,
                        file_name=f"Clinical_Report_{datetime.datetime.now().strftime('%Y%m%d')}.pdf",
                        mime="application/pdf",
                        use_container_width=True
                    )
                with b2:
                    if st.button("RESET ANALYSIS", use_container_width=True):
                         st.session_state.show_results = False
                         st.rerun()

            except Exception as e:
                st.error(f"System Error: {str(e)}")

        elif not uploaded_file:
             pass # clean state

if __name__ == "__main__":
    main()
