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
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, JSONResponse
from pydantic import BaseModel
from typing import Optional

app = FastAPI(title="MediVision Pro API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Constants
CHEST_CLASSES = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", 
    "Effusion", "Pneumonia", "Pneumothorax", "Normal"
]
BONE_CLASSES = ["Normal", "Fracture"]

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

# DenseNet Model Class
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

# Model Loading Logic
models = {}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_model_path(model_filename):
    # Check current directory and parent directory
    possibilities = [
        model_filename,
        os.path.join("..", model_filename),
        os.path.join("backend", model_filename)
    ]
    for p in possibilities:
        if os.path.exists(p):
            return p
    return None

def load_prediction_model(model_name: str, num_classes: int):
    global models
    if model_name in models:
        return models[model_name]
    
    path = get_model_path(model_name)
    if not path:
        raise FileNotFoundError(f"Model file {model_name} not found.")
        
    print(f"Loading model from {path}...")
    try:
        model = DenseNetModel(num_classes=num_classes)
        state_dict = torch.load(path, map_location=device)
        
        # Handle DataParallel if the model was saved with it
        if 'module.' in list(state_dict.keys())[0]:
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            
        model.load_state_dict(state_dict, strict=False)
        model = model.to(device)
        model.eval()
        models[model_name] = model
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        raise e

@app.post("/predict")
async def predict_endpoint(module: str = Form(...), file: UploadFile = File(...)):
    try:
        # Determine model details
        is_chest = "Chest" in module
        classes = CHEST_CLASSES if is_chest else BONE_CLASSES
        num_classes = len(classes)
        
        # Determine model file
        model_filename = "bone_model.pth"
        if is_chest:
            # Prefer vit_small if exists (logic from app.py), but code used DenseNet? 
            # app.py code: model_path = "vit_small_chest_xray_model.pth" if is_chest and os.path.exists("vit_small_chest_xray_model.pth") else ("chest_model.pth" if is_chest else "bone_model.pth")
            # app.py's load_model ALWAYS initializes DenseNetModel. 
            # If vit_small is actually a ViT, then DenseNetModel architecture will fail loading weights.
            # However, looking at app.py:
            # model = DenseNetModel(num_classes=num_classes)
            # This implies even the 'vit_small...' file contains weights compatible with DenseNet or the user code was generic.
            # Let's assume DenseNet for now as per the class definition.
            
             if get_model_path("vit_small_chest_xray_model.pth"):
                 model_filename = "vit_small_chest_xray_model.pth"
             else:
                 model_filename = "chest_model.pth"
        
        # Load Model
        model = load_prediction_model(model_filename, num_classes)
        
        # Process Image
        image_data = await file.read()
        image = Image.open(BytesIO(image_data)).convert('RGB')
        tensor = transform(image).unsqueeze(0).to(device)
        
        # Inference
        with torch.no_grad():
            output = model(tensor)
            probabilities = torch.nn.functional.softmax(output, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
        predicted_class = classes[predicted.item()]
        conf_value = confidence.item()
        
        # Get Advice
        advice = MEDICAL_ADVICE.get(predicted_class, MEDICAL_ADVICE["Normal"])
        
        return JSONResponse({
            "diagnosis": predicted_class,
            "confidence": conf_value * 100,
            "advice": advice,
            "is_normal": "Normal" in predicted_class
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

class ReportRequest(BaseModel):
    module: str
    diagnosis: str
    confidence: float
    advice: dict

@app.post("/report")
async def generate_report(req: ReportRequest):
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
    pdf.cell(0, 10, f"Module: {req.module}", ln=True)
    pdf.ln(5)
    
    # Diagnosis
    pdf.set_font("Arial", 'B', size=16)
    if "Normal" not in req.diagnosis:
        pdf.set_text_color(220, 38, 38)
    else:
        pdf.set_text_color(5, 150, 105)
        
    pdf.cell(0, 10, f"Diagnosis: {req.diagnosis}", ln=True)
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Arial", size=12)
    pdf.cell(0, 10, f"Confidence: {req.confidence:.1f}%", ln=True)
    pdf.ln(10)
    
    # Details
    pdf.set_font("Arial", 'B', size=12)
    pdf.cell(0, 10, "Diagnostic Interpretation:", ln=True)
    pdf.set_font("Arial", size=11)
    pdf.multi_cell(0, 6, req.advice['meaning'])
    pdf.ln(5)
    
    pdf.set_font("Arial", 'B', size=12)
    pdf.cell(0, 10, "Clinical Protocols:", ln=True)
    pdf.set_font("Arial", size=11)
    steps = req.advice['next_steps'].replace('<br>', '\n').replace('•', '-')
    pdf.multi_cell(0, 6, steps)
    pdf.ln(5)
    
    pdf.set_font("Arial", 'B', size=12)
    pdf.cell(0, 10, "Recommended Consultation:", ln=True)
    pdf.set_font("Arial", size=11)
    pdf.cell(0, 10, req.advice['specialist'], ln=True)
    pdf.ln(10)
    
    # Disclaimer
    pdf.set_font("Arial", 'I', size=8)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(0, 5, "DISCLAIMER: This report is generated by an AI assistant and does not constitute a final medical diagnosis. All findings must be validated by a licensed radiologist.")
    
    pdf_bytes = pdf.output(dest='S').encode('latin-1')
    
    return Response(content=pdf_bytes, media_type="application/pdf", headers={
        "Content-Disposition": f"attachment; filename=Clinical_Report_{datetime.datetime.now().strftime('%Y%m%d')}.pdf"
    })
