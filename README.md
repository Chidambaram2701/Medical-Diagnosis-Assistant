# Medical Image Diagnosis Assistant (X-ray Abnormality Detection)

An AI-powered web application that assists in detecting abnormalities from **Chest X-rays** and **Bone X-rays** using **Deep Learning (PyTorch)** with a modern **React + Vite** frontend.

This system is designed as a **clinical decision support tool** to help with early screening and diagnosis.

---

##  Key Features

-  Chest X-ray classification ( **Normal / Pneumonia / Atelectasis / Cardiomegaly / Consolidation / Edema / Effusion / Pneumonia / Pneumothorax** )
-  Bone fracture detection (**Fracture / Normal**)
-  Vision Transformer (ViT) for chest abnormality detection
- Training & validation performance visualization
-  Explainable AI using **Grad-CAM**
-  Clinical-style web interface
-  Medical safety disclaimer included

---

##  Problem Statement

Doctors and radiologists analyze a large number of X-ray images daily. Manual diagnosis is time-consuming and may lead to errors due to fatigue and workload.

This project aims to:
- Automate X-ray image analysis
- Provide fast and accurate predictions
- Improve transparency using explainable AI
- Assist healthcare professionals in early screening

---

##  System Architecture

### Backend (AI Inference)
- Built using **PyTorch**
- Handles image preprocessing, inference, and Grad-CAM visualization
- Loads trained `.pth` models

### Frontend (Web Application)
- Built using **React + Vite**
- Allows image upload and result visualization
- Designed to resemble real clinical diagnostic systems

---


## Models Implemented

### 1️⃣ Bone Fracture Detection Model
- **Model File:** `bone_model.pth`
- **Type:** CNN (Binary Classification)
- **Classes:** Fracture / Normal

---

### 2️⃣ Chest X-ray CNN Model
- **Model File:** `chest_model.pth`
- **Type:** CNN (Multi-class)
- **Classes:** Normal / Pneumonia / COVID-19
- **Best Test Accuracy:** **97.28%**

---

### 3️⃣ Vision Transformer Chest X-ray Model
- **Model File:** `vit_small_chest_xray_model.pth`
- **Architecture:** ViT-Small
- **Dataset:** NIH Chest X-ray14
- **Input Size:** 224 × 224
- **Purpose:** Multi-label chest abnormality detection

---

## Training & Evaluation Results

### Chest CNN – Training & Validation Loss
Training loss decreases steadily, while validation loss shows mild overfitting.

![Training and Validation Loss](Screenshot%202026-01-27%20092214.png)

---

### Chest CNN – Training & Validation Accuracy
Training accuracy improves consistently with stable validation accuracy.

![Training and Validation Accuracy](Screenshot%202026-01-27%20092227.png)

---

### Training vs Test Loss
Training loss decreases smoothly, while test loss fluctuates slightly.

![Loss Curve](Screenshot%202026-01-27%20092342.png)

---

### Training vs Test Accuracy
Training accuracy reaches ~99%, with test accuracy peaking at **97.28%**.

![Accuracy Curve](Screenshot%202026-01-27%20092358.png)

---

## Prediction Result & Explainability

### Chest X-ray Prediction
- **Predicted Class:** Pneumonia
- **Confidence:** 89.48%

### Grad-CAM Visualization
Grad-CAM highlights lung regions responsible for the prediction, improving trust and transparency.

![Grad-CAM Result](Screenshot%202026-01-27%20092358.png)

---

## Web Application Interface

The web application follows a **clinical workflow-based UI**, guiding users through diagnostic steps.

### UI Highlights:
- Workflow execution (Calibration → Ingestion → Neural Compute → Review)
- Diagnostic module selection
- Confidence index visualization
- Clinical interpretation & protocol suggestions
- Emergency alert system
- Printable clinical summary

![Web Interface](Screenshot%202026-01-27%20095436.png)

---

##  Datasets Used

- **NIH Chest X-ray14 Dataset**
- **Chest X-ray (COVID-19 & Pneumonia Dataset)**
- **Bone X-ray Fracture Dataset**

All images were resized to **224 × 224** and normalized.

---

##  Tech Stack

### AI / ML
- Python
- PyTorch
- Torchvision
- Vision Transformer (ViT)
- OpenCV / PIL
- NumPy

### Frontend
- React.js
- Vite
- HTML / CSS
- JavaScript

### Backend
- FastAPI / Flask
- REST API
- PyTorch inference

---

##  Installation & Setup

### Clone Repository
```bash
git clone https://github.com/your-username/medical-image-diagnosis-assistant.git
cd medical-image-diagnosis-assistant
---

## 📂 Project Folder Structure

```text
Medical-Image-Diagnosis-Assistant/
│
├── api/                          # Backend API (FastAPI / Flask)
│   ├── main.py                   # API entry point
│   ├── utils.py                  # Image preprocessing & helper functions
│   └── __init__.py
│
├── frontend/                     # React + Vite frontend
│   ├── src/                      # UI components and pages
│   ├── public/                   # Static files
│   ├── package.json
│   └── vite.config.js
│
├── bone_model.pth                # Bone fracture detection model
├── chest_model.pth               # Chest X-ray CNN model
├── vit_small_chest_xray_model.pth# Vision Transformer model (NIH Chest X-ray14)
│
├── Screenshot 2026-01-27 092214.png   # Training & validation loss
├── Screenshot 2026-01-27 092227.png   # Training & validation accuracy
├── Screenshot 2026-01-27 092342.png   # Test loss curve
├── Screenshot 2026-01-27 092358.png   # Grad-CAM visualization
├── Screenshot 2026-01-27 095436.png   # Web application interface
│
├── requirements.txt              # Python dependencies
├── package.json                  # Root project configuration
├── vercel.json                   # Deployment configuration
├── .gitignore
├── .gitattributes
├── .python-version
└── README.md
