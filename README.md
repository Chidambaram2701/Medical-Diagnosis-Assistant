# 🩺 Medical Image Diagnosis Assistant (X-ray Abnormality Detection)

An AI-powered web application that assists in detecting abnormalities from **Chest X-rays** and **Bone X-rays** using **Deep Learning (PyTorch)** with a modern **React + Vite** frontend.

This system is designed as a **clinical decision support tool** to help with early screening and diagnosis.

---

## 🚀 Key Features

- 🫁 Chest X-ray classification (**Normal / Pneumonia / COVID-19**)
- 🦴 Bone fracture detection (**Fracture / Normal**)
- 🧠 Vision Transformer (ViT) for chest abnormality detection
- 📊 Training & validation performance visualization
- 🔍 Explainable AI using **Grad-CAM**
- 🌐 Clean, clinical-style web interface
- ⚠️ Medical safety disclaimer included

---

## 🎯 Problem Statement

Doctors and radiologists analyze large volumes of X-ray images daily. Manual diagnosis is time-consuming and may lead to errors due to fatigue or workload.

This project aims to:
- Automate X-ray image analysis
- Provide fast and accurate predictions
- Improve diagnostic transparency using visual explanations
- Assist healthcare professionals in early screening

---

## 🏗️ System Architecture

The system consists of:

### 🔹 Backend (AI Models)
- Built using **PyTorch**
- Handles preprocessing, inference, and Grad-CAM visualization
- Loads trained `.pth` models

### 🔹 Frontend (Web Application)
- Built using **React + Vite**
- Allows image upload and displays predictions
- Designed like a real clinical dashboard

---

## 🧠 Models Implemented

### 1️⃣ Bone Fracture Detection Model
- **Model File:** `bone_model.pth`
- **Type:** CNN (Binary Classification)
- **Classes:** Fracture / Normal
- **Use Case:** Bone X-ray analysis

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
- **Image Size:** 224 × 224
- **Purpose:** Multi-label chest abnormality detection using self-attention

---

## 📊 Training & Evaluation Results

### 📉 Chest CNN Training & Validation Loss
Training loss decreases steadily, while validation loss shows mild overfitting.

![Training and Validation Loss](assets/Screenshot_2026-01-27_092214.png)

---

### 📈 Chest CNN Training & Validation Accuracy
Training accuracy improves consistently, with stable validation accuracy.

![Training and Validation Accuracy](assets/Screenshot_2026-01-27_092227.png)

---

### 📉 Training vs Test Loss
Training loss decreases smoothly; test loss fluctuates slightly.

![Loss Curve](assets/Screenshot_2026-01-27_092332.png)

---

### 📈 Training vs Test Accuracy
Training accuracy reaches ~99%, with test accuracy peaking at **97.28%**.

![Accuracy Curve](assets/Screenshot_2026-01-27_092342.png)

---

## 🔍 Prediction Result & Explainability

### ✅ Chest X-ray Prediction
- **Predicted Class:** Pneumonia  
- **Confidence:** 89.48%

### 🔥 Grad-CAM Visualization
Grad-CAM highlights lung regions responsible for the prediction, improving trust and transparency.

![Grad-CAM Result](assets/Screenshot_2026-01-27_092358.png)

---

## 🌐 Web Application Interface

The web application provides a **clinical-style workflow**, closely resembling real diagnostic systems.

### UI Highlights:
- Step-by-step workflow (Calibration → Ingestion → Neural Compute → Review)
- Diagnostic module selection (Bone / Chest)
- Confidence index visualization
- Clinical interpretation and protocol suggestions
- Emergency warning system
- Printable clinical summary

![Web Interface](assets/Screenshot_2026-01-27_095436.png)

---

## 🧪 Datasets Used

- **NIH Chest X-ray14 Dataset**
- **COVID-19 & Pneumonia Chest X-ray Dataset**
- **Bone X-ray Fracture Dataset**

All images were resized to **224 × 224** and normalized.

---

## 🛠️ Tech Stack

### 🔥 AI / ML
- Python
- PyTorch
- Torchvision
- Vision Transformer (ViT)
- OpenCV / PIL
- NumPy

### 🌐 Frontend
- React.js
- Vite
- HTML / CSS
- JavaScript

### ⚙️ Backend
- Flask / FastAPI
- REST API
- PyTorch inference

---

## ⚡ Installation & Setup

### 1️⃣ Clone Repository
```bash
git clone https://github.com/your-username/medical-image-diagnosis-assistant.git
cd medical-image-diagnosis-assistant
