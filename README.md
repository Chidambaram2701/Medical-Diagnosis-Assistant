
# 🩻 Medical Image Diagnosis Assistant (Chest + Bone X-ray)

An AI-powered **Medical Image Diagnosis Assistant** built using **PyTorch** to support doctors by detecting abnormalities in X-ray images.

This project contains **two separate deep learning modules**:

✅ **Chest X-ray Module** → **Normal / Pneumonia / COVID-19**  
✅ **Bone X-ray Module** → **Fracture Detection (Normal / Fracture)**  

> ⚠️ Note: The bone dataset used is binary (Normal vs Fracture).  
> Dislocation detection can be added as a future enhancement with an additional dataset.

---

## 🚀 Features
- Upload X-ray images and get predictions
- Confidence score for each prediction
- Transfer Learning using **DenseNet121**
- Trained using **Google Colab GPU**
- Model saved as `.pth` for deployment

---

## 🧠 Tech Stack
- Python
- PyTorch
- Torchvision
- DenseNet121 (Transfer Learning)
- KaggleHub (Dataset download)
- Google Colab (Training)

---

## 📌 Datasets Used

### ✅ Chest X-ray Dataset
**Chest X-ray COVID-19 Pneumonia Dataset**
```python
path = kagglehub.dataset_download("prashant268/chest-xray-covid19-pneumonia")
