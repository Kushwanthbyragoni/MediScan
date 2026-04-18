# 🔬 MediScan — Diabetic Retinopathy Detection

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0-000000?style=for-the-badge&logo=flask&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-00C9A7?style=for-the-badge)

**An AI-powered web application for early detection of Diabetic Retinopathy from retinal fundus images.**

[Live Demo](#) · [Report Bug](#) · [Request Feature](#)

</div>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Model Architecture](#-model-architecture)
- [Results](#-results)
- [API Reference](#-api-reference)
- [Deployment](#-deployment)
- [Team](#-team)

---

## 📖 Overview

Diabetic Retinopathy (DR) is a diabetes-related eye disease and a leading cause of blindness worldwide. Early diagnosis is critical — yet access to specialist ophthalmologists remains limited in many regions, causing dangerous delays in treatment.

**MediScan** bridges this gap by enabling users to upload a retinal fundus image and receive an instant AI-driven screening result (Normal or Diabetic Retinopathy) along with a confidence score. The system is built with TensorFlow, served via a Flask REST API, and delivered through a clean, responsive web interface — making retinal screening faster, more accessible, and scalable beyond traditional clinical settings.

> ⚠️ **Disclaimer:** MediScan is intended for educational and screening purposes only. It is not a substitute for professional medical diagnosis. Always consult a qualified ophthalmologist for clinical evaluation.

---

## ✨ Features

- 🧠 **Deep Learning Classification** — Custom CNN trained on labeled retinal fundus images
- 📤 **Drag & Drop Upload** — Supports JPG, PNG, TIFF, WEBP formats
- 📊 **Confidence Score** — Animated visual confidence meter with each prediction
- ⚡ **Fast Inference** — Results delivered in under 2 seconds
- 🌐 **REST API** — Clean `/predict` endpoint for easy integration
- 📱 **Responsive UI** — Works on desktop and mobile browsers
- 🎨 **Professional Frontend** — Dark medical-themed UI built with HTML, CSS, and Vanilla JS

---

## 🛠️ Tech Stack

| Category | Technology |
|---|---|
| **Language** | Python 3.10+ |
| **Deep Learning** | TensorFlow 2.15, Keras |
| **Model** | Custom CNN (Conv2D, BatchNorm, MaxPool, Dense, Dropout) |
| **Data Processing** | NumPy, OpenCV, Pillow, ImageDataGenerator |
| **Evaluation** | scikit-learn, Matplotlib, Seaborn |
| **Backend** | Flask 3.0, Flask-CORS |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript |
| **Deployment** | Gunicorn, Render.com |

---

## 📁 Project Structure

```
MediScan/
│
├── app.py                          # Flask backend & prediction API
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
│
├── templates/
│   └── index.html                  # Frontend UI (HTML + CSS + JS)
│
├── dataset/
│   └── retino/
│       ├── train/
│       │   ├── DR/                 # Diabetic Retinopathy images
│       │   └── No_DR/              # Normal retinal images
│       ├── valid/
│       │   ├── DR/
│       │   └── No_DR/
│       └── test/
│           ├── DR/
│           └── No_DR/
│
├── MediScan_Diabetic_Retinopathy_Clean.ipynb   # Training notebook
└── mediscan_final_model.h5         # Trained model weights
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or higher
- pip
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/Kushwanthbyragoni/MediScan.git
cd mediscan
```

### 2. Create a Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add Your Trained Model

Place your trained model file in the root directory:

```
mediscan_final_model.h5
```

> If you need to train the model from scratch, open `MediScan_Diabetic_Retinopathy_Clean.ipynb` in VS Code or Jupyter and run all cells.

### 5. Run the Application

```bash
python app.py
```

Open your browser and navigate to:

```
http://localhost:5000
```

---

## 🧠 Model Architecture

The model is a custom **3-block Convolutional Neural Network (CNN)** built with TensorFlow/Keras:

```
Input (224 × 224 × 3)
    │
    ├── Conv2D(32) → MaxPool → BatchNorm
    ├── Conv2D(64) → MaxPool → BatchNorm
    ├── Conv2D(128) → MaxPool → BatchNorm
    │
    ├── Flatten
    ├── Dense(128, ReLU)
    ├── Dropout(0.5)
    │
    └── Dense(1, Sigmoid) → Binary Output
```

### Training Configuration

| Parameter | Value |
|---|---|
| Input Size | 224 × 224 × 3 |
| Batch Size | 32 |
| Optimizer | Adam (lr = 0.0001) |
| Loss Function | Binary Crossentropy |
| Max Epochs | 60 (with Early Stopping) |
| Early Stopping Patience | 10 |
| Augmentation | Rotation, Zoom, Flip, Shift |

### Dataset Split

| Split | Images |
|---|---|
| Training | 2,076 |
| Validation | 531 |
| Test | 231 |
| **Total** | **2,838** Images |

### Dataset link :- https://drive.google.com/drive/folders/1vGwOyNg0_74Zrmhc5D5ZaeCojEID76TC?usp=drive_link

---

## 📊 Results

| Metric | Score |
|---|---|
| **Test Accuracy** | **93%** |
| **Prediction Confidence** | **90%+** |
| **Inference Time** | < 2 seconds |

---

## 📡 API Reference

### `POST /predict`

Accepts a retinal fundus image and returns a classification result.

**Request**

```
Content-Type: multipart/form-data
Body: image (file) — JPG, PNG, TIFF, WEBP
```

**Response**

```json
{
  "result": "Normal",
  "confidence": 94.72,
  "risk": "low",
  "raw_score": 0.9472
}
```

| Field | Type | Description |
|---|---|---|
| `result` | string | `"Normal"` or `"Diabetic Retinopathy"` |
| `confidence` | float | Confidence percentage (0–100) |
| `risk` | string | `"low"` or `"high"` |
| `raw_score` | float | Raw sigmoid output (0–1) |

### `GET /health`

Health check endpoint.

```json
{ "status": "ok", "model_loaded": true }
```

---

## ☁️ Deployment

### Deploy on Render.com (Free)

1. Push your project to GitHub (exclude the `dataset/` folder — it's too large)
2. Go to [render.com](https://render.com) → **New → Web Service**
3. Connect your GitHub repository
4. Set the following:

| Setting | Value |
|---|---|
| **Runtime** | Python 3 |
| **Build Command** | `pip install -r requirements.txt` |
| **Start Command** | `gunicorn app:app` |

5. Click **Deploy** — you'll get a live URL like `https://mediscan.onrender.com`

> **Note:** Add `mediscan_final_model.h5` to your repo or use Git LFS for large files.

---

## 👥 Team

| Name | Role |
|---|---|
| **Kushwanth Byragoni** | Frontend Developer |
| **Abhinav Gaddam** | Research Analysis & Dataset |
| **Pavan Kalyan Katharashala** | Team Lead & Machine Learning Engineer |
| **Chanakya Kadidela** | Backend Developer |
| **Manogna Sadula** | Data Engineer |

---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

<div align="center">
  <p>Built with ❤️ for early detection · <strong>MediScan 2024</strong></p>
</div>
