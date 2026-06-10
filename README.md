# 🫀 CardioNet – ANN-Based Heart Disease Prediction System

## 🌐 Live Demo

**Streamlit Application:**
https://cardionet-heart-disease-prediction-system-yxvqge3hxdglmfpnjeu5.streamlit.app/

---

## 📌 Project Overview

CardioNet is an end-to-end AI-powered healthcare application designed to predict the likelihood of heart disease using patient clinical and physiological data. The system leverages an optimized Artificial Neural Network (ANN) trained on cardiovascular health indicators to provide real-time risk assessment through an interactive Streamlit dashboard.

The project encompasses data preprocessing, feature scaling, hyperparameter tuning, model evaluation, cross-validation, and deployment within a complete machine learning pipeline.

---

## 🎯 Objectives

* Predict the presence of cardiovascular disease using clinical patient data.
* Minimize false negatives through high recall and sensitivity.
* Compare ANN performance against traditional machine learning models.
* Deploy a production-ready web application for real-time inference.

---

## 📊 Dataset Information

The dataset contains **13 clinical and physiological features** used to predict the presence of heart disease.

**Features:** Age • Sex • Chest Pain Type (cp) • Resting Blood Pressure (trestbps) • Cholesterol (chol) • Fasting Blood Sugar (fbs) • Resting ECG (restecg) • Maximum Heart Rate (thalach) • Exercise-Induced Angina (exang) • ST Depression (oldpeak) • Slope • Number of Major Vessels (ca) • Thalassemia (thal)

**Target Variable:**

* **0** → No Heart Disease (Low Risk)
* **1** → Heart Disease Present (High Risk)

---

## 🔄 Data Preprocessing

* Train-Test Split: **70% Training / 30% Testing**
* Feature Scaling: **StandardScaler**
* Serialized Artifacts: **scaler.joblib** for consistent preprocessing during deployment

---

## 🧠 ANN Architecture & Training

**Architecture:**
Input Layer (13 Features) → Dense Layer (ReLU) → Dropout Layer → Dense Layer (ReLU) → Output Layer (Sigmoid)

**Hyperparameter Tuning:**
Keras Tuner (Hyperband) was used to optimize neuron count, dropout rate, hidden layer dimensions, and learning rate.

**Training Configuration:**
Optimizer: Adam • Loss Function: Binary Crossentropy • Activations: ReLU (Hidden Layers), Sigmoid (Output Layer)

---

## 📈 Model Performance Comparison

| Model               | Accuracy      | Precision | Recall | F1-Score |
| ------------------- | ------------- | --------- | ------ | -------- |
| ANN (Optimized)     | 84.6% - 86.8% | 85.2%     | 88.1%  | 86.6%    |
| Random Forest       | 83.5%         | 84.1%     | 84.3%  | 84.2%    |
| Logistic Regression | 82.4%         | 81.8%     | 86.0%  | 83.8%    |

### Why ANN?

The optimized ANN achieved the highest Accuracy, Recall, and F1-Score among all evaluated models. In healthcare applications,
Recall is particularly important because failing to identify a patient with heart disease (False Negative) can have serious clinical consequences.

---

---

## 🔍 Key Clinical Drivers

The most influential predictors identified were:

* **Chest Pain Type (cp)** – Strongest indicator of cardiovascular risk.
* **Maximum Heart Rate Achieved (thalach)** – Significant indicator of cardiac performance.
* **Number of Major Vessels (ca)** – Closely associated with arterial blockage severity.

---

---

## 🛠️ Technology Stack

| Category                      | Technologies                |
| ----------------------------- | --------------------------- |
| Programming Language          | Python                      |
| Data Analysis & Preprocessing | Pandas, NumPy, Scikit-Learn |
| Deep Learning                 | TensorFlow, Keras           |
| Hyperparameter Tuning         | Keras Tuner                 |
| Data Visualization            | Matplotlib, Seaborn, Plotly |
| Web Application               | Streamlit                   |
| Model Serialization           | Joblib, Keras (.keras)      |

---

## 🚀 Installation & Setup

### Clone Repository

```bash
git clone https://github.com/Aadarsh-60/cardionet-heart-disease-prediction-system.git
cd cardionet-heart-disease-prediction-system
```

### Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Application

```bash
streamlit run app.py
```

---

## 📂 Project Structure

```text
cardionet-heart-disease-prediction-system/
│
├── app.py
├── heart_disease_model.keras
├── scaler.joblib
├── requirements.txt
├── README.md
└── notebooks/
```---

## 🎯 Future Enhancements

* Explainable AI using SHAP
* PDF Medical Report Generation
* Patient History Tracking
* Docker-Based Deployment
* Multi-Disease Prediction Platform
* Electronic Health Record (EHR) Integration

## 👨‍💻 Author

**Aadarsh Vikram**

GitHub: https://github.com/Aadarsh-60
