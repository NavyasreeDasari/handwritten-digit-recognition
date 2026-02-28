# ✍️ Handwritten Digit Recognition using CNN

An end-to-end Deep Learning project that classifies handwritten digits (0–9) using a Convolutional Neural Network trained on the MNIST dataset.  
The project includes model training, evaluation, and an interactive Streamlit web app where users can draw digits and get real-time predictions.

---

## 🚀 Project Overview

This project demonstrates:

- Convolutional Neural Networks (CNN)
- Image preprocessing techniques
- Model evaluation using confusion matrix & classification report
- Regularization using Dropout
- Early stopping to prevent overfitting
- Model saving and loading
- Real-time inference via Streamlit drawing canvas

Dataset used: MNIST (70,000 grayscale images of handwritten digits)

---

## 🧠 Model Architecture

Input (28x28x1)
→ Conv2D (32 filters, 3x3)
→ MaxPooling
→ Conv2D (64 filters, 3x3)
→ MaxPooling
→ Flatten
→ Dense (128)
→ Dropout (0.5)
→ Dense (10, Softmax)

Test Accuracy: ~99%

---

## 📊 Model Evaluation

- Accuracy Score
- Confusion Matrix
- Classification Report (Precision, Recall, F1-score)
- Validation vs Training accuracy visualization

---

## 🖥️ Streamlit Web App

Users can:
- Draw a digit (0–9)
- Click Predict
- View predicted digit
- See probability distribution chart

Run locally:

```bash
streamlit run app.py