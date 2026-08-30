# 🏥 AI Multi-Disease Prediction & Health Information System

An end-to-end Machine Learning web application that predicts the likelihood of multiple diseases based on user-provided health data.

The application also provides general health, treatment, and medication information when a higher likelihood of a disease is predicted.

> ⚠️ This project is for educational and demonstration purposes only. It is not a medical diagnosis or prescription system.

---

# 📌 Features

This application currently supports:

- 🩸 Diabetes Prediction
- ❤️ Heart Disease Prediction
- 🧠 Parkinson's Disease Prediction
- 🤖 Machine Learning-based predictions
- 💊 General medication information
- 🥗 Lifestyle recommendations
- 👨‍⚕️ Doctor consultation guidance
- 🎨 Professional healthcare UI
- 📊 Multiple trained ML models
- 🌐 Interactive Streamlit web application

---

# 🏗️ Project Architecture

```text
                    User Input
                        │
                        ▼
              ┌───────────────────┐
              │  Streamlit Web UI │
              └───────────────────┘
                        │
                        ▼
              ┌───────────────────┐
              │ ML Prediction     │
              │ Models            │
              └───────────────────┘
                        │
                        ▼
                Disease Prediction
                        │
              ┌─────────┴─────────┐
              │                   │
              ▼                   ▼
      Higher Likelihood      Lower Likelihood
              │                   │
              ▼                   ▼
      Health Information      Show Result
              │
              ▼
      Lifestyle Recommendations
              │
              ▼
       Doctor Consultation