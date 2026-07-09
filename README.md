# 🩺 Disease Prediction System

An end-to-end Machine Learning application that predicts the likelihood of **Diabetes**, **Heart Disease**, and **Chronic Kidney Disease** using clinical and laboratory data.

The project demonstrates the complete machine learning workflow, including:

- Data preprocessing
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Model Training
- Model Comparison
- Neural Networks using TensorFlow
- Model Saving
- Flask Web Application

---

## 🚀 Features

- Predicts three different diseases
- Data cleaning and preprocessing
- Missing value handling
- Feature scaling
- Multiple Machine Learning algorithms
- TensorFlow Neural Network
- Automatic best model selection
- Saved trained models
- Flask web interface

---

---

## 🛠️ Technologies Used

- Python 3.12
- Pandas
- NumPy
- Scikit-learn
- TensorFlow / Keras
- Flask
- Joblib
- Matplotlib
- Jupyter Notebook

---

## 🤖 Machine Learning Models

The following machine learning algorithms were trained and compared:

- Logistic Regression
- Decision Tree
- Random Forest
- Neural Network (TensorFlow / Keras)

The best-performing model for each dataset was saved and integrated into the Flask application.

---

---

## 📊 Model Performance

| Disease | Best Model | Accuracy |
|----------|------------|----------|
| Diabetes | Logistic Regression | **75.32%** |
| Heart Disease | Random Forest | **83.70%** |
| Chronic Kidney Disease | Logistic Regression | **100.00%** |

> **Note:** The Kidney Disease dataset achieved very high performance because the dataset is highly separable after preprocessing. Future work will include testing on larger and more diverse datasets to better evaluate model generalization.
