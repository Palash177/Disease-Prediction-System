

# Disease Prediction System

A machine learning project that predicts the likelihood of three diseases using clinical and laboratory data:

- Diabetes
- Heart Disease
- Chronic Kidney Disease

The project includes data preprocessing, model training, model comparison, neural networks using TensorFlow, model persistence, and a Flask web application.

---

## Features

- Data preprocessing and cleaning
- Missing value handling
- Feature encoding and scaling
- Multiple ML algorithms
- TensorFlow neural network
- Automatic best-model selection
- Saved trained models
- Flask web interface

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TensorFlow / Keras
- Flask
- Joblib

---

## Models Evaluated

- Logistic Regression
- Decision Tree
- Random Forest
- Neural Network

---

## Project Structure

```text
Disease-Prediction/
│
├── app/
├── data/
├── models/
├── notebooks/
├── train_models.py
├── requirements.txt
└── README.md
```

---

## Results

| Disease | Best Model | Accuracy |
|---------|------------|----------|
| Diabetes | Logistic Regression | 75.32% |
| Heart Disease | Random Forest | 83.70% |
| Kidney Disease | Logistic Regression | 100.00% |

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Run the Training Pipeline

```bash
python train_models.py
```

---

## Run the Flask Application

```bash
python app/app.py
```

---

## Future Improvements

- Save complete preprocessing pipelines
- Improve Flask interface
- Better probability calibration
- Deploy online
- Version 2 with production-ready architecture

---

## Author

**Palash Gupta**

B.Tech, Bioscience and Bioengineering
Indian Institute of Technology Guwahati