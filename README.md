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
>

---

---

## 📂 Project Structure

```text
Disease-Prediction-System/
│
├── app/
│   ├── static/
│   │   └── style.css
│   ├── templates/
│   │   ├── index.html
│   │   ├── diabetes.html
│   │   ├── heart.html
│   │   ├── kidney.html
│   │   └── result.html
│   ├── app.py
│   └── utils.py
│
├── data/
│   ├── diabetes.csv
│   ├── heart_disease_uci.csv
│   └── kidney_disease.csv
│
├── models/
│   ├── diabetes/
│   ├── heart/
│   └── kidney/
│
├── notebooks/
│   ├── Diabetes_Prediction.ipynb
│   ├── Heart_Disease_Prediction.ipynb
│   └── Kidney_Disease_Prediction.ipynb
│
├── train_models.py
├── requirements.txt
└── README.md
```

---

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/Palash177/Disease-Prediction-System.git
```

### 2. Navigate into the project

```bash
cd Disease-Prediction-System
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 5. Install the dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

### Train the models

```bash
python train_models.py
```

### Run the Flask application

```bash
python app/app.py
```

Open your browser and visit:

```
http://127.0.0.1:5000
```
---

---

## 📸 Application Preview

> Screenshots of the application will be added in a future update.

### Home Page

*Coming Soon*

### Diabetes Prediction

*Coming Soon*

### Heart Disease Prediction

*Coming Soon*

### Kidney Disease Prediction

*Coming Soon*

### Prediction Result

*Coming Soon*

---

---

## 🚀 Future Improvements

- Implement production-ready preprocessing pipelines using Scikit-learn Pipelines.
- Improve the Flask user interface and user experience.
- Add model confidence visualization.
- Deploy the application on Render or Railway.
- Add Docker support.
- Expand the project with additional disease prediction models.
- Improve model performance using advanced feature engineering and hyperparameter tuning.

---

---

## 👨‍💻 Author

**Palash Gupta**

- B.Tech, Bioscience and Bioengineering
- Indian Institute of Technology Guwahati
- Passionate about Artificial Intelligence, Machine Learning, and Biomedical AI.

---

⭐ If you found this project interesting, consider giving it a star!
