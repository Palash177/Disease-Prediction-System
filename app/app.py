

from flask import Flask, render_template, request
from utils import predict_diabetes, predict_heart, predict_kidney

app = Flask(__name__)


@app.route("/")
def home():
    """Home page."""
    return render_template("index.html")


@app.route("/diabetes")
def diabetes():
    """Diabetes prediction page."""
    return render_template("diabetes.html")


@app.route("/heart")
def heart():
    """Heart disease prediction page."""
    return render_template("heart.html")


@app.route("/kidney")
def kidney():
    """Kidney disease prediction page."""
    return render_template("kidney.html")




# Diabetes prediction route
@app.route("/predict/diabetes", methods=["POST"])
def predict_diabetes_route():
    prediction, probability = predict_diabetes(request.form)

    return render_template(
        "result.html",
        disease="Diabetes",
        prediction=prediction,
        probability=probability,
    )


# Heart disease prediction route
@app.route("/predict/heart", methods=["POST"])
def predict_heart_route():
    prediction, probability = predict_heart(request.form)

    return render_template(
        "result.html",
        disease="Heart Disease",
        prediction=prediction,
        probability=probability,
    )


# Kidney disease prediction route
@app.route("/predict/kidney", methods=["POST"])
def predict_kidney_route():
    prediction, probability = predict_kidney(request.form)

    return render_template(
        "result.html",
        disease="Kidney Disease",
        prediction=prediction,
        probability=probability,
    )


if __name__ == "__main__":
    app.run(debug=True)