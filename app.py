from flask import Flask, render_template, request
import os
from werkzeug.utils import secure_filename

from predict import predict_image

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return render_template("index.html")

    file = request.files["file"]

    filename = secure_filename(file.filename)

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    file.save(filepath)

    prediction = predict_image(filepath)

    os.remove(filepath)

    return render_template(
        "index.html",
        prediction=prediction
    )

# @app.route("/predict", methods=["POST"])
# def predict():

#     if "file" not in request.files:
#         return "No file uploaded"

#     file = request.files["file"]

#     if file.filename == "":
#         return "No selected file"

#     filename = secure_filename(file.filename)
#     filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

#     file.save(filepath)

#     result = predict_image(filepath)

#     os.remove(filepath)

#     return result


if __name__ == "__main__":
    app.run(debug=True)