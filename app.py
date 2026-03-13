import os
import json
import numpy as np
from flask import Flask, render_template, request, redirect
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from gtts import gTTS

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
AUDIO_FOLDER = "static/audio"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(AUDIO_FOLDER, exist_ok=True)

# ================= LOAD MODEL =================
model = load_model("saved_models/model.keras")

# ================= LOAD CLASS INDICES =================
with open("class_indices.json") as f:
    class_indices = json.load(f)

# Reverse mapping
index_to_class = {v: k for k, v in class_indices.items()}
classes = list(class_indices.keys())

print("Loaded classes:", classes)

# ================= DISEASE INFO =================
disease_names = {
    "healthy": "Healthy Leaf",
    "bacterial": "Bacterial Leaf Blight",
    "brownspot": "Brown Spot Disease",
    "nonrice": "Non-Rice Image"
}

details = {
    "healthy": {
        "desc_en": "The leaf is healthy and green in color.",
        "remedy_en": "No treatment is required.",
        "desc_kn": "ಎಲೆ ಆರೋಗ್ಯಕರವಾಗಿದೆ.",
        "remedy_kn": "ಚಿಕಿತ್ಸೆ ಅಗತ್ಯವಿಲ್ಲ."
    },
    "bacterial": {
        "desc_en": "Yellow streaks indicate bacterial leaf blight.",
        "remedy_en": "Apply copper-based bactericide.",
        "desc_kn": "ಹಳದಿ ಗೆರೆಗಳು ಬ್ಯಾಕ್ಟೀರಿಯಾ ರೋಗದ ಲಕ್ಷಣ.",
        "remedy_kn": "ಕಾಪರ್ ಔಷಧಿ ಸಿಂಪಡಿಸಿ."
    },
    "brownspot": {
        "desc_en": "Brown circular spots seen on the leaf.",
        "remedy_en": "Apply fungicide spray.",
        "desc_kn": "ಕಂದು ಕಲೆಗಳು ಕಾಣಿಸುತ್ತವೆ.",
        "remedy_kn": "ಫಂಗಿಸೈಡ್ ಬಳಸಿ."
    },
    "nonrice": {
        "desc_en": "This is not a rice leaf image.",
        "remedy_en": "Upload a proper rice leaf image.",
        "desc_kn": "ಇದು ಅಕ್ಕಿ ಎಲೆ ಅಲ್ಲ.",
        "remedy_kn": "ಸರಿಯಾದ ಚಿತ್ರವನ್ನು ಅಪ್ಲೋಡ್ ಮಾಡಿ."
    }
}

# ================= LOGIN =================
@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        if request.form["username"] == "user" and request.form["password"] == "user123":
            return redirect("/home")
    return render_template("login.html")


@app.route("/home")
def home():
    return render_template("home.html")


# ================= PREDICT =================
@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["file"]
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    img = image.load_img(filepath, target_size=(224,224))
    img_array = image.img_to_array(img)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    probs = model.predict(img_array)[0]

    # Get highest probability class
    idx = int(np.argmax(probs))
    confidence = float(probs[idx]) * 100

    result_class = index_to_class[idx]

    # DO NOT override with confidence threshold
    # Only check if model itself predicts nonrice strongly
    nonrice_index = class_indices["nonrice"]

    if idx == nonrice_index:
        result_class = "nonrice"

    display_name = disease_names[result_class]
    info = details[result_class]

    result_text = f"{display_name} ({confidence:.2f}% Confidence)"

    en_path = os.path.join(AUDIO_FOLDER, "en.mp3")
    kn_path = os.path.join(AUDIO_FOLDER, "kn.mp3")

    gTTS(info["desc_en"] + " " + info["remedy_en"], lang="en").save(en_path)
    gTTS(info["desc_kn"] + " " + info["remedy_kn"], lang="kn").save(kn_path)

    return render_template(
        "result.html",
        result=result_text,
        image_path="/" + filepath,
        desc_en=info["desc_en"],
        remedy_en=info["remedy_en"],
        desc_kn=info["desc_kn"],
        remedy_kn=info["remedy_kn"],
        audio_en="/" + en_path,
        audio_kn="/" + kn_path,
        probs=(probs*100).tolist(),
        labels=classes
    )


if __name__ == "__main__":
    app.run(debug=True)