from flask import Flask, render_template, request
import os
from model.nlp_processor import extract_features
from model.matcher import match_animal
from model.detector import detect_image, detect_video

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":

        user_input = request.form.get("description")
        file = request.files.get("file")

        animals = []
        score = 0
        mode = ""
        media_path = None

        # 🔹 TEXT MODE
        if user_input and user_input.strip() != "":
            mode = "text"
            features = extract_features(user_input)
            animals_data, score = match_animal(features)
            animals = [a["name"] for a in animals_data]

        # 🔹 IMAGE / VIDEO MODE
        elif file and file.filename != "":
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(filepath)

            filename = file.filename.lower()

            if filename.endswith((".jpg", ".jpeg", ".png")):
                mode = "image"
                animals, media_path = detect_image(filepath)

            elif filename.endswith((".mp4", ".avi", ".mov")):
                mode = "video"
                animals, media_path = detect_video(filepath)

        if not animals:
            animals = ["No match found"]

        return render_template(
            "result.html",
            animals=animals,
            score=score,
            mode=mode,
            media_path=media_path
        )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)