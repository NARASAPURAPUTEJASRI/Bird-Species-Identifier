import os
from flask import Flask, render_template, request, send_from_directory
from transformers import AutoModelForImageClassification, AutoImageProcessor
from PIL import Image
import torch
from pymongo import MongoClient
from google import genai
import json
import re

# ---------------- FLASK APP ----------------
app = Flask(__name__)  # Keep default static folder for CSS/JS

# ---------------- MODEL LOADING ----------------
model_path = "model/bird_classifier"
model = AutoModelForImageClassification.from_pretrained(model_path)
processor = AutoImageProcessor.from_pretrained(model_path)

# ---------------- MONGODB -----------------------
client = MongoClient("mongodb://localhost:27017/")
db = client["bird_app"]
contact_collection = db["contact_queries"]

# ---------------- GEMINI CLIENT -----------------
gemini_client = genai.Client(api_key="AIzaSyDfGQpSpGg-NZXN2pYK7dfrH_tqc0i6Vhs")  # <-- Replace with your key

# ---------------- ROUTE TO SERVE UPLOADED IMAGES ----------------
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory('uploads', filename)

# ---------------- ROUTES ------------------------
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        file = request.files["image"]
        if file:
            img_path = "uploads/" + file.filename
            file.save(img_path)

            # ---------------- IMAGE PREPROCESSING ----------------
            image = Image.open(img_path).convert("RGB")
            inputs = processor(images=image, return_tensors="pt")

            # ---------------- MODEL PREDICTION ----------------
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                predicted_class = logits.argmax(-1).item()

            label = model.config.id2label[predicted_class]

            # ---------------- GEMINI API REQUEST ----------------
            prompt = f"""
            You are an expert ornithologist. Provide details about the bird '{label}'.
            Output ONLY valid JSON with fields:
            common_name, location, food, life_span, speciality.
            If unknown, use "Unknown" or "No info available".
            """

            try:
                response = gemini_client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt
                )
                text = response.text.strip()
                print("RAW GEMINI RESPONSE:", text)  # 🔹 Debug

                try:
                    bird_data = json.loads(text)
                except json.JSONDecodeError:
                    # fallback: extract JSON with regex
                    m = re.search(r"\{.*\}", text, re.DOTALL)
                    if m:
                        try:
                            bird_data = json.loads(m.group())
                        except:
                            bird_data = {}
                    else:
                        bird_data = {}

                bird_info = {
                    "name": bird_data.get("common_name", label),
                    "location": bird_data.get("location", "Unknown"),
                    "food": bird_data.get("food", "Unknown"),
                    "life_span": bird_data.get("life_span", "Unknown"),
                    "speciality": bird_data.get("speciality", "No info available")
                }

            except Exception as e:
                print("Gemini API ERROR:", e)
                bird_info = {
                    "name": label,
                    "location": "Unknown",
                    "food": "Unknown",
                    "life_span": "Unknown",
                    "speciality": "No info available"
                }

            # ---------------- RENDER RESULT ----------------
            return render_template("result.html", bird=bird_info, image_path=img_path)

    return render_template("predict.html")



@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "POST":
        name = request.form["name"]
        email = request.form["email"]
        query = request.form["message"]
        contact_collection.insert_one({
            "name": name,
            "email": email,
            "query": query
        })
        return render_template("contact.html", success=True)
    return render_template("contact.html")


# ---------------- RUN APP ----------------------
if __name__ == "__main__":
    if not os.path.exists("uploads"):
        os.makedirs("uploads")
    app.run(debug=True)



