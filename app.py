from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from sklearn.cluster import KMeans
from ultralytics import YOLO
from PIL import Image
import requests

app = Flask(__name__)
CORS(app)

print("🔥 SERVER RUNNING 🔥")

# ================= YOLO (LOCAL) =================
yolo_model = YOLO("yolov8n.pt")

# ================= ROBOFLOW (ONLINE) =================
ROBOFLOW_API_KEY = "l64OWHnD1QS0UhyA2NhJ"
MODEL_ID = "garbage-waste-sorting-kfsdc/1"

def classify_with_roboflow(filepath):
    try:
        with open(filepath, "rb") as image:
            response = requests.post(
                f"https://serverless.roboflow.com/{MODEL_ID}",
                params={"api_key": ROBOFLOW_API_KEY},
                files={"file": image},
                timeout=10
            )
        return response.json()
    except Exception as e:
        print("Roboflow Error:", e)
        return {}

# ================= ROUTE OPTIMIZATION =================
@app.route('/optimize', methods=['POST'])
def optimize():
    bins = request.json
    coords = np.array([[b['latitude'], b['longitude']] for b in bins])

    kmeans = KMeans(n_clusters=3, random_state=0)
    kmeans.fit(coords)

    clusters = kmeans.labels_

    result = []
    for i, b in enumerate(bins):
        result.append({
            "binCode": b["binCode"],
            "cluster": int(clusters[i])
        })

    return jsonify(result)

# ================= IMAGE CLASSIFICATION =================
@app.route('/classify', methods=['POST'])
def classify():
    file = request.files.get('file')

    if not file:
        return jsonify({"error": "No file uploaded"}), 400

    image = Image.open(file.stream).convert("RGB")
    img = np.array(image)

    filepath = "temp.jpg"
    image.save(filepath)

    results = yolo_model(img)

    detected_objects = []

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = yolo_model.names[cls]
            detected_objects.append(label)

    print("Detected:", detected_objects)

    # ===== STEP 2: CATEGORY MAPPING =====
    detected_objects = [obj.lower() for obj in detected_objects]

    # 🧴 PLASTIC
    if any(obj in ["bottle", "cup", "plastic"] for obj in detected_objects):
        return jsonify({
            "category": "plastic",
            "source": "yolo",
            "detected_objects": detected_objects
        })

    # 🍌 ORGANIC
    if any(obj in ["banana", "apple", "orange", "food", "fruit"] for obj in detected_objects):
        return jsonify({
            "category": "organic",
            "source": "yolo",
            "detected_objects": detected_objects
        })

    # 🔩 METAL
    if any(obj in ["can", "knife", "scissors", "spoon", "fork", "key"] for obj in detected_objects):
        return jsonify({
            "category": "metal",
            "source": "yolo",
            "detected_objects": detected_objects
        })

    # 🏥 MEDICAL
    if any(obj in ["syringe", "mask", "glove", "bandage"] for obj in detected_objects):
        return jsonify({
            "category": "medical",
            "source": "yolo",
            "detected_objects": detected_objects
        })
    # ===== ROBOFLOW =====
    rf_result = classify_with_roboflow(filepath)
    predictions = rf_result.get("predictions", [])

    if predictions:
        top = predictions[0]
        label = top["class"].lower()

        if label in ["plastic", "bottle", "cup"]:
            category = "plastic"
        elif label in ["organic", "food", "banana", "apple"]:
            category = "organic"
        elif label in ["metal", "can"]:
            category = "metal"
        else:
            category = "unknown"

        return jsonify({
            "category": category,
            "confidence": top.get("confidence", 0),
            "source": "roboflow",
            "detected_objects": detected_objects
        })

    return jsonify({
        "category": "unknown",
        "source": "none",
        "detected_objects": detected_objects
    })
# ================= HEALTH CHECK =================
@app.route('/')
def home():
    return "SERVER WORKING"

@app.route('/check')
def check():
    return "OK"

# ================= RUN =================
if __name__ == "__main__":
    app.run(port=5001, debug=True)

    
    