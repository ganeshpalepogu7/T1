import os
import re
import pickle
import json
import random
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Paths
MODELS_DIR = "models"
DATA_DIR = "data"
STATS_PATH = os.path.join(MODELS_DIR, "stats.json")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "vectorizer.pkl")
TRAIN_DATA_PATH = os.path.join(DATA_DIR, "train_data.txt")

# Global variables for models
vectorizer = None
models = {}
stats_data = {}
train_data_cache = []

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)

def load_resources():
    global vectorizer, models, stats_data, train_data_cache
    
    # 1. Load Vectorizer
    if os.path.exists(VECTORIZER_PATH):
        with open(VECTORIZER_PATH, "rb") as f:
            vectorizer = pickle.load(f)
            
    # 2. Load Models
    for key in ["lr", "nb", "svm"]:
        model_path = os.path.join(MODELS_DIR, f"model_{key}.pkl")
        if os.path.exists(model_path):
            with open(model_path, "rb") as f:
                models[key] = pickle.load(f)
                
    # 3. Load Stats
    if os.path.exists(STATS_PATH):
        with open(STATS_PATH, "r") as f:
            stats_data = json.load(f)
            
    # 4. Cache Train Data for Random Movies
    if os.path.exists(TRAIN_DATA_PATH):
        try:
            # We only read description, title, and genre
            df = pd.read_csv(
                TRAIN_DATA_PATH,
                sep=" ::: ",
                names=["ID", "TITLE", "GENRE", "DESCRIPTION"],
                engine="python"
            )
            df.dropna(subset=["TITLE", "GENRE", "DESCRIPTION"], inplace=True)
            train_data_cache = df.to_dict(orient="records")
        except Exception as e:
            print(f"Error loading train data cache: {e}")

# Helper to check if models are loaded
def check_models_loaded():
    return vectorizer is not None and len(models) == 3

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/stats", methods=["GET"])
def get_stats():
    # If stats are not loaded, load them
    if not stats_data:
        load_resources()
    if not stats_data:
        return jsonify({"error": "Model stats not found. Please run training first."}), 400
    return jsonify(stats_data)

@app.route("/api/random-movie", methods=["GET"])
def get_random_movie():
    if not train_data_cache:
        load_resources()
    if not train_data_cache:
        return jsonify({"error": "Dataset not found. Please run training first."}), 400
    
    movie = random.choice(train_data_cache)
    return jsonify({
        "id": movie["ID"],
        "title": movie["TITLE"],
        "genre": movie["GENRE"],
        "description": movie["DESCRIPTION"]
    })

@app.route("/api/predict", methods=["POST"])
def predict():
    if not check_models_loaded():
        load_resources()
        if not check_models_loaded():
            return jsonify({"error": "Models or vectorizer are not trained or loaded. Please run train.py first."}), 400
            
    data = request.get_json() or {}
    text = data.get("text", "")
    model_key = data.get("model", "lr")
    
    if not text:
        return jsonify({"error": "No description text provided."}), 400
        
    if model_key not in models:
        return jsonify({"error": f"Invalid model key. Choose from: lr, nb, svm"}), 400
        
    cleaned = clean_text(text)
    features = vectorizer.transform([cleaned])
    clf = models[model_key]
    
    # Predict genre
    prediction = clf.predict(features)[0]
    
    # Get probabilities/confidence scores
    classes = clf.classes_
    probabilities_dict = {}
    
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(features)[0]
        for c, p in zip(classes, probs):
            probabilities_dict[c] = float(p)
    elif hasattr(clf, "decision_function"):
        # For SVM, convert decision function scores to pseudo-probabilities via softmax
        decision_scores = clf.decision_function(features)[0]
        # softmax of decision scores
        probs = softmax(decision_scores)
        for c, p in zip(classes, probs):
            probabilities_dict[c] = float(p)
            
    # Sort probabilities descending
    sorted_probs = sorted(probabilities_dict.items(), key=lambda x: x[1], reverse=True)
    top_5_probs = [{"genre": item[0], "probability": item[1]} for item in sorted_probs[:5]]
    
    return jsonify({
        "predicted_genre": prediction,
        "model": model_key,
        "probabilities": top_5_probs
    })

if __name__ == "__main__":
    load_resources()
    # Check if we have templates and static directories
    os.makedirs("templates", exist_ok=True)
    os.makedirs("static", exist_ok=True)
    
    app.run(debug=True, port=5000)
