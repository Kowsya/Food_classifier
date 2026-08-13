
import os, joblib, pandas as pd, numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
 
app = FastAPI(title="Indian Food AI Analyzer")
 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)
 
BASE = os.path.dirname(os.path.abspath(__file__))
 
model   = joblib.load(os.path.join(BASE, "food_model.joblib"))
scaler  = joblib.load(os.path.join(BASE, "scaler.joblib"))
food_df = pd.read_csv(os.path.join(BASE, "food_data.csv"))
 
FEATURE_COLS = [
    "Calories (kcal)", "Carbohydrates (g)", "Protein (g)",
    "Fats (g)", "Free Sugar (g)", "Fibre (g)", "Sodium (mg)",
    "Calcium (mg)", "Iron (mg)", "Vitamin C (mg)", "Folate (µg)"
]
 
CATEGORY_MAP = {0: "Healthy", 1: "Moderate", 2: "Unhealthy"}
RECOMMENDATIONS = {
    "Healthy"   : "Great choice! This food is nutritionally well-balanced. Include it regularly in your diet.",
    "Moderate"  : "This food is moderately nutritious. Watch your portion size and pair it with vegetables or salad.",
    "Unhealthy" : "This food is high in calories or unhealthy nutrients. Enjoy occasionally and in small portions.",
}
 
class FoodRequest(BaseModel):
    food: str
 
@app.get("/", response_class=HTMLResponse)
def home():
    with open(os.path.join(BASE, "index.html")) as f:
        return f.read()
 
@app.post("/predict")
def predict(req: FoodRequest):
    match = food_df[food_df["Dish Name"].str.lower().str.contains(req.food.lower(), na=False)]
    if match.empty:
        return JSONResponse(status_code=404, content={"error": f"Food '{req.food}' not found in dataset."})
    row = match.iloc[0]
    features = row[FEATURE_COLS].values.reshape(1, -1)
    features_sc = scaler.transform(features)
    pred  = model.predict(features_sc)[0]
    proba = model.predict_proba(features_sc)[0]
    cat   = CATEGORY_MAP[pred]
    return {
        "food"           : row["Dish Name"],
        "category"       : cat,
        "confidence"     : round(float(proba[pred]) * 100, 1),
        "calories"       : round(float(row["Calories (kcal)"]), 1),
        "protein"        : round(float(row["Protein (g)"]), 1),
        "carbs"          : round(float(row["Carbohydrates (g)"]), 1),
        "fat"            : round(float(row["Fats (g)"]), 1),
        "fibre"          : round(float(row["Fibre (g)"]), 1),
        "sodium"         : round(float(row["Sodium (mg)"]), 1),
        "sugar"          : round(float(row["Free Sugar (g)"]), 1),
        "nutrition_score": round(float(row["nutrition_score"]), 1),
        "recommendation" : RECOMMENDATIONS[cat],
    }
 
@app.get("/search")
def search(q: str = ""):
    if not q:
        return []
    results = food_df[food_df["Dish Name"].str.lower().str.contains(q.lower(), na=False)]
    return results["Dish Name"].head(8).tolist()
