from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

logistic_model = joblib.load("logistic_model.pkl")
tree_model = joblib.load("decision_tree_model.pkl")

@app.get("/")
def home():
    return {"status": "API running"}

@app.post("/predict")
def predict(data: dict):
    usage = data["daily_usage_gb"]
    streaming = data["streaming_hours"]
    model_type = data["model"]  # "logistic" or "tree"

    X = [[usage, streaming]]

    if model_type == "logistic":
        pred = logistic_model.predict(X)[0]
    else:
        pred = tree_model.predict(X)[0]

    result = "Yes" if pred == 1 else "No"

    return {"recommend_premium": result}
