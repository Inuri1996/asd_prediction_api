"""
ASD Support Level API
---------------------
Predicts a child's communication support level (1 = Pre-Communication,
2 = Emerging, 3 = Developing) from three key assessment scores, using the
model saved from the Colab notebook (asd_level_model.pkl).

Screening support only - not a clinical diagnosis.
"""
import os
import re

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

MODEL_PATH = os.getenv("MODEL_PATH", "asd_level_model.pkl")
API_KEY = os.getenv("API_KEY")  # optional: if set, clients must send header X-API-Key
LEVEL_NAMES = {1: "Pre-Comm", 2: "Emerging", 3: "Developing"}
DISCLAIMER = "Screening support only - not a clinical diagnosis. A therapist makes the final decision."

# ---- load the model once, when the server starts -------------------------
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"Model file '{MODEL_PATH}' not found. Put asd_level_model.pkl next to main.py.")
bundle = joblib.load(MODEL_PATH)


def slug(name: str) -> str:
    """'Functional Com.' -> 'functional_com'"""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


FEATURES = bundle["features"]                       # ['Functional Com.', 'Join', 'Name Response']
REQUEST_FIELDS = [slug(f) for f in FEATURES]        # ['functional_com', 'join', 'name_response']
if REQUEST_FIELDS != ["functional_com", "join", "name_response"]:
    raise RuntimeError(f"Model features {FEATURES} do not match the API request fields.")

# ---- request / response models -------------------------------------------
class Scores(BaseModel):
    """Key scores, each 1-4. Other fields (age, other skills) may be sent; they are ignored here."""
    model_config = ConfigDict(extra="ignore")
    functional_com: int = Field(..., ge=1, le=4, description="Functional Com. score (1-4)")
    join: int = Field(..., ge=1, le=4, description="Join score (1-4)")
    name_response: int = Field(..., ge=1, le=4, description="Name Response score (1-4)")


class Prediction(BaseModel):
    level: int
    name: str
    votes: dict
    mean_score: float
    flag: str
    note: str
    knn_probs: dict
    disclaimer: str


def check_key(x_api_key: str | None = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")


# ---- the same logic as predict_level() in the notebook -------------------
def predict_level(scores: dict, b=bundle) -> dict:
    row = pd.DataFrame([{f: scores[slug(f)] for f in b["features"]}])
    pk = int(b["knn"].predict(row)[0])
    pl = int(b["lda"].predict(row)[0])
    pp = int(b["proto"].predict(row)[0])
    proba = b["knn"].predict_proba(row)[0]

    mean3 = float(row.iloc[0].mean())
    r = b["ranges"]
    in_range = (mean3 <= r[1][1] + 1e-9) or (r[2][0] - 1e-9 <= mean3 <= r[2][1] + 1e-9) \
               or (mean3 >= r[3][0] - 1e-9)
    agree = len({pk, pl, pp}) == 1

    if agree and in_range:
        flag, note = "HIGH", "All 3 models agree and the profile matches known children."
    elif not in_range:
        flag, note = "BORDERLINE", "Scores fall between known level ranges - clinician review recommended."
    else:
        flag, note = "MODERATE", "Models disagree slightly - interpret with care."

    return {
        "level": pk,
        "name": LEVEL_NAMES[pk],
        "votes": {"KNN": pk, "LDA": pl, "Prototype": pp},
        "mean_score": round(mean3, 2),
        "flag": flag,
        "note": note,
        "knn_probs": {LEVEL_NAMES[int(c)]: round(float(p), 2) for c, p in zip(b["knn"].classes_, proba)},
        "disclaimer": DISCLAIMER,
    }


# ---- the API --------------------------------------------------------------
app = FastAPI(
    title="ASD Support Level API",
    version="1.0.0",
    description="Predicts a child's communication support level from three key assessment scores. " + DISCLAIMER,
)

# Allows browsers/web apps to call the API. For production, replace "*" with your app's address.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/")
def root():
    return {"service": "ASD Support Level API", "status": "ok", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/model-info")
def model_info():
    return {
        "prediction_features": FEATURES,
        "request_fields": REQUEST_FIELDS,
        "levels": LEVEL_NAMES,
        "trained_on": bundle.get("trained_on"),
        "training_children": bundle.get("train_n"),
        "loocv_accuracy": bundle.get("loocv_acc"),
        "note": "Preliminary model trained on 15 children. " + DISCLAIMER,
    }


@app.post("/predict", response_model=Prediction, dependencies=[Depends(check_key)])
def predict(scores: Scores):
    return predict_level(scores.model_dump())
