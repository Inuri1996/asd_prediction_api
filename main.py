from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import pickle

app = FastAPI(title="ASD AR Learning - Level Prediction API")

with open('asd_level_model.pkl', 'rb') as f:
    saved = pickle.load(f)

class StudentScores(BaseModel):
    age: float
    eye_contact: float
    name_response: float
    join: float
    turn: float
    lang_receptive: float
    lang_expressive: float
    vocab_receptive: float
    vocab_expressive: float
    pragmatics: float
    functional_com: float
    gross_motor: float
    fine_motor: float
    cognition: float
    speech: float
    literacy: float

@app.get("/")
def home():
    return {"status": "API is running"}

@app.post("/predict")
def predict(scores: StudentScores):
    full_x = np.array([[scores.age, scores.eye_contact, scores.name_response, scores.join,
                         scores.turn, scores.lang_receptive, scores.lang_expressive,
                         scores.vocab_receptive, scores.vocab_expressive, scores.pragmatics,
                         scores.functional_com, scores.gross_motor, scores.fine_motor,
                         scores.cognition, scores.speech, scores.literacy]])

    x_selected = saved['selector'].transform(full_x)
    x_scaled = saved['scaler'].transform(x_selected)
    level = int(saved['model'].predict(x_scaled)[0])
    info = saved['activity_map'][level]

    return {
        "predicted_level": level,
        "research_level": info['research_level'],
        "activity_name": info['activity_name'],
        "activity_description": info['activity_description']
    }