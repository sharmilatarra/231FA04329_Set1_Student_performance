from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()

model = joblib.load("student_model.pkl")

class Student(BaseModel):
    study_hours: float
    attendance_pct: float
    assignment_score: float
    internal_marks: float
    internet_access: str

@app.get("/")
def home():
    return {"message": "Student Performance Prediction API"}

@app.post("/predict")
def predict(student: Student):
    data = pd.DataFrame([student.dict()])
    prediction = model.predict(data)[0]

    return {"prediction": str(prediction)}

