# Chạy bằng lệnh: uvicorn src.main:app --reload

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import pickle
import numpy as np
from src.models import DiabetesANN

app = FastAPI(title="Hệ thống Chẩn đoán Tiểu đường API")

# Cấu hình CORS để Frontend chạy file HTML cục bộ có thể gọi được API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Tải scaler và mô hình khi khởi động server
with open('saved_artifacts/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

model = DiabetesANN(input_size=8)
model.load_state_dict(torch.load('saved_artifacts/best_model.pth'))
model.eval()

# Khai báo cấu trúc dữ liệu nhận từ Frontend
class PatientData(BaseModel):
    gender: int
    age: float
    hypertension: int
    heart_disease: int
    smoking_history: int
    bmi: float
    HbA1c_level: float
    blood_glucose_level: float

@app.post("/predict")
def predict_diabetes(data: PatientData):
    # 1. Chuyển đổi dữ liệu JSON thành mảng Numpy
    input_data = np.array([[
        data.gender, data.age, data.hypertension, data.heart_disease,
        data.smoking_history, data.bmi, data.HbA1c_level, data.blood_glucose_level
    ]])
    
    # 2. Chuẩn hóa dữ liệu bằng Scaler đã lưu
    input_scaled = scaler.transform(input_data)
    input_tensor = torch.tensor(input_scaled, dtype=torch.float32)
    
    # 3. Đưa qua mô hình AI
    with torch.no_grad():
        probability = model(input_tensor).item()
    
    # 4. Trả về kết quả
    is_diabetic = bool(probability > 0.5)
    return {
        "probability": round(probability * 100, 2),
        "prediction": "Nguy cơ cao mắc bệnh" if is_diabetic else "An toàn",
        "is_danger": is_diabetic
    }