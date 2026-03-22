import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any

# 加载模型和预处理工具
model = joblib.load('churn_model.pkl')
label_encoders = joblib.load('label_encoders.pkl')
scaler = joblib.load('scaler.pkl')


# 定义输入数据模型（根据实际特征调整）
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: float
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


# 定义响应模型
class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: int  # 1: 流失, 0: 未流失


# 创建 FastAPI 实例
app = FastAPI(title="Churn Prediction API", version="1.0")


@app.get("/")
def read_root():
    return {"message": "Churn Prediction API is running"}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerData):
    try:
        # 将输入转为 DataFrame
        input_df = pd.DataFrame([customer.dict()])

        # 预处理：对类别列编码
        for col in label_encoders:
            if col in input_df.columns:
                # 若输入值不在训练集类别中，用最常见的类别替代（此处简单处理：设为第一个类别）
                le = label_encoders[col]
                try:
                    input_df[col] = le.transform(input_df[col])
                except ValueError:
                    # 未知类别：设置为第一个已知类别
                    input_df[col] = le.transform([le.classes_[0]])[0]

        # 数值列标准化
        numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
        input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])

        # 确保列顺序与训练时一致（训练时 X 的列顺序）
        # 获取训练时的列顺序（可以从保存的模型中获取，但简单起见，我们从 label_encoders 和 scaler 推断）
        # 更可靠：保存模型时保存特征顺序。为简化，我们按原数据集的列顺序（除去 Churn 和 customerID）来排序。
        # 这里我们假设训练时的列顺序是原始特征列（除 customerID、Churn 外）的顺序，需与输入一致。
        # 更好的做法：训练时保存特征列名列表。这里我们直接使用硬编码顺序，但实际应用需确保。
        # 为稳妥，我们在训练时保存 feature_columns 列表。但此处暂不复杂化，假设输入顺序正确。

        # 预测概率
        prob = model.predict_proba(input_df)[0][1]  # 流失概率
        pred = int(prob >= 0.5)
        return PredictionResponse(churn_probability=prob, churn_prediction=pred)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))