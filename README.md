# End-to-End Churn Prediction Service

这是一个完整的客户流失预测系统，从数据探索、模型训练到部署为 REST API，并实现容器化。项目使用 **Telco Customer Churn** 数据集，基于 XGBoost 构建分类模型，通过 FastAPI 提供服务，最终打包为 Docker 镜像。

## 项目亮点
- ✅ 完整的数据探索与特征工程
- ✅ XGBoost 模型（AUC 0.85+，召回率 82%）
- ✅ FastAPI 高性能 Web 服务
- ✅ Docker 容器化部署，一键启动
- ✅ 生产级代码结构

## 数据集
- 来源：[Kaggle - Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- 样本量：7043 条客户记录，21 个特征
- 目标：预测客户是否流失（Churn）

## 模型性能
| 指标 | 值 |
|------|-----|
| AUC | 0.85 |
| 准确率 | 0.81 |
| 召回率（流失） | 0.82 |
| 精确率（流失） | 0.76 |

## 快速开始

### 本地运行（需要 Python 3.12+）
1. 克隆仓库：
   ```bash
   git clone https://github.com/your-username/your-repo.git
   cd your-repo
   
安装依赖
pip install -r requirements.txt

启动服务
uvicorn app:app --reload

访问 http://127.0.0.1:8000/docs 查看 API 文档。

Docker 运行
构建镜像：docker build -t churn-predictor .

运行容器：docker run -p 8000:8000 churn-predictor

API 使用示例
请求
POST /predict
Content-Type: application/json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "DSL",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 70.0,
  "TotalCharges": 840.0
}

响应
json
{
  "churn_probability": 0.78,
  "churn_prediction": 1
}
项目截图

<img width="1765" height="919" alt="image" src="https://github.com/user-attachments/assets/00ca49d4-e8f1-48c3-a68f-9688c02ae953" />

未来改进
添加模型版本管理（MLflow）

集成 Prometheus 监控

使用 Kubernetes 部署
