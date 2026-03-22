import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import xgboost as xgb
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, accuracy_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# 1. 加载数据（使用公开URL，若网络不通可改为本地路径）
print("加载数据...")
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')


# 2. 基础预处理
print("数据形状:", df.shape)
# 处理 TotalCharges 中的空字符串
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
median_val = df['TotalCharges'].median()
df['TotalCharges'] = df['TotalCharges'].fillna(median_val)

# 删除 customerID
df.drop('customerID', axis=1, inplace=True)

# 目标变量编码
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# 3. 特征工程
X = df.drop('Churn', axis=1)
y = df['Churn']

# 类别列编码
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

# 数值列标准化
numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
scaler = StandardScaler()
X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

# 4. 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 5. 训练模型（处理不平衡）
scale_pos_weight = len(y_train[y_train==0]) / len(y_train[y_train==1])
model = xgb.XGBClassifier(
    scale_pos_weight=scale_pos_weight,
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)
print("训练模型...")
model.fit(X_train, y_train)

# 6. 评估
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]
print("\n模型评估结果:")
print(f"准确率: {accuracy_score(y_test, y_pred):.4f}")
print(f"AUC: {roc_auc_score(y_test, y_pred_proba):.4f}")
print("\n分类报告:\n", classification_report(y_test, y_pred, target_names=['未流失', '流失']))
print("混淆矩阵:\n", confusion_matrix(y_test, y_pred))

# 7. 保存模型和预处理工具
print("\n保存模型和预处理工具...")
joblib.dump(model, 'churn_model.pkl')
joblib.dump(label_encoders, 'label_encoders.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("文件已保存: churn_model.pkl, label_encoders.pkl, scaler.pkl")

# 可选：绘制特征重要性
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)
plt.figure(figsize=(10,6))
sns.barplot(x='importance', y='feature', data=feature_importance.head(10))
plt.title('Top 10 Feature Importance')
plt.tight_layout()
plt.savefig('feature_importance.png')
print("特征重要性图已保存为 feature_importance.png")
plt.show()