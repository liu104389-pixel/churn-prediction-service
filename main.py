import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文显示（可选，避免中文乱码）
plt.rcParams['font.sans-serif'] = ['SimHei']   # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False     # 用来正常显示负号

# 从URL加载数据
url = 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
df = pd.read_csv(url)

print("数据加载完成")

# 查看前5行
df.head()

# 数据形状
print(f"数据集形状: {df.shape}")

# 基本信息
df.info()

# 统计摘要
df.describe(include='all')

# 检查缺失值
df.isnull().sum()

# TotalCharges 可能包含空字符串，转为数值型，缺失值会变成NaN
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
print("TotalCharges 缺失值个数:", df['TotalCharges'].isnull().sum())

# 先计算中位数
median_val = df['TotalCharges'].median()
# 再赋值
df['TotalCharges'] = df['TotalCharges'].fillna(median_val)

# 确认没有缺失值
df.isnull().sum()

# 流失率统计
churn_counts = df['Churn'].value_counts()
print(churn_counts)
print(f"流失率: {churn_counts['Yes'] / len(df) * 100:.2f}%")

# 可视化
plt.figure(figsize=(6,4))
sns.countplot(x='Churn', data=df)
plt.title('客户流失分布')
plt.show()

# 选择数值列
numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

# 直方图
df[numeric_cols].hist(bins=30, figsize=(12,8))
plt.tight_layout()
plt.show()

# 箱线图（按流失分组）
fig, axes = plt.subplots(1, 3, figsize=(15,5))
for i, col in enumerate(numeric_cols):
    sns.boxplot(x='Churn', y=col, data=df, ax=axes[i])
    axes[i].set_title(f'{col} 按流失分组')
plt.tight_layout()
plt.show()

# 合同类型
plt.figure(figsize=(8,5))
sns.countplot(x='Contract', hue='Churn', data=df)
plt.title('合同类型 vs 流失')
plt.show()

# 是否有网络服务
plt.figure(figsize=(8,5))
sns.countplot(x='InternetService', hue='Churn', data=df)
plt.title('网络服务 vs 流失')
plt.show()

# 付款方式
plt.figure(figsize=(10,5))
sns.countplot(x='PaymentMethod', hue='Churn', data=df)
plt.xticks(rotation=45)
plt.title('付款方式 vs 流失')
plt.show()

'''
## 关键结论

1. **数据规模**：共 7043 条样本，流失客户占 26.58%，存在轻微不平衡。
2. **缺失值**：`TotalCharges` 原本有 11 个空字符串，已用中位数填充。
3. **数值特征**：
   - `tenure`（在网时长）：非流失用户平均时长显著更长。
   - `MonthlyCharges`（月费）：流失用户月费普遍较高。
   - `TotalCharges`（总费用）：非流失用户总费用更高。
4. **类别特征**：
   - **合同类型**：月付合同的流失率远高于年付和两年合同。
   - **网络服务**：光纤用户的流失率明显高于 DSL 和无网络用户。
   - **付款方式**：电子支票付款的客户流失率最高。
5. **建模建议**：
   - 类别特征需编码（One-hot 或 Label Encoding）。
   - 考虑处理样本不平衡（如 SMOTE 或 class_weight）。
   - 优先关注 `tenure`、`Contract`、`MonthlyCharges` 等强相关特征。
'''

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# 复制数据（避免修改原始df）
data = df.copy()

# 删除 customerID（无预测价值）
data.drop('customerID', axis=1, inplace=True)

# 目标变量编码：Yes->1, No->0
data['Churn'] = data['Churn'].map({'Yes': 1, 'No': 0})

# 分离特征和目标
X = data.drop('Churn', axis=1)
y = data['Churn']

print("特征形状:", X.shape)
print("目标分布:\n", y.value_counts())

# 识别类别列（object类型）
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
print("类别列:", categorical_cols)

# 使用 LabelEncoder 对每个类别列编码
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le
    print(f"{col} 编码映射: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# 数值列（注意：tenure, MonthlyCharges, TotalCharges）
numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

# 标准化
scaler = StandardScaler()
X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

print("数值特征标准化完成")
print(X[numeric_cols].head())

# 划分（70% 训练，30% 测试，保持分层）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"训练集大小: {X_train.shape[0]}")
print(f"测试集大小: {X_test.shape[0]}")
print(f"训练集流失率: {y_train.mean():.2%}")
print(f"测试集流失率: {y_test.mean():.2%}")

import xgboost as xgb
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, accuracy_score

# 计算样本权重（处理类别不平衡）
scale_pos_weight = len(y_train[y_train==0]) / len(y_train[y_train==1])

# 训练 XGBoost 模型
model = xgb.XGBClassifier(
    scale_pos_weight=scale_pos_weight,
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)

model.fit(X_train, y_train)

# 预测
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# 评估
print("准确率:", accuracy_score(y_test, y_pred))
print("AUC:", roc_auc_score(y_test, y_pred_proba))
print("\n分类报告:\n", classification_report(y_test, y_pred, target_names=['未流失', '流失']))
print("混淆矩阵:\n", confusion_matrix(y_test, y_pred))

# 特征重要性排序
importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(x='importance', y='feature', data=importance.head(10))
plt.title('Top 10 特征重要性')
plt.show()

import joblib

# 保存模型
joblib.dump(model, 'churn_model.pkl')

# 保存 LabelEncoder 字典
joblib.dump(label_encoders, 'label_encoders.pkl')

# 保存 StandardScaler
joblib.dump(scaler, 'scaler.pkl')

print("模型和预处理工具已保存")