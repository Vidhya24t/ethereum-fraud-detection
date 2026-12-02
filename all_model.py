import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, 
    recall_score, f1_score, confusion_matrix
)

# -------------------------------------------------------------------
# 1. LOAD DATASET & PREPROCESSING
# -------------------------------------------------------------------
df = pd.read_excel('Complete.xlsx')

X = df.drop(columns=['Index', 'Address', 'FLAG'])
y = df['FLAG']

# Fit and store LabelEncoders for categorical columns
cat_cols = ['ERC20_most_sent_token_type', 'ERC20_most_rec_token_type']
label_encoders = {}
for col in cat_cols:
    X[col] = X[col].astype(str)
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

# Feature Engineering & Null Handling
X['Ratio_min_rec_sent'] = (X['min_value_received'] / X['min_val_sent']).replace([np.inf, -np.inf], np.nan).fillna(0)
X['Ratio_time_min_rec_sent'] = (X['Avg_min_between_received_tnx'] / X['Avg_min_between_sent_tnx']).replace([np.inf, -np.inf], np.nan).fillna(0)
X = X.fillna(X.median())

# -------------------------------------------------------------------
# 2. ANOMALY DETECTION (ISOLATION FOREST)
# -------------------------------------------------------------------
iso = IsolationForest(contamination=0.0414, random_state=42)
outliers = iso.fit_predict(X)

X_clean = X[outliers == 1]
y_clean = y[outliers == 1]

# -------------------------------------------------------------------
# 3. TRAIN-TEST SPLIT & FEATURE SCALING
# -------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_clean, y_clean, test_size=0.50, random_state=42, stratify=y_clean
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------------------------------------------
# 4. INITIALIZE ALL 7 MODELS
# -------------------------------------------------------------------
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'K-Nearest Neighbors': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42),
    'XGBoost': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
}

# -------------------------------------------------------------------
# 5. TRAIN & EVALUATE ALL MODELS
# -------------------------------------------------------------------
results = []
trained_models = {}

print("Training models...\n")
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    auc_val = roc_auc_score(y_test, y_proba)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    results.append({
        'Model': name,
        'Accuracy': f"{acc * 100:.2f}%",
        'ROC-AUC': f"{auc_val:.4f}",
        'Precision': f"{prec:.4f}",
        'Recall': f"{rec:.4f}",
        'F1-Score': f"{f1:.4f}"
    })
    
    trained_models[name] = model

# Display Comparison Table
results_df = pd.DataFrame(results)
print("=================== MODEL PERFORMANCE COMPARISON ===================")
print(results_df.to_string(index=False))

# -------------------------------------------------------------------
# 6. SAVE ALL PREPROCESSING OBJECTS & MODELS FOR UI INTEGRATION
# -------------------------------------------------------------------
joblib.dump(label_encoders, 'label_encoders.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(iso, 'isolation_forest.pkl')
joblib.dump(trained_models, 'all_models.pkl')
print("\n[SUCCESS] LabelEncoders, StandardScaler, IsolationForest, and all 7 Models saved successfully!")

