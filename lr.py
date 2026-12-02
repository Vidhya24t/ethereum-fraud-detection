import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, accuracy_score, roc_auc_score, 
    confusion_matrix, roc_curve, auc
)
import os
import joblib

# -------------------------------------------------------------------
# 1. LOAD DATASET & DROP IDENTIFIERS
# -------------------------------------------------------------------
file_path = "Complete.xlsx"
df = pd.read_excel(file_path)

X = df.drop(columns=['Index', 'Address', 'FLAG'])
y = df['FLAG']

# -------------------------------------------------------------------
# 2. ENCODE CATEGORICAL FEATURES
# -------------------------------------------------------------------
label_encoders = {} 
cat_cols = ['ERC20_most_sent_token_type', 'ERC20_most_rec_token_type']
for col in cat_cols:
    X[col] = X[col].astype(str)
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])

# -------------------------------------------------------------------
# 3. FEATURE ENGINEERING & MISSING VALUES (Section IV-A of Paper)
# -------------------------------------------------------------------
X['Ratio_min_rec_sent'] = (X['min_value_received'] / X['min_val_sent']).replace([np.inf, -np.inf], np.nan).fillna(0)
X['Ratio_time_min_rec_sent'] = (X['Avg_min_between_received_tnx'] / X['Avg_min_between_sent_tnx']).replace([np.inf, -np.inf], np.nan).fillna(0)
X = X.fillna(X.median())

# -------------------------------------------------------------------
# 4. OUTLIER REMOVAL USING ISOLATION FOREST
# -------------------------------------------------------------------
iso = IsolationForest(contamination=0.0414, random_state=42)
outliers = iso.fit_predict(X)

X_clean = X[outliers == 1]
y_clean = y[outliers == 1]

print(f"Original Dataset Shape: {X.shape}")
print(f"Cleaned Dataset Shape:  {X_clean.shape} (Removed {sum(outliers == -1)} anomalies)")

# -------------------------------------------------------------------
# 5. TRAIN-TEST SPLIT & STANDARDIZATION (50-50 Split)
# -------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_clean, y_clean, test_size=0.50, random_state=42, stratify=y_clean
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------------------------------------------
# 6. MODEL TRAINING (LOGISTIC REGRESSION)
# -------------------------------------------------------------------
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_scaled, y_train)

# -------------------------------------------------------------------
# 7. EVALUATION & RESULTS
# -------------------------------------------------------------------
y_pred = lr_model.predict(X_test_scaled)
y_proba = lr_model.predict_proba(X_test_scaled)[:, 1]

print("\n=================== LOGISTIC REGRESSION RESULTS ===================")
print(f"Accuracy Score:   {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(f"ROC-AUC Score:    {roc_auc_score(y_test, y_proba):.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=4))

# -------------------------------------------------------------------
# 8. GENERATE EVALUATION GRAPHS
# -------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(14, 11))

# Plot 1: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', ax=axes[0, 0], cbar=False,
            xticklabels=['Normal (0)', 'Fraud (1)'], yticklabels=['Normal (0)', 'Fraud (1)'])
axes[0, 0].set_title('Logistic Regression Confusion Matrix', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Predicted Class')
axes[0, 0].set_ylabel('True Class')

# Plot 2: ROC-AUC Curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_score = auc(fpr, tpr)
axes[0, 1].plot(fpr, tpr, color='crimson', lw=2, label=f'LR ROC Curve (AUC = {roc_score:.4f})')
axes[0, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
axes[0, 1].set_xlim([0.0, 1.0])
axes[0, 1].set_ylim([0.0, 1.05])
axes[0, 1].set_xlabel('False Positive Rate (FPR)')
axes[0, 1].set_ylabel('True Positive Rate (TPR)')
axes[0, 1].set_title('ROC-AUC Curve', fontsize=12, fontweight='bold')
axes[0, 1].legend(loc="lower right")
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Top 10 Feature Coefficients
coefs = pd.Series(lr_model.coef_[0], index=X.columns)
top_coefs = coefs.abs().sort_values(ascending=True).tail(10)
top_coefs_signed = coefs[top_coefs.index]
top_coefs_signed.plot(kind='barh', ax=axes[1, 0], 
                      color=np.where(top_coefs_signed > 0, 'firebrick', 'darkcyan'), 
                      edgecolor='black')
axes[1, 0].set_title('Top 10 Feature Coefficients', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('Coefficient Value')

# Plot 4: Per-Class Evaluation Metrics
report_dict = classification_report(y_test, y_pred, output_dict=True)
metrics_df = pd.DataFrame({
    'Precision': [report_dict['0']['precision'], report_dict['1']['precision']],
    'Recall': [report_dict['0']['recall'], report_dict['1']['recall']],
    'F1-Score': [report_dict['0']['f1-score'], report_dict['1']['f1-score']]
}, index=['Normal (0)', 'Fraud (1)'])

metrics_df.plot(kind='bar', ax=axes[1, 1], colormap='autumn', edgecolor='black', rot=0)
axes[1, 1].set_title('Per-Class Performance Metrics', fontsize=12, fontweight='bold')
axes[1, 1].set_ylim([0, 1.1])
axes[1, 1].set_ylabel('Score')
axes[1, 1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('logistic_regression_visualizations.png', dpi=300)
plt.show()
# -------------------------------------------------------------------
# 8. SAVE ALL PREPROCESSING OBJECTS & MODELS FOR UI INTEGRATION
# -------------------------------------------------------------------
os.makedirs('./models/lr', exist_ok=True)

# Save the dictionary of label encoders instead of single 'le' object
joblib.dump(label_encoders, './models/lr/label_encoders.pkl')
joblib.dump(scaler, './models/lr/scaler.pkl')
joblib.dump(iso, './models/lr/isolation_forest.pkl')
joblib.dump(lr_model, './models/lr/model.pkl')