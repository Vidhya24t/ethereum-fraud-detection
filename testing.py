import os
import io
import joblib
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.metrics import accuracy_score

# -------------------------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------------------------
st.set_page_config(page_title="Ethereum Fraud Detection Portal", layout="wide")
st.title("🛡️ Ethereum Transaction Fraud Classification")

st.write("Upload an `.xlsx` dataset to run fraud inference against trained machine learning models.")

# -------------------------------------------------------------------
# 1. DYNAMIC MODEL SELECTION
# -------------------------------------------------------------------
MODELS_DIR = "./models"

# Automatically scan for subfolders inside ./models
available_models = []
if os.path.exists(MODELS_DIR):
    available_models = [
        d for d in os.listdir(MODELS_DIR) 
        if os.path.isdir(os.path.join(MODELS_DIR, d))
    ]

if not available_models:
    available_models = ['svm', 'knn', 'xgboost', 'random_forest']

selected_model_folder = st.sidebar.selectbox(
    "Select Model Directory",
    options=available_models,
    index=0
)

def find_model_file(folder_path):
    """Find the trained model .pkl file while ignoring utility artifacts."""
    if not os.path.exists(folder_path):
        return None
    for file in os.listdir(folder_path):
        if file.endswith('.pkl') and file not in ['label_encoders.pkl', 'scaler.pkl', 'isolation_forest.pkl']:
            return file
    return None

@st.cache_resource
def load_artifacts(model_folder):
    """Load label encoders, scaler, isolation forest, and model model safely."""
    folder_path = os.path.join(MODELS_DIR, model_folder)
    
    label_encoders_path = os.path.join(folder_path, 'label_encoders.pkl')
    scaler_path = os.path.join(folder_path, 'scaler.pkl')
    iso_path = os.path.join(folder_path, 'isolation_forest.pkl')
    
    model_filename = find_model_file(folder_path)
    if not model_filename:
        return None, None, None, None, f"No model file found in directory `{folder_path}`."
        
    model_path = os.path.join(folder_path, model_filename)
    print(model_path)
    try:
        label_encoders = joblib.load(label_encoders_path)
        scaler = joblib.load(scaler_path)
        iso = joblib.load(iso_path)
        model = joblib.load(model_path)
        return label_encoders, scaler, iso, model, None
    except Exception as e:
        return None, None, None, None, str(e)

# Load pipeline artifacts
label_encoders, scaler, iso, model, error = load_artifacts(selected_model_folder)

if error:
    st.sidebar.error(f"Error loading artifacts: {error}")
    st.info(f"Ensure `./models/{selected_model_folder}/` contains `label_encoders.pkl`, `scaler.pkl`, `isolation_forest.pkl`, and a model file.")
else:
    st.sidebar.success(f"Pipeline '{selected_model_folder}' loaded successfully!")

# -------------------------------------------------------------------
# 2. UPLOAD DATASET & PREPROCESS
# -------------------------------------------------------------------
uploaded_file = st.file_uploader("Upload Excel Dataset (.xlsx)", type=["xlsx"])

if uploaded_file is not None and not error:
    try:
        df_raw = pd.read_excel(uploaded_file)
        df_raw.columns = df_raw.columns.str.strip()
        st.subheader("Uploaded Dataset Preview")
        st.dataframe(df_raw)

        if st.button("Run Fraud Detection Pipeline"):
            df = df_raw.copy()
            df.columns = df.columns.str.strip()
            # Preserve target column if present in evaluation set
            ground_truth = df['FLAG'] if 'FLAG' in df.columns else None

            # 1. Drop non-feature columns
            cols_to_drop = ['Index', 'Address', 'FLAG']
            df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

            # 2. Categorical Encoding (Dual dictionary & single encoder handling)
            cat_cols = ['ERC20_most_sent_token_type', 'ERC20_most_rec_token_type']
            for col in cat_cols:
                if col in df.columns:
                    df[col] = df[col].astype(str)
                    
                    if isinstance(label_encoders, dict):
                        le = label_encoders.get(col)
                    else:
                        le = label_encoders
                        
                    if le is not None and hasattr(le, 'classes_'):
                        df[col] = df[col].map(lambda s: le.transform([s])[0] if s in le.classes_ else -1)
                    else:
                        df[col] = pd.factorize(df[col])[0]

            # 3. Feature Engineering
            if 'min_value_received' in df.columns and 'min_val_sent' in df.columns:
                df['Ratio_min_rec_sent'] = (df['min_value_received'] / df['min_val_sent']).replace([np.inf, -np.inf], np.nan).fillna(0)
            
            if 'Avg_min_between_received_tnx' in df.columns and 'Avg_min_between_sent_tnx' in df.columns:
                df['Ratio_time_min_rec_sent'] = (df['Avg_min_between_received_tnx'] / df['Avg_min_between_sent_tnx']).replace([np.inf, -np.inf], np.nan).fillna(0)

            # Impute missing values with column medians
            df = df.fillna(df.median(numeric_only=True))

            # 4. Outlier Detection & Scaling
            outliers = iso.predict(df)
            df_scaled = scaler.transform(df)

            # 5. Model Predictions & Probability Computation
            preds = model.predict(df_scaled)
            
            if hasattr(model, "predict_proba"):
                probas = model.predict_proba(df_scaled)
                normal_prob = (probas[:, 0] * 100).round(2)
                fraud_prob = (probas[:, 1] * 100).round(2)
                confidence = (probas.max(axis=1) * 100).round(2)
            else:
                normal_prob = np.where(preds == 0, 100.0, 0.0)
                fraud_prob = np.where(preds == 1, 100.0, 0.0)
                confidence = np.full(len(preds), 100.0)

            # Build export dataframe
            df_results = df_raw.copy()
            df_results['Is_Outlier_Anomaly'] = np.where(outliers == -1, 'Yes', 'No')
            df_results['Predicted_FLAG'] = preds
            df_results['Prediction_Label'] = np.where(preds == 1, 'Fraud', 'Normal')
            df_results['Normal_Probability (%)'] = normal_prob
            df_results['Fraud_Probability (%)'] = fraud_prob
            df_results['Prediction_Confidence (%)'] = confidence

            # -------------------------------------------------------
            # 3. DISPLAY RESULTS & METRICS
            # -------------------------------------------------------
            st.markdown("---")
            st.subheader(f"Inference Summary ({selected_model_folder.upper()} Model)")
            
            if ground_truth is not None:
                acc_score = accuracy_score(ground_truth, preds) * 100
                st.metric(label="Model Accuracy on Dataset", value=f"{acc_score:.2f}%")

            col1, col2 = st.columns(2)
            col1.metric("Predicted Fraudulent Accounts Ratio", f"{(preds == 1).mean() * 100:.2f}%")
            col2.metric("Mean Prediction Confidence", f"{confidence.mean():.2f}%")

            st.write("### Prediction Results Preview")
            display_cols = ['Prediction_Label', 'Fraud_Probability (%)', 'Normal_Probability (%)', 'Prediction_Confidence (%)', 'Is_Outlier_Anomaly']
            st.dataframe(df_results[display_cols].head(10))

            # -------------------------------------------------------
            # 4. EXPORT TO EXCEL
            # -------------------------------------------------------
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                df_results.to_excel(writer, index=False, sheet_name='Fraud_Predictions')
            processed_data = output.getvalue()

            st.download_button(
                label="📥 Download Detailed Excel Results (.xlsx)",
                data=processed_data,
                file_name=f"Predicted_Transactions_{selected_model_folder}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

    except Exception as ex:
        st.error(f"Processing error: {str(ex)}")

# streamlit run testing.py