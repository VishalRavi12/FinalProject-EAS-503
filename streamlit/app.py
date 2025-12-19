# streamlit/app.py
import json
import os
from pathlib import Path
from typing import Any, Dict

import requests
import streamlit as st

st.set_page_config(page_title="Churn Prediction", page_icon="📱", layout="centered")

SCHEMA_PATH = Path("/app/data/data_schema.json")
API_BASE_URL = os.getenv("API_URL", "http://localhost:8000")
PREDICT_ENDPOINT = f"{API_BASE_URL}/predict"

@st.cache_resource
def load_schema(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return json.load(f)

schema = load_schema(SCHEMA_PATH)
numerical_features = schema.get("numerical", {})
categorical_features = schema.get("categorical", {})

st.title("📱 Telecom Churn Prediction")
st.markdown(
    """
    Predict whether a customer is likely to **churn** (cancel service).
    Adjust the customer details below and click **Predict**.
    """
)

with st.form("prediction_form"):
    st.header("Customer Profile")
    
    user_input: Dict[str, Any] = {}

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Plan Details")
        for feature_name, info in categorical_features.items():
            unique_values = info.get("unique_values", [])
            label = feature_name.replace("_", " ").title()
            
            default_idx = 0
            if "no" in unique_values: 
                default_idx = unique_values.index("no")
            
            user_input[feature_name] = st.selectbox(
                label, options=unique_values, index=default_idx, key=feature_name
            )

    with col2:
        st.subheader("Account Stats")
        acc_feats = ["account_length", "number_vmail_messages", "customer_service_calls"]
        for f in acc_feats:
            if f in numerical_features:
                stats = numerical_features[f]
                min_v = int(stats.get("min", 0))
                max_v = int(stats.get("max", 100))
                default_v = int(stats.get("median", min_v))
                
                user_input[f] = st.number_input(
                    f.replace("_", " ").title(), 
                    min_value=min_v, max_value=max_v, value=default_v
                )

    st.subheader("Usage Metrics")
    # All other numerical features
    usage_feats = [k for k in numerical_features.keys() if k not in acc_feats]
    
    uc1, uc2, uc3 = st.columns(3)
    cols = [uc1, uc2, uc3]
    
    for i, feature_name in enumerate(usage_feats):
        stats = numerical_features[feature_name]
        min_v = float(stats.get("min", 0.0))
        max_v = float(stats.get("max", 1000.0))
        default_v = float(stats.get("median", (min_v + max_v) / 2))
        
        col = cols[i % 3] 
        with col:
            user_input[feature_name] = st.number_input(
                feature_name.replace("_", " ").title(),
                min_value=min_v,
                max_value=max_v,
                value=default_v,
                step=0.1
            )

    submitted = st.form_submit_button("🔮 Predict Churn Status", type="primary")

if submitted:
    payload = {"instances": [user_input]}

    with st.spinner("Analyzing customer data..."):
        try:
            resp = requests.post(PREDICT_ENDPOINT, json=payload, timeout=5)
            
            if resp.status_code == 200:
                result = resp.json()
                prediction = result["predictions"][0]
                probability = result.get("probabilities")
                
                st.divider()
                
                # Display Results
                if prediction == 1:
                    st.error("🔴 **HIGH CHURN RISK DETECTED**")
                    st.write("This customer is likely to cancel their service.")
                else:
                    st.success("🟢 **LOYAL CUSTOMER**")
                    st.write("This customer is likely to stay.")
                
                # Show probability bar if available
                if probability:
                    churn_prob = probability[0][1] # Probability of class 1
                    st.write(f"**Churn Probability:** {churn_prob:.1%}")
                    st.progress(churn_prob)
                    
            else:
                st.error(f"API Error: {resp.text}")
                
        except Exception as e:
            st.error(f"Connection failed: {e}")