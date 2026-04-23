import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import TransformedTargetRegressor

st.set_page_config(page_title="House Price Prediction", layout="centered")

MODEL_PATH = Path("outputs/models/best_model_pipeline.joblib")
LEGACY_MODEL_PATH = Path("outputs/models/best_random_forest_pipeline.joblib")
METADATA_PATH = Path("outputs/models/model_metadata.json")


def load_model_and_metadata():
    """Load saved model and metadata files."""
    if not METADATA_PATH.exists():
        st.error("Metadata file not found. Run house_price_ml_project.py first.")
        st.stop()

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
    elif LEGACY_MODEL_PATH.exists():
        model = joblib.load(LEGACY_MODEL_PATH)
    else:
        st.error("No trained model file found. Run house_price_ml_project.py first.")
        st.stop()

    return model, metadata


def build_input_dataframe(metadata: dict, user_inputs: dict) -> pd.DataFrame:
    """Create one-row DataFrame aligned with training schema."""
    expected_columns = metadata.get("feature_columns_after_engineering", list(user_inputs.keys()))

    # Start with all expected columns as missing values.
    row_data = {col: np.nan for col in expected_columns}

    # Fill user-provided important features.
    row_data.update(user_inputs)

    # Add engineered features if those columns exist in trained schema.
    if "TotalSF" in row_data:
        row_data["TotalSF"] = user_inputs["GrLivArea"] + user_inputs["TotalBsmtSF"]

    if "YrSold" in expected_columns and pd.isna(row_data.get("YrSold", np.nan)):
        row_data["YrSold"] = 2010

    if "HouseAge" in row_data and not pd.isna(row_data.get("YrSold", np.nan)):
        row_data["HouseAge"] = row_data["YrSold"] - user_inputs["YearBuilt"]

    if "YearRemodAdd" in expected_columns and pd.isna(row_data.get("YearRemodAdd", np.nan)):
        row_data["YearRemodAdd"] = user_inputs["YearBuilt"]

    if "RemodAge" in row_data and not pd.isna(row_data.get("YrSold", np.nan)):
        row_data["RemodAge"] = row_data["YrSold"] - row_data["YearRemodAdd"]

    return pd.DataFrame([row_data])


def predict_price(model, metadata: dict, input_df: pd.DataFrame) -> float:
    """Predict house price and safely handle log-transformed targets."""
    prediction = float(model.predict(input_df)[0])

    # If training used log transform but model is not wrapped with inverse transform,
    # convert prediction back to price scale.
    if metadata.get("target_transformation") == "log1p" and not isinstance(
        model, TransformedTargetRegressor
    ):
        prediction = float(np.expm1(prediction))

    return prediction


st.title("House Price Prediction App")
st.write(
    "Enter key house details below and click Predict to estimate the selling price."
)

with st.expander("How to run this app"):
    st.code("streamlit run app.py", language="bash")

model, metadata = load_model_and_metadata()

st.subheader("Enter Property Features")

col1, col2 = st.columns(2)

with col1:
    overall_qual = st.slider("OverallQual (1-10)", min_value=1, max_value=10, value=6)
    gr_liv_area = st.number_input("GrLivArea (sq ft)", min_value=300, max_value=6000, value=1500)
    garage_cars = st.number_input("GarageCars", min_value=0, max_value=6, value=2)

with col2:
    total_bsmt_sf = st.number_input("TotalBsmtSF (sq ft)", min_value=0, max_value=7000, value=1000)
    year_built = st.number_input("YearBuilt", min_value=1870, max_value=2026, value=2000)

if st.button("Predict", type="primary"):
    user_inputs = {
        "OverallQual": overall_qual,
        "GrLivArea": gr_liv_area,
        "GarageCars": garage_cars,
        "TotalBsmtSF": total_bsmt_sf,
        "YearBuilt": year_built,
    }

    input_df = build_input_dataframe(metadata, user_inputs)
    predicted_price = predict_price(model, metadata, input_df)

    st.success("Prediction completed successfully.")
    st.markdown(f"### Predicted House Price: **${predicted_price:,.2f}**")
