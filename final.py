import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Vehicle Insurance Claim Prediction",
    layout="wide"
)

st.title("🚗 Vehicle Insurance Claim Prediction")
st.markdown("### Decision Tree Model")

# ---------------- LOAD & TRAIN MODEL ----------------
@st.cache_resource
def load_model():
    df = pd.read_csv("train.csv")

    if "Unnamed: 0" in df.columns:
        df.drop(columns=["Unnamed: 0"], inplace=True)

    X = df.drop("is_claim", axis=1)
    y = df["is_claim"]

    model = DecisionTreeClassifier(
        max_depth=8,
        min_samples_split=10,
        random_state=42
    )
    model.fit(X, y)

    return model, X

model, X = load_model()
st.success("✅ Decision Tree model trained successfully")
st.divider()

# ---------------- USER INPUT ----------------
st.subheader("📋 Enter Key Vehicle & Policy Details")

col1, col2 = st.columns(2)

# ----------- Column 1: Numeric Inputs -----------
with col1:
    policy_tenure = st.number_input(
        "Policy Tenure (years)",
        value=float(X["policy_tenure"].mean()),
        step=0.01
    )

    age_of_car = st.number_input(
        "Age of Car (years)",
        value=float(X["age_of_car"].mean()),
        step=0.01
    )

    population_density = st.number_input(
        "Population Density (persons / km²)",
        value=float(X["population_density"].mean()),
        step=1.0
    )

    airbags = st.selectbox(
        "Number of Airbags",
        options=[2.0, 4.0, 6.0]
    )

# ----------- Column 2: Categorical / Binary Inputs -----------
with col2:
    age_of_policyholder = st.number_input(
        "Age of Policyholder (years)",
        value=float(X["age_of_policyholder"].mean()),
        step=0.01
    )

    esc_option = st.selectbox(
        "Electronic Stability Control (ESC)",
        options=["No", "Yes"]
    )
    is_esc = 1.0 if esc_option == "Yes" else 0.0

    engine_option = st.selectbox(
        "Engine Type",
        options=["Other", "1.2L K Series Engine"]
    )
    engine_type = 1.0 if engine_option == "1.2L K Series Engine" else 0.0

    transmission_option = st.selectbox(
        "Transmission Type",
        options=["Automatic", "Manual"]
    )
    transmission_manual = 1.0 if transmission_option == "Manual" else 0.0

# ---------------- BUILD INPUT DATAFRAME ----------------
input_df = pd.DataFrame([X.mean()])  # auto-fill remaining features

# Overwrite with user-provided values
input_df.loc[0, "policy_tenure"] = policy_tenure
input_df.loc[0, "age_of_car"] = age_of_car
input_df.loc[0, "age_of_policyholder"] = age_of_policyholder
input_df.loc[0, "population_density"] = population_density
input_df.loc[0, "airbags"] = airbags
input_df.loc[0, "is_esc"] = is_esc
input_df.loc[0, "engine_type_1.2 L K Series Engine"] = engine_type
input_df.loc[0, "transmission_type_Manual"] = transmission_manual

# ---------------- PREDICTION ----------------
if st.button("🔍 Predict Claim", use_container_width=True):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.divider()

    if prediction == 1:
        st.error(f"🚨 CLAIM LIKELY\n\nProbability: {probability:.2f}")
    else:
        st.success(f"✅ NO CLAIM\n\nProbability: {probability:.2f}")
