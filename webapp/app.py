from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="wide")

st.title("🚢 Titanic Survival Prediction")
st.caption("A machine-learning web application that estimates survival from passenger details.")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

model = load_model()

if model is None:
    st.warning("The model has not been trained yet. Follow the README instructions, or run `python train_model.py`.")
    st.stop()

left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.subheader("Passenger information")
    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            pclass = st.selectbox("Passenger class", [1, 2, 3], index=2,
                                  help="1 = First class, 2 = Second class, 3 = Third class")
            sex = st.selectbox("Sex", ["female", "male"])
            age = st.number_input("Age", min_value=0.0, max_value=100.0, value=25.0, step=1.0)
            fare = st.number_input("Ticket fare", min_value=0.0, max_value=600.0, value=25.0, step=1.0)
        with c2:
            sibsp = st.number_input("Siblings / spouses aboard", min_value=0, max_value=10, value=0, step=1)
            parch = st.number_input("Parents / children aboard", min_value=0, max_value=10, value=0, step=1)
            embarked = st.selectbox("Port of embarkation", ["S", "C", "Q"],
                                    format_func=lambda x: {"S": "Southampton (S)", "C": "Cherbourg (C)", "Q": "Queenstown (Q)"}[x])
        submitted = st.form_submit_button("Predict survival", type="primary", use_container_width=True)

    if submitted:
        passenger = pd.DataFrame([{
            "Pclass": pclass, "Sex": sex, "Age": age, "SibSp": sibsp,
            "Parch": parch, "Fare": fare, "Embarked": embarked
        }])
        prediction = int(model.predict(passenger)[0])
        probability = float(model.predict_proba(passenger)[0][1])
        st.session_state["prediction"] = prediction
        st.session_state["probability"] = probability

with right:
    st.subheader("Prediction result")
    if "prediction" in st.session_state:
        prediction = st.session_state["prediction"]
        probability = st.session_state["probability"]
        if prediction == 1:
            st.success("Prediction: Likely to survive")
        else:
            st.error("Prediction: Unlikely to survive")
        st.metric("Estimated survival probability", f"{probability:.1%}")
        st.progress(probability)
        st.caption("This is a model estimate, not a certainty or a historical passenger record.")
    else:
        st.info("Complete the passenger details and click **Predict survival**.")

st.divider()
st.subheader("About this project")
st.write(
    "The model is trained on the Titanic training dataset. It uses passenger class, sex, "
    "age, family counts, fare and port of embarkation. Missing values and categorical "
    "features are handled inside a scikit-learn preprocessing pipeline."
)

if METRICS_PATH.exists():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    st.subheader("Model evaluation")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Selected model", metrics["best_model"])
    m2.metric("Accuracy", f'{metrics["accuracy"]:.1%}')
    m3.metric("Precision", f'{metrics["precision"]:.1%}')
    m4.metric("Recall", f'{metrics["recall"]:.1%}')
    st.caption("Metrics are from a held-out test split of the supplied training dataset.")
