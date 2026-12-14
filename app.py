import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Breast Cancer Prediction", page_icon="🧬", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "breast_cancer_model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

st.title("Breast Cancer Prediction")
st.caption("Educational machine-learning demonstration using the Wisconsin Diagnostic Breast Cancer dataset.")
st.warning(
    "For educational use only. This application is not a medical device and "
    "must not be used to diagnose, screen, or guide treatment."
)

FEATURES = [
    "mean radius", "mean texture", "mean perimeter", "mean area",
    "mean smoothness", "mean compactness", "mean concavity",
    "mean concave points", "mean symmetry", "mean fractal dimension",
    "radius error", "texture error", "perimeter error", "area error",
    "smoothness error", "compactness error", "concavity error",
    "concave points error", "symmetry error", "fractal dimension error",
    "worst radius", "worst texture", "worst perimeter", "worst area",
    "worst smoothness", "worst compactness", "worst concavity",
    "worst concave points", "worst symmetry", "worst fractal dimension"
]

# Typical reference values from the training dataset are used as convenient initial inputs.
DEFAULTS = [
    14.127, 19.289, 91.969, 654.889, 0.096, 0.104, 0.089,
    0.049, 0.181, 0.063, 0.405, 1.217, 2.866, 40.337,
    0.007, 0.025, 0.032, 0.012, 0.020, 0.004, 16.269,
    25.677, 107.261, 880.583, 0.132, 0.254, 0.272,
    0.115, 0.290, 0.084
]

st.markdown(
    "Enter the 30 numerical measurements below. In a real workflow, these values "
    "would come from a validated laboratory/image-analysis system."
)

with st.form("prediction_form"):
    values = {}
    columns = st.columns(3)
    for i, feature in enumerate(FEATURES):
        with columns[i % 3]:
            values[feature] = st.number_input(
                feature,
                min_value=0.0,
                value=float(DEFAULTS[i]),
                step=0.01,
                format="%.5f",
                help="Enter a non-negative numeric feature value."
            )

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    input_df = pd.DataFrame([[values[name] for name in FEATURES]], columns=FEATURES)
    prediction = int(model.predict(input_df)[0])
    probability = float(model.predict_proba(input_df)[0, 1])

    st.subheader("Prediction result")
    if prediction == 1:
        st.error("Model prediction: Malignant")
    else:
        st.success("Model prediction: Benign")

    st.metric("Model-estimated probability of Malignant class", f"{probability:.1%}")
    st.progress(min(max(probability, 0.0), 1.0))
    st.caption(
        "This probability is a model score, not a confirmed clinical probability. "
        "A qualified healthcare professional must interpret all clinical findings."
    )

with st.expander("About this project"):
    st.write(
        "The model is a scikit-learn Pipeline containing StandardScaler and "
        "LogisticRegression. It was trained on the Wisconsin Diagnostic Breast "
        "Cancer dataset with a stratified 80/20 train-test split."
    )
    st.write("Target classes: 0 = Benign, 1 = Malignant.")
