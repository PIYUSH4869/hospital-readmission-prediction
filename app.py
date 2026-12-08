import os
import re
import joblib
import pandas as pd
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Hospital Readmission Prediction",
    page_icon="🏥",
    layout="centered",
)

# Constants
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "readmission_model.pkl")
THRESHOLD = 0.3


@st.cache_resource
def load_model(path: str):
    """Load the saved Logistic Regression pipeline from disk."""
    return joblib.load(path)


def validate_blood_pressure(bp_text: str):
    """Validate blood pressure string in 'systolic/diastolic' format (e.g., '140/90')."""
    cleaned = bp_text.strip()
    match = re.fullmatch(r"(\d{2,3})\s*/\s*(\d{2,3})", cleaned)
    if not match:
        return False, "Please enter Blood Pressure in 'systolic/diastolic' format (for example, 140/90).", cleaned

    systolic = int(match.group(1))
    diastolic = int(match.group(2))

    if not (50 <= systolic <= 300) or not (30 <= diastolic <= 200):
        return False, "Blood pressure values look out of range. Expected systolic 50-300 and diastolic 30-200.", cleaned

    if systolic <= diastolic:
        return False, "Systolic pressure (first number) must be greater than diastolic pressure (second number).", cleaned

    normalized_bp = f"{systolic}/{diastolic}"
    return True, "", normalized_bp


# Header
st.title("🏥 Hospital Readmission Prediction")
st.markdown(
    "Enter patient details below to estimate the 30-day hospital readmission risk "
    "using the trained **Logistic Regression** model."
)

# Load model safely
if not os.path.exists(MODEL_PATH):
    st.error(
        f"Model file not found at `{MODEL_PATH}`. "
        "Please make sure `readmission_model.pkl` is in the same folder as `app.py`."
    )
    st.stop()

try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()

# Sidebar summary
with st.sidebar:
    st.header("Model Details")
    st.write("**Algorithm:** Logistic Regression")
    st.write(f"**Decision Threshold:** {THRESHOLD:.1f} ({THRESHOLD * 100:.0f}%)")
    st.write("**Why Logistic Regression?** Selected for higher readmission recall and fewer false negatives.")
    st.divider()
    st.caption(
        "Note: This is a student ML demonstration trained on a synthetic 30,000-record "
        "dataset and is not intended for real clinical decision-making."
    )

# Patient input form
with st.form("patient_form"):
    st.subheader("Patient Information")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=54, step=1)
        gender = st.selectbox("Gender", options=["Female", "Male", "Other"])
        blood_pressure = st.text_input(
            "Blood Pressure (systolic/diastolic)",
            value="130/80",
            placeholder="e.g., 140/90",
            help="Enter as a string like 140/90.",
        )
        cholesterol = st.number_input("Cholesterol (mg/dL)", min_value=50, max_value=600, value=220, step=1)
        bmi = st.number_input("BMI", min_value=10.0, max_value=80.0, value=28.5, step=0.1, format="%.1f")

    with col2:
        diabetes = st.selectbox("Diabetes", options=["No", "Yes"])
        hypertension = st.selectbox("Hypertension", options=["No", "Yes"])
        medication_count = st.number_input("Medication Count", min_value=0, max_value=50, value=4, step=1)
        length_of_stay = st.number_input("Length of Stay (days)", min_value=1, max_value=365, value=5, step=1)
        discharge_destination = st.selectbox(
            "Discharge Destination",
            options=["Home", "Rehab", "Nursing_Facility"],
        )

    submitted = st.form_submit_button("Predict Readmission", type="primary", width="stretch")

# Prediction logic
if submitted:
    is_valid_bp, bp_error, normalized_bp = validate_blood_pressure(blood_pressure)

    if not is_valid_bp:
        st.error(bp_error)
    else:
        input_data = pd.DataFrame(
            [
                {
                    "age": int(age),
                    "gender": gender,
                    "blood_pressure": normalized_bp,
                    "cholesterol": int(cholesterol),
                    "bmi": float(bmi),
                    "diabetes": diabetes,
                    "hypertension": hypertension,
                    "medication_count": int(medication_count),
                    "length_of_stay": int(length_of_stay),
                    "discharge_destination": discharge_destination,
                }
            ]
        )

        try:
            # Find probability for class 'Yes'
            classes = list(model.classes_)
            yes_index = classes.index("Yes") if "Yes" in classes else 1
            readmission_prob = float(model.predict_proba(input_data)[0][yes_index])
            prediction = "Yes" if readmission_prob >= THRESHOLD else "No"

            st.subheader("Prediction Result")
            res_col1, res_col2 = st.columns(2)
            res_col1.metric("Readmission Prediction", prediction)
            res_col2.metric("Readmission Probability", f"{readmission_prob * 100:.2f}%")

            if prediction == "Yes":
                st.warning(
                    f"High Readmission Risk (**Yes**) — Probability is **{readmission_prob * 100:.2f}%**, "
                    f"which is at or above the **{THRESHOLD * 100:.0f}%** threshold."
                )
            else:
                st.success(
                    f"Low Readmission Risk (**No**) — Probability is **{readmission_prob * 100:.2f}%**, "
                    f"which is below the **{THRESHOLD * 100:.0f}%** threshold."
                )

            with st.expander("View Submitted Patient Data"):
                st.dataframe(input_data, width="stretch", hide_index=True)

        except Exception as exc:
            st.error(f"An error occurred while making the prediction: {exc}")
