
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

# Page configuration
st.set_page_config(
    page_title="Student Placement Prediction",
    page_icon="🎓",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #EEF6FF;
    color: #102A43;
}
.main-title {
    font-size: 35px;
    font-weight: bold;
    color: #123B66;
}
.subtitle {
    color: #334E68;
    font-size: 17px;
}
div.stButton > button {
    background-color: #0B63CE;
    color: #FFFFFF;
    border-radius: 10px;
    height: 48px;
    width: 100%;
    font-size: 18px;
    font-weight: bold;
    border: 2px solid #084A9E;
}
div.stButton > button:hover {
    background-color: #084A9E;
    color: #FFFFFF;
    border: 2px solid #063B7A;
}
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #B8D4F0;
    border-radius: 12px;
    padding: 16px;
}
[data-testid="stMetricLabel"] {
    color: #334E68;
}
[data-testid="stMetricValue"] {
    color: #123B66;
}
.stAlert {
    color: #102A43;
}
[data-testid="stForm"] {
    background-color: #FFFFFF;
    border: 2px solid #A9C7E8;
    border-radius: 14px;
    padding: 22px;
}
[data-testid="stForm"] label,
[data-testid="stForm"] [data-testid="stWidgetLabel"],
[data-testid="stForm"] p {
    color: #102A43 !important;
    font-weight: 600;
}
[data-testid="stForm"] input,
[data-testid="stForm"] [role="combobox"] {
    background-color: #FFFFFF !important;
    color: #102A43 !important;
    border: 1.5px solid #668DAA !important;
    border-radius: 8px;
}
[data-testid="stForm"] [data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #102A43 !important;
    border: 1.5px solid #668DAA !important;
    border-radius: 8px;
}
[data-testid="stForm"] [data-testid="stSlider"] label,
[data-testid="stForm"] [data-testid="stSlider"] span {
    color: #102A43 !important;
}
[data-testid="stForm"] [data-baseweb="slider"] > div > div > div {
    background-color: #0B63CE;
}
</style>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_DIR / "placement_model.pkl")

model = load_model()
accuracy = joblib.load(MODEL_DIR / "accuracy.pkl")

# Header
st.markdown(
    '<p class="main-title">🎓 College Student Placement Prediction</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Machine Learning Based Student Placement Analysis</p>',
    unsafe_allow_html=True
)

st.divider()

# Dashboard metrics
col1, col2, col3 = st.columns(3)

col1.metric("Dataset Records", "10,000")
col2.metric("ML Algorithm", "Random Forest")
col3.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

st.divider()

# Sidebar
st.sidebar.title("🎓 Navigation")
st.sidebar.info("Student Placement Prediction System")
st.sidebar.write("Enter student academic details to predict placement.")

# Main form
st.subheader("📝 Enter Student Details")

with st.form("placement_form"):

    col1, col2 = st.columns(2)

    with col1:
        iq = st.number_input(
            "Student IQ",
            min_value=0,
            max_value=200,
            value=100
        )

        previous_result = st.number_input(
            "Previous Semester Result",
            min_value=0.0,
            max_value=10.0,
            value=7.0
        )

        cgpa = st.number_input(
            "CGPA",
            min_value=0.0,
            max_value=10.0,
            value=7.0
        )

        academic = st.slider(
            "Academic Performance",
            0, 10, 7
        )

    with col2:
        internship = st.selectbox(
            "Internship Experience",
            ["Yes", "No"]
        )

        extra = st.slider(
            "Extra Curricular Score",
            0, 10, 5
        )

        communication = st.slider(
            "Communication Skills",
            0, 10, 7
        )

        projects = st.number_input(
            "Projects Completed",
            min_value=0,
            max_value=50,
            value=2
        )

    submit = st.form_submit_button(
        "🚀 Predict Placement"
    )

# Prediction
if submit:

    student_data = pd.DataFrame([{
        "IQ": iq,
        "Prev_Sem_Result": previous_result,
        "CGPA": cgpa,
        "Academic_Performance": academic,
        "Internship_Experience": internship,
        "Extra_Curricular_Score": extra,
        "Communication_Skills": communication,
        "Projects_Completed": projects
    }])

    prediction = model.predict(student_data)[0]

    probabilities = model.predict_proba(student_data)[0]

    yes_index = list(model.classes_).index("Yes")
    no_index = list(model.classes_).index("No")
    probability = probabilities[yes_index] * 100
    prediction_confidence = probabilities[
        list(model.classes_).index(prediction)
    ] * 100
    no_probability = probabilities[no_index] * 100

    st.divider()
    st.subheader("📊 Placement Prediction Result")

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        if prediction == "Yes":
            st.success("🎉 Student is predicted to be PLACED")
        else:
            st.warning("Student is predicted to be NOT PLACED")

        st.metric(
            "Probability of Placement (Yes)",
            f"{probability:.2f}%"
        )

        st.metric(
            "Confidence in Prediction",
            f"{prediction_confidence:.2f}%"
        )

        st.progress(int(round(probability)))

    with result_col2:

        st.write("Student Details")
        st.write("IQ:", iq)
        st.write("CGPA:", cgpa)
        st.write("Internship:", internship)
        st.write("Projects:", projects)

    # Probability graph
    st.subheader("📈 Prediction Probability")

    chart_data = pd.DataFrame({
        "Result": ["Placed", "Not Placed"],
        "Probability": [
            probability,
            no_probability
        ]
    })

    st.bar_chart(
        chart_data.set_index("Result")
    )

    st.caption(
        "This prediction is an estimate based on the trained "
        "dataset model, not a guarantee of employment."
    )

st.divider()

st.subheader("ℹ️ About Project")

st.write("""
This project uses a Random Forest Machine Learning algorithm
to predict college student placement based on academic
performance, CGPA, internship experience, communication
skills and project experience.
""")

st.caption("College Student Placement Prediction | Python | Machine Learning")
