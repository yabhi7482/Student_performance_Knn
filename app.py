import joblib
import pandas as pd
import streamlit as st

# ---------- Page config (laptop ke liye wide layout) ----------
st.set_page_config(
    page_title="Student GPA Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------- Custom CSS ----------
st.markdown(
    """
    <style>
        .block-container {padding-top: 2rem; padding-bottom: 2rem; max-width: 1200px;}
        .hero {
            background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
            padding: 1.6rem 2rem; border-radius: 16px; color: white; margin-bottom: 1.5rem;
        }
        .hero h1 {margin: 0; font-size: 2rem; color: white;}
        .hero p {margin: .3rem 0 0 0; opacity: .9;}
        .result-card {
            background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 16px;
            padding: 1.5rem; text-align: center;
        }
        .result-card .label {color: #64748b; font-size: .95rem; margin-bottom: .2rem;}
        .result-card .gpa {font-size: 3.6rem; font-weight: 800; color: #4f46e5; line-height: 1.1;}
        .result-card .outof {color: #94a3b8; font-size: 1.1rem;}
        .badge {
            display: inline-block; margin-top: .8rem; padding: .35rem 1rem;
            border-radius: 999px; font-weight: 600; font-size: .95rem; color: white;
        }
        div[data-testid="stForm"] {border-radius: 16px; padding: 1.5rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Load model & scaler ----------
@st.cache_resource
def load_artifacts():
    model = joblib.load("Student.pkl")
    scaler = joblib.load("scaler.joblib")
    return model, scaler


try:
    model, scaler = load_artifacts()
except FileNotFoundError:
    st.error("Student.pkl ya scaler.joblib nahi mili. Dono files app.py ke same folder mein rakho.")
    st.stop()

# ---------- Mappings ----------
GRADE_MAP = {"A (0)": 0, "B (1)": 1, "C (2)": 2, "D (3)": 3, "F (4)": 4}
SUPPORT_MAP = {"None (0)": 0, "Low (1)": 1, "Moderate (2)": 2, "High (3)": 3, "Very High (4)": 4}
YES_NO = {"No": 0, "Yes": 1}


def gpa_status(gpa: float):
    if gpa >= 3.5:
        return "Excellent", "#16a34a"
    if gpa >= 3.0:
        return "Very Good", "#22c55e"
    if gpa >= 2.0:
        return "Average", "#f59e0b"
    if gpa >= 1.0:
        return "Below Average", "#f97316"
    return "At Risk", "#dc2626"


# ---------- Header ----------
st.markdown(
    """
    <div class="hero">
        <h1>🎓 Student GPA Predictor</h1>
        <p>KNN Regressor model se student ka GPA predict karo</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([3, 2], gap="large")

# ---------- Input form ----------
with left:
    with st.form("input_form"):
        st.subheader("Student ki details")

        c1, c2 = st.columns(2)
        with c1:
            age = st.slider("Age", 15, 18, 16)
            study_time = st.slider("Study Time Weekly (hours)", 0.0, 20.0, 10.0, step=0.5)
            absences = st.slider("Absences", 0, 30, 5)
        with c2:
            parental_support = st.selectbox("Parental Support", list(SUPPORT_MAP.keys()), index=2)
            grade_class = st.selectbox("Grade Class", list(GRADE_MAP.keys()), index=2)

        st.markdown("**Activities**")
        a1, a2, a3, a4 = st.columns(4)
        with a1:
            tutoring = st.radio("Tutoring", list(YES_NO.keys()), horizontal=True)
        with a2:
            extracurricular = st.radio("Extracurricular", list(YES_NO.keys()), horizontal=True)
        with a3:
            sports = st.radio("Sports", list(YES_NO.keys()), horizontal=True)
        with a4:
            music = st.radio("Music", list(YES_NO.keys()), horizontal=True)

        submitted = st.form_submit_button("🔮 Predict GPA", use_container_width=True, type="primary")

# ---------- Result ----------
with right:
    st.subheader("Prediction")

    if submitted:
        # Column order training jaisa hi hona chahiye
        input_df = pd.DataFrame(
            [{
                "Age": age,
                "StudyTimeWeekly": study_time,
                "Absences": absences,
                "Tutoring": YES_NO[tutoring],
                "ParentalSupport": SUPPORT_MAP[parental_support],
                "Extracurricular": YES_NO[extracurricular],
                "Sports": YES_NO[sports],
                "Music": YES_NO[music],
                "GradeClass": GRADE_MAP[grade_class],
            }]
        )

        scaled = scaler.transform(input_df)
        prediction = float(model.predict(scaled)[0])
        prediction = max(0.0, min(4.0, prediction))
        status, color = gpa_status(prediction)

        st.markdown(
            f"""
            <div class="result-card">
                <div class="label">Predicted GPA</div>
                <div class="gpa">{prediction:.2f}</div>
                <div class="outof">out of 4.00</div>
                <span class="badge" style="background:{color};">{status}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(prediction / 4.0)

        with st.expander("Model input dekho"):
            st.dataframe(input_df, use_container_width=True, hide_index=True)
    else:
        st.info("Left side mein details bharo aur **Predict GPA** dabao.")