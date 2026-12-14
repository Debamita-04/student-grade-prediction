import streamlit as st
import pandas as pd
from pathlib import Path
from src.model import load_data, train_models, predict_one, FEATURE_COLUMNS, TARGET

st.set_page_config(page_title="Student Grade Prediction", page_icon="🎓", layout="wide")
st.title("🎓 Student Grade Prediction")
st.caption("Predict a student's final mathematics grade (0–20) using historical academic and background information.")

@st.cache_data
def get_data():
    return load_data()

@st.cache_resource
def get_models():
    df = get_data()
    return train_models(df)

try:
    df = get_data()
    results, fitted, preprocessor_info = get_models()
except Exception as exc:
    st.error("The dataset could not be loaded. Check your internet connection and try again.")
    st.code(str(exc))
    st.info("The app downloads the official UCI Student Performance dataset on first run.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Predict a grade", "Model comparison", "About the dataset"])

with tab1:
    st.subheader("Enter student details")
    st.write("The values below use the UCI dataset's original scales. Study time is an ordinal category; absences are recorded school absences.")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.slider("Age", 15, 22, 17)
        studytime = st.selectbox("Weekly study time", [1, 2, 3, 4], index=1,
            format_func=lambda x: {1:"< 2 hours", 2:"2–5 hours", 3:"5–10 hours", 4:"> 10 hours"}[x])
        absences = st.slider("Number of absences", 0, 75, 4)
        failures = st.slider("Past class failures", 0, 4, 0)
    with c2:
        g1 = st.slider("Previous period grade (G1)", 0, 20, 10)
        g2 = st.slider("Previous period grade (G2)", 0, 20, 10)
        medu = st.selectbox("Mother's education (0–4)", [0,1,2,3,4], index=2,
            help="0 none, 1 primary (4th grade), 2 5th–9th grade, 3 secondary, 4 higher education")
        fedu = st.selectbox("Father's education (0–4)", [0,1,2,3,4], index=2)
        schoolsup = st.selectbox("Extra educational support", ["no", "yes"])
        internet = st.selectbox("Internet access at home", ["yes", "no"])
    with c3:
        famsup = st.selectbox("Family educational support", ["yes", "no"])
        activities = st.selectbox("Extracurricular activities", ["yes", "no"])
        higher = st.selectbox("Wants to pursue higher education", ["yes", "no"])
        paid = st.selectbox("Extra paid classes", ["no", "yes"])
    row = {
        "age": age, "studytime": studytime, "absences": absences, "failures": failures,
        "Medu": medu, "Fedu": fedu, "G1": g1, "G2": g2, "schoolsup": schoolsup, "internet": internet,
        "famsup": famsup, "activities": activities, "higher": higher, "paid": paid
    }
    if st.button("Predict final grade", type="primary"):
        pred = predict_one(fitted["Ridge Regression"], row)
        st.metric("Predicted final grade", f"{pred:.1f} / 20")
        if pred < 10:
            st.warning("This estimate suggests the student may benefit from additional academic support.")
        else:
            st.success("This estimate is at or above the dataset's usual passing threshold (10/20).")
        st.caption("This is an educational estimate, not a definitive assessment of a student's ability.")

with tab2:
    st.subheader("Held-out test-set performance")
    st.dataframe(results.style.format({"RMSE":"{:.3f}", "R²":"{:.3f}"}), use_container_width=True)
    best = results.sort_values("RMSE").iloc[0]
    st.info(f"Lowest test RMSE in this run: {best['Model']} ({best['RMSE']:.3f}).")
    st.caption("R² can be negative on a small test set. Results may vary slightly if the split or dataset changes.")

with tab3:
    st.subheader("Dataset and feature notes")
    st.write(f"Loaded **{len(df)}** mathematics student records from the UCI Student Performance dataset.")
    st.write("Target: **G3**, the final mathematics grade on a 0–20 scale.")
    st.write("G1 and G2 (earlier-period grades) are included as previous academic marks, as required for this prediction task. They are available before the final grade G3.")
    st.write("The dataset does not contain a direct attendance-rate or weekly-hours field. `absences` is used as an attendance-related indicator, and `studytime` is the dataset's ordinal weekly-study-time category.")
    st.write("The dataset describes students from two Portuguese schools; it should not be treated as a representative sample of all students.")
    st.write("Source: Cortez (2008), UCI Machine Learning Repository, Student Performance, DOI: 10.24432/C5TG7T.")
