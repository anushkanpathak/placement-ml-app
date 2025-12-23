import os

import streamlit as st
import joblib
import numpy as np

model = joblib.load("placement_model.pkl")

st.title("🎓 Industry Placement Prediction System")

cgpa = st.slider("CGPA", 5.5, 10.0, 7.5)
backlogs = st.slider("Backlogs", 0, 5, 0)
attendance = st.slider("Attendance (%)", 60, 100, 80)

st.subheader("Technical Skills")
python = st.checkbox("Python")
java = st.checkbox("Java")
sql = st.checkbox("SQL")
dsa = st.checkbox("DSA")
dbms = st.checkbox("DBMS")
os = st.checkbox("OS")
ml = st.checkbox("ML Basics")

projects = st.slider("Projects Count", 0, 5, 2)
internship = st.checkbox("Internship")
hackathon = st.checkbox("Hackathon")

skills = [python, java, sql, dsa, dbms, os, ml]
skills = [1 if s else 0 for s in skills]

skill_count = sum(skills)
core_skill_score = dsa + dbms + os

if cgpa < 7:
    cgpa_level = 0
elif cgpa < 8:
    cgpa_level = 1
else:
    cgpa_level = 2

if st.button("Predict Placement Probability"):
    X = np.array([[
        cgpa, backlogs, attendance,
        *skills,
        projects, internship, hackathon,
        skill_count, core_skill_score, cgpa_level
    ]])

    prob = model.predict_proba(X)[0][1]

    st.subheader(f"📊 Probability: {prob*100:.2f}%")

    if prob >= 0.75:
        st.success("✅ Strong placement candidate")
    elif prob >= 0.6:
        st.warning("⚠️ Moderate chance – improve profile")
    else:
        st.error("❌ Low chance – skill up recommended")
