import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Asthma Detection",
    page_icon="🫁",
    layout="wide"
)

st.sidebar.title("🫁 Asthma Detection")

st.sidebar.markdown("""
### About

Machine Learning Project

**Algorithm**
- Random Forest

**Dataset**
- Synthetic Asthma Dataset

**Developer**
- Farah Kurnia Mufida
- Teknik Informatika
""")

rf_model = joblib.load("models/random_forest_model.pkl")
st.title("🫁 Asthma Detection System")

st.markdown("""
### Machine Learning-Based Asthma Prediction

Aplikasi ini digunakan untuk memprediksi kemungkinan seseorang
mengalami asma berdasarkan data pasien menggunakan algoritma
**Random Forest**.
""")

st.divider()

st.subheader("Input Data Pasien")

st.caption("""
Silakan lengkapi seluruh data pasien sebelum melakukan prediksi.
""")

#========== age ==========
age = st.number_input(
    "Age (Years)",
    min_value=1,
    max_value=100,
    value=25
)

#========== gender ==========   
gender = st.selectbox(
    "Gender",
    [0,1],
    format_func=lambda x: "Female" if x==0 else "Male"
)

#========== BMI ==========
bmi = st.number_input(
    "BMI (Body Mass Index)",
    min_value=10.0,
    max_value=50.0,
    value=22.0
)

#========== smoking ==========
smoking = st.selectbox(
    "Smoking Status",
    ["Current Smoker", "Former Smoker", "Never"]
)

smoking = {
    "Current Smoker": 0,
    "Former Smoker": 1,
    "Never": 2
}[smoking]

#========== family history ==========
family_history = st.selectbox(
    "Family History of Asthma",
    ["Tidak Ada", "Ada"]
)

family_history = 0 if family_history == "Tidak Ada" else 1

#========== allergies ==========
allergies = st.selectbox(
    "Allergy Type",
    [
        "Dust",
        "Pet Hair",
        "Pollen",
        "Multiple Allergies",
        "None"
    ]
)

allergies = {
    "Dust":0,
    "Multiple Allergies":1,
    "Pet Hair":2,
    "Pollen":3,
    "None":4
}[allergies]

#========== air pollution ==========
air_pollution = st.slider(
    "Air Pollution Level (0 = Low, 5 = High)",
    0,
    5,
    2
)

#========== physical activity ==========
physical_activity = st.slider(
    "Physical Activity Level (0 = Low, 5 = High)",
    0,
    5,
    2
)

#========== occupation ==========
occupation = st.selectbox(
    "Work Environment",
    [
        "Indoor",
        "Outdoor"
    ]
)

occupation = {
    "Indoor": 0,
    "Outdoor": 1
}[occupation]

#========== comorbidities ==========
comorbidities = st.selectbox(
    "Comorbidities",
    [
        "Both",
        "Diabetes",
        "Hypertension",
        "Tidak Ada"
    ]
)

comorbidities = {
    "Both": 0,
    "Diabetes": 1,
    "Hypertension": 2,
    "Tidak Ada": 3
}[comorbidities]

#========== medication adherence ==========
medication = st.slider(
    "Medication Adherence (0 = Poor, 5 = Excellent)",
    0,
    5,
    3
)

#========== er visit ==========
er_visit = st.number_input(
    "Number of Emergency Room (ER) Visits",
    0,
    20,
    0
)

#========== peak flow ==========
peak_flow = st.number_input(
    "Peak Expiratory Flow (L/min)",
    100,
    700,
    400
)

#========== feno ==========
feno = st.number_input(
    "FeNO Level (ppb)",
    min_value=0,
    max_value=200,
    value=20,
    help="""
Normal (dewasa): < 25 ppb

Sedang: 25–50 ppb

Tinggi: > 50 ppb
"""
)

#========== asthma control ==========
control = st.slider(
    "Asthma Control Level (0 = Poor, 5 = Excellent)",
    0,
    5,
    3
)

if st.button("🔍 Predict Asthma Risk", use_container_width=True):

    input_data = pd.DataFrame([[ 
        age,
        gender,
        bmi,
        smoking,
        family_history,
        allergies,
        air_pollution,
        physical_activity,
        occupation,
        comorbidities,
        medication,
        er_visit,
        peak_flow,
        feno,
        control
    ]], columns=[
        "Age",
        "Gender",
        "BMI",
        "Smoking_Status",
        "Family_History",
        "Allergies",
        "Air_Pollution_Level",
        "Physical_Activity_Level",
        "Occupation_Type",
        "Comorbidities",
        "Medication_Adherence",
        "Number_of_ER_Visits",
        "Peak_Expiratory_Flow",
        "FeNO_Level",
        "Asthma_Control_Level"
    ])

    with st.spinner("Analyzing patient data..."):
        prediction = rf_model.predict(input_data)
        probability = rf_model.predict_proba(input_data)[0]

    st.divider()

    st.subheader("Prediction Result")

    if prediction[0] == 1:

        st.error("🫁 Asthma Detected")

        st.metric(
            "Prediction Confidence",
            f"{probability[1]*100:.2f}%"
        )

        st.progress(float(probability[1]))

        st.write("### Probability")

        st.write(f"🫁 Asthma : {probability[1]*100:.2f}%")
        st.write(f"✅ No Asthma : {probability[0]*100:.2f}%")
        
        chart = pd.DataFrame(
            {
                "Probability": [
                    probability[0],
                    probability[1]
                ]
            },
            index=[
                "No Asthma",
                "Asthma"
            ]
        )

        st.bar_chart(chart)

        st.warning("""
        Model mendeteksi bahwa pasien memiliki kemungkinan mengalami asma.

        Disarankan melakukan pemeriksaan lebih lanjut oleh tenaga medis.
        """)

    else:

        st.success("✅ No Asthma Detected")

        st.metric(
            "Prediction Confidence",
            f"{probability[0]*100:.2f}%"
        )

    st.progress(float(probability[0]))

    st.write("### 📊 Probability")

    st.write(f"✅ No Asthma : {probability[0]*100:.2f}%")
    st.write(f"🫁 Asthma : {probability[1]*100:.2f}%")

    with st.expander("💡 Penjelasan Hasil"):

        st.write("""
    Model Random Forest memprediksi bahwa pasien tidak menunjukkan
    indikasi mengalami asma berdasarkan data yang dimasukkan.

    Hasil ini bukan diagnosis medis dan tetap memerlukan konsultasi
    dengan dokter apabila terdapat gejala.
    """)

st.divider()

st.caption(
    "© 2026 Asthma Detection System | Developed using Streamlit & Random Forest"
)