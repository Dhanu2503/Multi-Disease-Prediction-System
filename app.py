import os
import pickle
import streamlit as st
from streamlit_option_menu import option_menu

from medication_data import MEDICATION_INFO


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Disease Prediction System",
    page_icon="🏥",
    layout="wide"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp {
    background-color: #F4F7FB;
}


/* FONT */
html, body, [class*="css"],
h1, h2, h3, p, label,
input, button {
    font-family: "Courier New", monospace !important;
}


/* MAIN TEXT */
h1, h2, h3 {
    color: #1E293B !important;
    font-weight: bold !important;
}

p, label {
    color: #334155 !important;
}


/* SIDEBAR */
section[data-testid="stSidebar"] {
    background-color: #0F172A !important;
    padding-top: 20px;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p {
    color: white !important;
}


/* INPUT BOXES */
.stNumberInput input {
    background-color: #FFFFFF !important;
    color: #1E293B !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
    padding: 10px !important;
}


/* INPUT FOCUS */
.stNumberInput input:focus {
    border: 2px solid #0F766E !important;
}


/* BUTTON */
.stButton button {
    background-color: #0F766E !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-size: 16px !important;
    font-weight: bold !important;
    padding: 12px !important;
}


/* BUTTON HOVER */
.stButton button:hover {
    background-color: #115E59 !important;
    color: white !important;
}


/* DIVIDER */
hr {
    border-color: #CBD5E1 !important;
}


/* ALERT BOX */
div[data-testid="stAlert"] {
    border-radius: 10px !important;
}


/* FOOTER */
[data-testid="stCaptionContainer"] {
    color: #64748B !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD TRAINED MODELS
# ==========================================

working_dir = os.path.dirname(os.path.abspath(__file__))


with open(
    f"{working_dir}/saved_models/diabetes_model.sav",
    "rb"
) as file:
    diabetes_model = pickle.load(file)


with open(
    f"{working_dir}/saved_models/heart_disease_model.sav",
    "rb"
) as file:
    heart_disease_model = pickle.load(file)


with open(
    f"{working_dir}/saved_models/parkinsons_model.sav",
    "rb"
) as file:
    parkinsons_model = pickle.load(file)


# ==========================================
# SHOW MEDICATION INFORMATION
# ==========================================

def show_medication_info(disease):

    info = MEDICATION_INFO[disease]

    st.divider()

    st.subheader("💊 " + info["title"])

    st.markdown("### General Medication Information")

    for medicine in info["medications"]:
        st.write("• " + medicine)

    st.markdown("### 🥗 Lifestyle Recommendations")

    for lifestyle in info["lifestyle"]:
        st.write("• " + lifestyle)

    st.warning("👨‍⚕️ " + info["doctor_message"])


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🏥 Multi-Disease")

    st.write("AI Prediction System")

    st.divider()

    selected = option_menu(
        menu_title=None,
        options=[
            "Diabetes Prediction",
            "Heart Disease Prediction",
            "Parkinson's Prediction"
        ],
        icons=[
            "activity",
            "heart",
            "person"
        ],
        default_index=0,

        styles={
            "container": {
                "padding": "0!important",
                "background-color": "#0F172A"
            },

            "icon": {
                "color": "#CBD5E1",
                "font-size": "18px"
            },

            "nav-link": {
                "font-size": "15px",
                "text-align": "left",
                "margin": "5px",
                "border-radius": "8px",
                "--hover-color": "#1E293B",
                "color": "#E2E8F0"
            },

            "nav-link-selected": {
                "background-color": "#0F766E",
                "color": "white",
                "font-weight": "bold"
            }
        }
    )


# ==========================================
# DIABETES PREDICTION
# ==========================================

if selected == "Diabetes Prediction":

    st.title("🩸 Diabetes Prediction using ML")

    st.write("Enter the patient's health information below.")

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        pregnancies = st.number_input(
            "Number of Pregnancies",
            min_value=0.0
        )

    with col2:
        glucose = st.number_input(
            "Glucose Level",
            min_value=0.0
        )

    with col3:
        blood_pressure = st.number_input(
            "Blood Pressure",
            min_value=0.0
        )

    with col1:
        skin_thickness = st.number_input(
            "Skin Thickness",
            min_value=0.0
        )

    with col2:
        insulin = st.number_input(
            "Insulin Level",
            min_value=0.0
        )

    with col3:
        bmi = st.number_input(
            "BMI",
            min_value=0.0
        )

    with col1:
        diabetes_pedigree = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            format="%.3f"
        )

    with col2:
        age = st.number_input(
            "Age",
            min_value=0
        )

    st.divider()

    if st.button(
        "🩺 Predict Diabetes",
        use_container_width=True
    ):

        user_input = [[
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            diabetes_pedigree,
            age
        ]]

        prediction = diabetes_model.predict(user_input)

        st.subheader("Prediction Result")

        if prediction[0] == 1:

            st.error(
                "⚠️ Higher likelihood of Diabetes detected."
            )

            show_medication_info("Diabetes")

        else:

            st.success(
                "✅ Lower likelihood of Diabetes detected."
            )


# ==========================================
# HEART DISEASE PREDICTION
# ==========================================

elif selected == "Heart Disease Prediction":

    st.title("❤️ Heart Disease Prediction using ML")

    st.write(
        "Enter the patient's heart health information below."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Age",
            min_value=0,
            key="heart_age"
        )

    with col2:
        sex = st.number_input(
            "Sex (1 = Male, 0 = Female)",
            min_value=0,
            max_value=1,
            key="sex"
        )

    with col3:
        cp = st.number_input(
            "Chest Pain Type",
            min_value=0,
            key="cp"
        )

    with col1:
        trestbps = st.number_input(
            "Resting Blood Pressure",
            min_value=0.0,
            key="trestbps"
        )

    with col2:
        chol = st.number_input(
            "Cholesterol",
            min_value=0.0,
            key="chol"
        )

    with col3:
        fbs = st.number_input(
            "Fasting Blood Sugar",
            min_value=0,
            max_value=1,
            key="fbs"
        )

    with col1:
        restecg = st.number_input(
            "Resting ECG",
            min_value=0,
            key="restecg"
        )

    with col2:
        thalach = st.number_input(
            "Maximum Heart Rate",
            min_value=0.0,
            key="thalach"
        )

    with col3:
        exang = st.number_input(
            "Exercise Induced Angina",
            min_value=0,
            max_value=1,
            key="exang"
        )

    with col1:
        oldpeak = st.number_input(
            "ST Depression",
            min_value=0.0,
            key="oldpeak"
        )

    with col2:
        slope = st.number_input(
            "Slope",
            min_value=0,
            key="slope"
        )

    with col3:
        ca = st.number_input(
            "Number of Major Vessels",
            min_value=0,
            key="ca"
        )

    with col1:
        thal = st.number_input(
            "Thalassemia",
            min_value=0,
            key="thal"
        )

    st.divider()

    if st.button(
        "❤️ Predict Heart Disease",
        use_container_width=True
    ):

        user_input = [[
            age,
            sex,
            cp,
            trestbps,
            chol,
            fbs,
            restecg,
            thalach,
            exang,
            oldpeak,
            slope,
            ca,
            thal
        ]]

        prediction = heart_disease_model.predict(user_input)

        st.subheader("Prediction Result")

        if prediction[0] == 1:

            st.error(
                "⚠️ Higher likelihood of Heart Disease detected."
            )

            show_medication_info("Heart Disease")

        else:

            st.success(
                "✅ Lower likelihood of Heart Disease detected."
            )


# ==========================================
# PARKINSON'S PREDICTION
# ==========================================

elif selected == "Parkinson's Prediction":

    st.title("🧠 Parkinson's Disease Prediction")

    st.write(
        "Enter the patient's voice measurement values below."
    )

    st.divider()

    features = [
        "MDVP:Fo(Hz)",
        "MDVP:Fhi(Hz)",
        "MDVP:Flo(Hz)",
        "MDVP:Jitter(%)",
        "MDVP:Jitter(Abs)",
        "MDVP:RAP",
        "MDVP:PPQ",
        "Jitter:DDP",
        "MDVP:Shimmer",
        "MDVP:Shimmer(dB)",
        "Shimmer:APQ3",
        "Shimmer:APQ5",
        "MDVP:APQ",
        "Shimmer:DDA",
        "NHR",
        "HNR",
        "RPDE",
        "DFA",
        "spread1",
        "spread2",
        "D2",
        "PPE"
    ]

    values = []

    col1, col2, col3 = st.columns(3)

    columns = [col1, col2, col3]

    for i, feature in enumerate(features):

        with columns[i % 3]:

            value = st.number_input(
                feature,
                value=0.0,
                format="%.6f",
                key=f"parkinson_{i}"
            )

            values.append(value)

    st.divider()

    if st.button(
        "🧠 Predict Parkinson's Disease",
        use_container_width=True
    ):

        prediction = parkinsons_model.predict([values])

        st.subheader("Prediction Result")

        if prediction[0] == 1:

            st.error(
                "⚠️ Higher likelihood of Parkinson's Disease detected."
            )

            show_medication_info("Parkinson's Disease")

        else:

            st.success(
                "✅ Lower likelihood of Parkinson's Disease detected."
            )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "⚠️ Educational project only. This AI system provides "
    "prediction and general health information. It is not a "
    "medical diagnosis or prescription. Consult a qualified "
    "healthcare professional for diagnosis and treatment."
)