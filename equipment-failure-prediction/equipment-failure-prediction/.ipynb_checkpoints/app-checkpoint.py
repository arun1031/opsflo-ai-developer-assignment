import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.append(str(ROOT / "src"))
from feature_engineering import add_features

st.set_page_config(page_title="Equipment Failure Prediction", page_icon="⚙️", layout="wide")

st.markdown(
    """
    <style>
    .stApp {background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);}
    header, footer {visibility: hidden;}
    .block-container {padding-top: 1rem; padding-bottom: 0rem; max-width: 1200px;}
    [data-testid="stWidgetLabel"] p, label, .stRadio p {color: #e8f1f5 !important; font-weight: 600;}
    .title {text-align: center; font-size: 2.2rem; font-weight: 800; color: #ffffff; margin-bottom: 0;}
    .sub {text-align: center; color: #9fd3e6; margin-bottom: 1rem;}
    div.stButton > button {
        width: 100%; height: 3.6rem; font-size: 1.2rem; font-weight: 700;
        color: white; border: none; border-radius: 14px;
        background: linear-gradient(90deg, #ff7e5f, #feb47b);
        box-shadow: 0 6px 18px rgba(0,0,0,0.35);
    }
    div.stButton > button:hover {transform: scale(1.03); color: white;}
    .card {border-radius: 14px; padding: 0.9rem 1.2rem; text-align: center; color: white;
           font-size: 1.2rem; font-weight: 700;}
    .ok {background: rgba(46, 204, 113, 0.85);}
    .bad {background: rgba(231, 76, 60, 0.9);}
    .wait {background: rgba(255, 255, 255, 0.12);}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "trained_model.pkl")


model = load_model()

st.markdown('<div class="title">⚙️ Equipment Failure Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="sub">Enter the machine readings, then click Predict</div>', unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
with c1:
    air = st.slider("Air temperature [K]", 295.0, 305.0, 300.0, 0.1)
    process = st.slider("Process temperature [K]", 305.0, 314.0, 310.0, 0.1)
with c2:
    speed = st.slider("Rotational speed [rpm]", 1160, 2900, 1500)
    torque = st.slider("Torque [Nm]", 3.0, 77.0, 40.0, 0.1)
with c3:
    wear = st.slider("Tool wear [min]", 0, 253, 100)
    kind = st.radio("Product quality type", ["L", "M", "H"], horizontal=True)

b1, b2 = st.columns([1, 2])
with b1:
    clicked = st.button("🔍 Predict")
with b2:
    if clicked:
        row = pd.DataFrame([{
            "Type": kind,
            "Air temperature [K]": air,
            "Process temperature [K]": process,
            "Rotational speed [rpm]": speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": wear,
        }])
        risk = model.predict_proba(add_features(row))[0, 1]
        if risk >= 0.5:
            st.markdown(f'<div class="card bad">⚠️ Failure predicted. Risk {risk:.0%}. Inspect the machine.</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="card ok">✅ No failure predicted. Risk {risk:.0%}.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="card wait">Result will appear here</div>', unsafe_allow_html=True)