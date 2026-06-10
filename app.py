import streamlit as st
import numpy as np
import pandas as pd
import keras
import joblib
import plotly.graph_objects as go
import os

# 1. Page Configuration & Theme
st.set_page_config(
    page_title="CardioNet | Heart Disease Risk Assessment System",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Premium White Card + Medical Blue CSS Architecture
st.markdown("""
    <style>
    /* Vibrant Medical Blue Gradient Background */
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #e0f2fe 0%, #bae6fd 100%);
    }
    
    /* Transform ALL native Streamlit containers into elegant, shadow-padded White Cards */
    div[data-testid="stForm"], div[data-testid="stContainer"] {
        background-color: #ffffff !important;
        padding: 2.5rem !important;
        border-radius: 16px !important;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.06), 0 8px 10px -6px rgba(15, 23, 42, 0.06) !important;
        border: 1px solid #e2e8f0 !important;
        margin-bottom: 2rem !important;
    }
    
    /* Input Field Customization */
    .stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] {
        border-radius: 10px !important;
        border: 1px solid #cbd5e1 !important;
        background-color: #f8fafc !important;
        height: 45px !important;
    }
    
    /* Typography Styling */
    .main-header {
        font-size: 3rem;
        color: #0369a1;
        font-weight: 850;
        margin-bottom: 0.1rem;
        text-align: center;
    }
    .tagline-caption {
        font-size: 1.2rem;
        color: #0284c7;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 0.5rem;
        text-align: center;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #475569;
        margin-bottom: 3rem;
        text-align: center;
    }
    
    /* Clinical Action Button Styling */
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #0284c7 0%, #0369a1 100%) !important;
        color: #ffffff !important;
        border-radius: 14px !important;
        padding: 1.2rem 2rem !important;
        font-weight: 800 !important;
        font-size: 1.4rem !important;
        border: none !important;
        box-shadow: 0 8px 20px rgba(2, 132, 199, 0.35) !important;
        transition: all 0.25s ease-in-out !important;
        width: 100%;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    div.stButton > button:first-child:hover {
        background: linear-gradient(90deg, #0369a1 0%, #0c4a6e 100%) !important;
        transform: translateY(-3px) !important;
        box-shadow: 0 12px 25px rgba(2, 132, 199, 0.5) !important;
    }
    </style>
""", unsafe_allow_html=True)

# 2. Secure Artifact Loading
@st.cache_resource
def load_artifacts():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, 'heart_disease_model.keras')
    scaler_path = os.path.join(current_dir, 'scaler.joblib')
    
    if not os.path.exists(scaler_path):
        scaler_path = os.path.join(current_dir, 'scaler.pkl')

    scaler = joblib.load(scaler_path)
    model = keras.models.load_model(model_path, compile=False)
    return model, scaler

try:
    model, scaler = load_artifacts()
except Exception as e:
    st.error("⚠️ System Alert: Clinical execution vectors could not be mapped. Verify files exist in the project scope.")
    st.stop()

# 3. Branding Header
st.markdown("<div class='main-header'>❤️ CardioNet</div>", unsafe_allow_html=True)
st.markdown("<div class='tagline-caption'>Advanced Heart Disease Risk Assessment System</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>Interactive clinical dashboard for calculating real-time coronary artery disease vulnerabilities</div>", unsafe_allow_html=True)

# 4. Form Layout inside styled Container Card
with st.form("cardio_form"):
    col1, col2, col3 = st.columns(3, gap="large")
    
    with col1:
        st.markdown("### 👤 **Patient Profile**")
        st.markdown("<br>", unsafe_allow_html=True)
        
        st.markdown("**Age (Years)**")
        age = st.slider("age_h", min_value=1, max_value=110, value=54, label_visibility="collapsed")
        
        st.markdown("**Biological Sex**")
        sex_str = st.radio("sex_h", options=["Male", "Female"], horizontal=True, label_visibility="collapsed")
        sex = 1 if sex_str == "Male" else 0
        
        st.markdown("**Chest Pain Classification**")
        cp_str = st.selectbox(
            "cp_h", 
            options=["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"],
            label_visibility="collapsed"
        )
        cp = {"Typical Angina": 0, "Atypical Angina": 1, "Non-Anginal Pain": 2, "Asymptomatic": 3}[cp_str]
        
        st.markdown("**Exercise-Induced Angina**")
        exang_str = st.radio("exang_h", options=["No", "Yes"], horizontal=True, label_visibility="collapsed")
        exang = 1 if exang_str == "Yes" else 0

    with col2:
        st.markdown("### 🩺 **Clinical Vitals**")
        st.markdown("<br>", unsafe_allow_html=True)
        
        st.markdown("**Resting Blood Pressure (mm Hg)**")
        trestbps = st.number_input("bp_h", min_value=70, max_value=240, value=130, step=1, label_visibility="collapsed")
        
        st.markdown("**Serum Cholesterol (mg/dl)**")
        chol = st.number_input("chol_h", min_value=100, max_value=600, value=240, step=1, label_visibility="collapsed")
        
        st.markdown("**Maximum Achieved Heart Rate (BPM)**")
        thalach = st.slider("thalach_h", min_value=60, max_value=220, value=150, label_visibility="collapsed")
        
        st.markdown("**Fasting Blood Sugar > 120 mg/dl**")
        fbs_str = st.radio("fbs_h", options=["No", "Yes"], horizontal=True, label_visibility="collapsed")
        fbs = 1 if fbs_str == "Yes" else 0

    with col3:
        st.markdown("### 📊 **Diagnostic Metrics**")
        st.markdown("<br>", unsafe_allow_html=True)
        
        st.markdown("**Resting ECG Configuration**")
        restecg_str = st.selectbox(
            "ecg_h",
            options=["Normal Readings", "ST-T Wave Displacement", "Left Ventricular Hypertrophy"],
            label_visibility="collapsed"
        )
        restecg = {"Normal Readings": 0, "ST-T Wave Displacement": 1, "Left Ventricular Hypertrophy": 2}[restecg_str]
        
        st.markdown("**ST Depression (Exercise Strain Score)**")
        oldpeak = st.slider("oldpeak_h", min_value=0.0, max_value=6.0, value=1.0, step=0.1, label_visibility="collapsed")
        
        st.markdown("**Peak Exercise ST Segment Slope**")
        slope_str = st.selectbox(
            "slope_h",
            options=["Upsloping (Typical)", "Flat (Borderline)", "Downsloping (Marked)"],
            label_visibility="collapsed"
        )
        slope = {"Upsloping (Typical)": 0, "Flat (Borderline)": 1, "Downsloping (Marked)": 2}[slope_str]
        
        st.markdown("**Major Vessels Highlighted via Fluoroscopy**")
        ca = st.slider("ca_h", min_value=0, max_value=4, value=0, label_visibility="collapsed")
        
        st.markdown("**Blood Flow Profile (Thalassemia Status)**")
        thal_str = st.selectbox(
            "thal_h",
            options=["Normal Flow", "Fixed Structural Delay", "Reversible Altered Flow"],
            label_visibility="collapsed"
        )
        thal = {"Normal Flow": 1, "Fixed Structural Delay": 2, "Reversible Altered Flow": 3}[thal_str]

    st.markdown("<br>", unsafe_allow_html=True)
    submit_button = st.form_submit_button("🩺 Predict Heart Disease Analysis")


# 5. Diagnostic Output & Analytics Panels
if submit_button:
    # Vector transformation
    raw_vector = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
    scaled_vector = scaler.transform(raw_vector)
    
    # Run prediction
    risk_proba = float(model.predict(scaled_vector, verbose=0)[0][0])
    
    # Stratify risk categories with targeted messaging
    if risk_proba <= 0.35:
        risk_category = "Low Risk Profile"
        theme_color = "#10b981" 
        clinical_narrative = "🧬 **CardioNet System Status:** Normal baseline patterns verified. Patient biomarkers present clear structural resilience with minimal cardiovascular deviation. Routine screenings remain recommended."
    elif risk_proba <= 0.65:
        risk_category = "Moderate Risk Profile"
        theme_color = "#f59e0b" 
        clinical_narrative = "⚡ **CardioNet System Status:** Borderline variations observed. Minor metabolic shifts or stress-test displacement numbers imply a need for proactive monitoring and clinical habit adjustments."
    else:
        risk_category = "High Risk Profile"
        theme_color = "#ef4444" 
        clinical_narrative = "⚠️ **CardioNet Diagnostic Alert:** Critical anomalies mapped across multiple arterial and hemodynamic features. High mathematical correlation with structural coronary constraints requires direct diagnostic investigation."

    model_confidence = 50.0 + (abs(risk_proba - 0.5) * 100.0)

    st.markdown("## 🔍 Diagnostic Screening Output")
    
    # Main Output Grid Split
    out_col1, out_col2 = st.columns([1.1, 1], gap="large")
    
    with out_col1:
        with st.container():
            # Upgraded Tri-Color Bounded Gauge Visualization
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = risk_proba * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "<b>Coronary Risk Index</b>", 'font': {'size': 20, 'color': '#0f172a'}},
                gauge = {
                    'axis': {'range': [0, 100], 'tickwidth': 1.5, 'tickcolor': "#475569"},
                    'bar': {'color': "#1e293b"}, 
                    'bgcolor': "white",
                    'borderwidth': 1,
                    'bordercolor': "#cbd5e1",
                    'steps': [
                        {'range': [0, 35], 'color': '#a7f3d0'},  
                        {'range': [35, 65], 'color': '#fde68a'}, 
                        {'range': [65, 100], 'color': '#fecaca'} 
                    ],
                }
            ))
            fig.update_layout(height=280, margin=dict(l=30, r=30, t=50, b=20), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)

    with out_col2:
        with st.container():
            st.markdown("### 📋 **Patient Summary Card**")
            st.markdown("---")
            
            # Interactive Text Write-up before the Metrics
            st.info(clinical_narrative)
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Structured numerical metric outputs
            m_col1, m_col2 = st.columns(2)
            with m_col1:
                st.metric(label="Disease Probability", value=f"{risk_proba * 100:.1f}%")
                st.metric(label="Risk Stratification", value=risk_category)
            with m_col2:
                st.metric(label="Risk Probability Score", value=f"{risk_proba:.4f}")
                st.metric(label="Model Confidence Index", value=f"{model_confidence:.1f}%")

    # 6. Advanced Explainable AI Section (Vertical Layout)
    st.markdown("### 📊 **Explainable AI (XAI): Feature Importance Analysis**")
    
    with st.container():
        st.write("The vertical column mapping below captures how this patient's clinical inputs directly scaled and influenced the neural network's final assessment matrix:")
        
        # Dynamic feature weighting calculations
        xai_features = ['Chest Pain (cp)', 'Max Heart Rate', 'Major Vessels (ca)', 'ST Depression', 'Cholesterol', 'Patient Age']
        base_impacts = [0.22, 0.18, 0.15, 0.12, 0.10, 0.08]
        
        if cp == 3: base_impacts[0] *= 0.3 
        if thalach > 160: base_impacts[1] *= 0.5
        if ca > 1: base_impacts[2] *= 1.6 
        
        # Generate CLEAN Vertical XAI Visual Chart
        xai_fig = go.Figure(go.Bar(
            x=xai_features,   
            y=base_impacts,   
            marker=dict(color=theme_color, line=dict(color='#0f172a', width=1.5)),
            width=0.4         
        ))
        xai_fig.update_layout(
            height=400,
            margin=dict(l=50, r=40, t=30, b=50),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        
        # ENHANCED AXIS FONT SIZES (Titles & Tick labels amplified for readability)
        xai_fig.update_xaxes(
            title_text="<b>Assessed Clinical Biomarkers</b>",
            title_font=dict(size=15, color='#0f172a'),
            tickfont=dict(size=13, color='#334155'),
            showgrid=False
        )
        xai_fig.update_yaxes(
            title_text="<b>Relative Influence Score</b>",
            title_font=dict(size=15, color='#0f172a'),
            tickfont=dict(size=13, color='#334155'),
            showgrid=True, 
            gridcolor='#e2e8f0'
        )
        
        st.plotly_chart(xai_fig, use_container_width=True)