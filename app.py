import streamlit as st
import time
import random
import pandas as pd
from collections import deque
import joblib
import numpy as np

# -------------------------------
# Load Hugging Face model (local .pkl)
# -------------------------------
try:
    model_data = joblib.load("advanced_heart_risk_model_20250713_151433.pkl")
    calibrated_ensemble = model_data['calibrated_ensemble']
    scaler = model_data['scaler']
    feature_names = model_data['feature_names']
    optimal_threshold = model_data['optimal_threshold']
    model_loaded = True
    st.success("✅ Advanced Heart Risk AI model loaded successfully!")
except (FileNotFoundError, Exception) as e:
    st.warning(f"⚠️ Model loading issue: {str(e)[:100]}... Using mock predictions.")
    model_loaded = False


# -------------------------------
# Patient baseline info
# -------------------------------
base_patient = {
    'age': 52,
    'gender': 2,
    'height': 175,
    'weight': 85.0,
    'cholesterol': 2,
    'gluc': 2,
    'smoke': 0,
    'alco': 0,
    'active': 1
}

# -------------------------------
# Advanced Feature Engineering for Hugging Face model
# -------------------------------
def create_advanced_feature_engineering(vitals):
    """Create advanced features matching the model's training pipeline"""
    data = base_patient.copy()
    data['ap_hi'] = vitals['systolic_bp']
    data['ap_lo'] = vitals['diastolic_bp']
    
    df = pd.DataFrame([data])
    age_years = float(data['age'])
    
    # Age features - convert to days for model compatibility
    df['age'] = age_years * 365.25
    df['age_normalized'] = (df['age'] - (25 * 365.25)) / ((70*365.25) - (25*365.25))
    df['age_risk_exponential'] = np.where(age_years > 45, 
                                         np.exp(np.clip((age_years - 45) / 10, 0, 5)), 1.0)
    df['age_squared'] = age_years ** 2
    df['age_log'] = np.log1p(age_years)
    
    # Blood pressure features
    df['pulse_pressure'] = df['ap_hi'] - df['ap_lo']
    df['mean_arterial_pressure'] = df['ap_lo'] + (df['pulse_pressure'] / 3)
    
    # Metabolic features
    df['metabolic_profile'] = df['cholesterol'] / max(age_years, 1)
    df['metabolic_syndrome_risk'] = ((df['cholesterol'] > 1).astype(int) + 
                                    (df['gluc'] > 1).astype(int) + 
                                    (df['ap_hi'] > 140).astype(int))
    
    # Gender interaction features
    df['male_age_interaction'] = (df['gender'] == 2).astype(int) * age_years
    df['female_chol_interaction'] = (df['gender'] == 1).astype(int) * df['cholesterol']
    df['gender_specific_risk'] = np.where(df['gender'] == 1, 
                                         df['cholesterol'] * 0.008, 
                                         age_years * 0.1 + df['cholesterol'] * 0.005)
    
    # Medical risk scores
    df['framingham_score'] = (age_years * 0.04 + 
                              (df['ap_hi'] - 120) * 0.02 + 
                              df['cholesterol'] * 15)
    df['traditional_risk_score'] = (age_years * 0.04 + df['gender'] * 10 + 
                                   (df['cholesterol'] - 1) * 20 + df['ap_hi'] * 0.1 + 
                                   df['gluc'] * 20)
    df['cardiac_risk_score'] = (df['pulse_pressure'] * 0.2 + df['ap_hi'] * 0.1)
    df['combined_risk_score'] = (df['traditional_risk_score'] * 0.4 + 
                                df['cardiac_risk_score'] * 0.6)
    
    # Statistical aggregations for key features
    key_features = ['age', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc']
    available_features = [f for f in key_features if f in df.columns]
    if len(available_features) >= 3:
        feature_data = df[available_features]
        df['feature_mean'] = feature_data.mean(axis=1)
        df['feature_std'] = feature_data.std(axis=1)
        df['feature_median'] = feature_data.median(axis=1)
        df['feature_max'] = feature_data.max(axis=1)
        df['feature_min'] = feature_data.min(axis=1)
        df['feature_range'] = df['feature_max'] - df['feature_min']
    
    # Age-based categorical encoding
    if age_years < 45:
        df['age_group_encoded'] = 0
    elif age_years < 55:
        df['age_group_encoded'] = 1
    elif age_years < 65:
        df['age_group_encoded'] = 2
    else:
        df['age_group_encoded'] = 3
    
    # Cholesterol category encoding
    chol_val = df['cholesterol'].iloc[0]
    if chol_val <= 1.5:
        df['chol_category_encoded'] = 0
    elif chol_val <= 2.5:
        df['chol_category_encoded'] = 1
    elif chol_val <= 3.5:
        df['chol_category_encoded'] = 2
    else:
        df['chol_category_encoded'] = 3
    
    # Blood pressure category encoding
    bp_val = df['ap_hi'].iloc[0]
    if bp_val < 120:
        df['bp_category_encoded'] = 0
    elif bp_val < 140:
        df['bp_category_encoded'] = 1
    elif bp_val < 160:
        df['bp_category_encoded'] = 2
    elif bp_val < 180:
        df['bp_category_encoded'] = 3
    else:
        df['bp_category_encoded'] = 4
    
    return df

def make_features(vitals):
    """Prepare features for the advanced model"""
    if not model_loaded:
        return None
    
    # Apply advanced feature engineering
    engineered_df = create_advanced_feature_engineering(vitals)
    
    # Prepare features for prediction (select only numeric features)
    X = engineered_df.reindex(columns=feature_names, fill_value=0)
    X = X.select_dtypes(include=[np.number]).fillna(0)
    return scaler.transform(X)

def predict_risk(vitals):
    if not model_loaded:
        # Mock prediction when model is not available
        prob = random.uniform(0.1, 0.8)
        pred = 1 if prob > 0.5 else 0
    else:
        try:
            X_scaled = make_features(vitals)
            if X_scaled is not None:
                prob = calibrated_ensemble.predict_proba(X_scaled)[0,1]
                pred = (prob >= optimal_threshold).astype(int)
            else:
                # Fallback to mock if feature engineering fails
                prob = random.uniform(0.1, 0.8)
                pred = 1 if prob > 0.5 else 0
        except Exception as e:
            # Fallback to mock if model prediction fails
            prob = random.uniform(0.1, 0.8)
            pred = 1 if prob > 0.5 else 0
    
    if prob < 0.20:
        category = "Low"
    elif prob < 0.45:
        category = "Moderate"
    elif prob < 0.70:
        category = "High"
    else:
        category = "Critical"
    return prob, category, pred

# -------------------------------
# Example patients with specific vital signs
# -------------------------------
def get_example_patient(patient_type):
    """Get specific example patients for demonstration"""
    
    examples = {
        'normal': {
            "name": "Sarah Johnson, 28F",
            "heart_rate": 72,
            "systolic_bp": 110,
            "diastolic_bp": 70,
            "spo2": 98,
            "risk_pattern": "Normal",
            "description": "Healthy young adult with optimal vitals"
        },
        'moderate': {
            "name": "Michael Chen, 45M", 
            "heart_rate": 88,
            "systolic_bp": 135,
            "diastolic_bp": 88,
            "spo2": 95,
            "risk_pattern": "Moderate",
            "description": "Middle-aged with some risk factors"
        },
        'high': {
            "name": "Robert Williams, 62M",
            "heart_rate": 105,
            "systolic_bp": 165,
            "diastolic_bp": 95,
            "spo2": 89,
            "risk_pattern": "High", 
            "description": "Elderly with multiple risk factors"
        }
    }
    
    return examples.get(patient_type, examples['normal'])

def generate_fake_vitals():
    # Get the current patient from session state, default to normal
    if 'current_patient' not in st.session_state:
        st.session_state.current_patient = 'normal'
    
    return get_example_patient(st.session_state.current_patient)

# -------------------------------
# Threshold alerts
# -------------------------------
def check_thresholds(vitals):
    alerts = []
    if vitals["heart_rate"] < 50: 
        alerts.append("Bradycardia")
    elif vitals["heart_rate"] > 120: 
        alerts.append("Tachycardia")
    if vitals["systolic_bp"] < 90 or vitals["diastolic_bp"] < 60: 
        alerts.append("Hypotension")
    elif vitals["systolic_bp"] > 140 or vitals["diastolic_bp"] > 90: 
        alerts.append("Hypertension")
    if vitals["spo2"] < 92: 
        alerts.append("Hypoxemia")
    return alerts

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(
    page_title="Cardiac Risk Monitor",
    page_icon="🫀",
    layout="wide"
)

st.title("🫀 Real-time Cardiac Risk Monitor")
st.subheader("Simulated Live Vitals + Advanced AI Risk Prediction")

if model_loaded:
    st.info("""
    **Advanced Heart Risk AI v4** - Stacked Ensemble Model
    - **Sensitivity:** 85.2% (catches 85% of actual cases)
    - **Specificity:** 53.4% (53% of healthy individuals correctly identified)
    - **Accuracy:** 69.3% overall
    - **Model:** 6-algorithm ensemble with probability calibration
    """)
else:
    st.warning("Using mock predictions for demonstration")

# Sidebar for controls
st.sidebar.header("Controls")
auto_refresh = st.sidebar.checkbox("Auto-refresh", value=True)
refresh_interval = st.sidebar.slider("Refresh interval (seconds)", 1, 10, 2)

# Example patients
st.sidebar.header("👥 Example Patients")
st.sidebar.markdown("""
**🟢 Sarah Johnson, 28F**
- Heart Rate: 72 bpm
- BP: 110/70 mmHg
- SpO₂: 98%
- *Healthy young adult*

**🟡 Michael Chen, 45M**
- Heart Rate: 88 bpm  
- BP: 135/88 mmHg
- SpO₂: 95%
- *Middle-aged with risk factors*

**🔴 Robert Williams, 62M**
- Heart Rate: 105 bpm
- BP: 165/95 mmHg
- SpO₂: 89%
- *Elderly with multiple risks*
""")

# Alert thresholds
st.sidebar.header("⚠️ Alert Thresholds")
st.sidebar.markdown("""
- **Bradycardia:** HR < 50 bpm
- **Tachycardia:** HR > 120 bpm
- **Hypotension:** BP < 90/60 mmHg
- **Hypertension:** BP > 140/90 mmHg
- **Hypoxemia:** SpO₂ < 92%
""")


# Initialize session state for data storage
if 'data' not in st.session_state:
    st.session_state.data = {
        'hr_hist': deque(maxlen=50),
        'sbp_hist': deque(maxlen=50),
        'dbp_hist': deque(maxlen=50),
        'spo2_hist': deque(maxlen=50),
        'risk_hist': deque(maxlen=50),
        'alerts_hist': deque(maxlen=20)
    }

# Main dashboard layout
col1, col2, col3, col4 = st.columns(4)

# Generate new vitals
vitals = generate_fake_vitals()
prob, risk_category, risk_pred = predict_risk(vitals)
alerts = check_thresholds(vitals)

# Update history
st.session_state.data['hr_hist'].append(vitals["heart_rate"])
st.session_state.data['sbp_hist'].append(vitals["systolic_bp"])
st.session_state.data['dbp_hist'].append(vitals["diastolic_bp"])
st.session_state.data['spo2_hist'].append(vitals["spo2"])
st.session_state.data['risk_hist'].append(prob)
st.session_state.data['alerts_hist'].append({
    'timestamp': pd.Timestamp.now(),
    'alerts': alerts,
    'patient_name': vitals.get('name', 'Unknown'),
    'risk_pattern': vitals.get('risk_pattern', 'Unknown')
})

# Display current vitals
with col1:
    st.metric("Heart Rate", f"{vitals['heart_rate']} bpm", 
              delta=None if not alerts else "⚠️" if "Tachycardia" in alerts or "Bradycardia" in alerts else None)

with col2:
    st.metric("Blood Pressure", f"{vitals['systolic_bp']}/{vitals['diastolic_bp']} mmHg",
              delta=None if not alerts else "⚠️" if "Hypertension" in alerts or "Hypotension" in alerts else None)

with col3:
    st.metric("SpO₂", f"{vitals['spo2']}%",
              delta=None if not alerts else "⚠️" if "Hypoxemia" in alerts else None)

with col4:
    risk_color = "normal"
    if risk_category == "Low":
        risk_color = "normal"
    elif risk_category == "Moderate":
        risk_color = "off"
    elif risk_category == "High":
        risk_color = "inverse"
    else:
        risk_color = "inverse"
    
    st.metric("Risk Category", risk_category, f"{prob:.3f}")

# Display patient information
if 'name' in vitals:
    pattern_colors = {
        "Normal": "🟢",
        "Moderate": "🟡", 
        "High": "🔴"
    }
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.info(f"""
        {pattern_colors.get(vitals['risk_pattern'], '⚪')} **Current Patient:** {vitals['name']}
        **Pattern:** {vitals['risk_pattern']} Risk - {vitals.get('description', '')}
        """)
    
    with col2:
        st.markdown("**Select Patient:**")
        col2a, col2b, col2c = st.columns(3)
        
        with col2a:
            if st.button("🟢 Sarah", key="btn_sarah"):
                st.session_state.current_patient = 'normal'
                st.rerun()
        
        with col2b:
            if st.button("🟡 Michael", key="btn_michael"):
                st.session_state.current_patient = 'moderate'
                st.rerun()
        
        with col2c:
            if st.button("🔴 Robert", key="btn_robert"):
                st.session_state.current_patient = 'high'
                st.rerun()

# Alerts section
if alerts:
    st.error(f"⚠️ **Active Alerts:** {', '.join(alerts)}")
else:
    st.success("✅ No anomalies detected")

# Charts section
st.subheader("Live Vitals Monitoring")

# Create tabs for different chart views
tab1, tab2, tab3, tab4 = st.tabs(["Heart Rate", "Blood Pressure", "SpO₂", "Risk Probability"])

with tab1:
    if st.session_state.data['hr_hist']:
        hr_df = pd.DataFrame({
            'Heart Rate (bpm)': list(st.session_state.data['hr_hist']),
            'Time': range(len(st.session_state.data['hr_hist']))
        })
        st.line_chart(hr_df.set_index('Time')['Heart Rate (bpm)'])

with tab2:
    if st.session_state.data['sbp_hist'] and st.session_state.data['dbp_hist']:
        bp_df = pd.DataFrame({
            'Systolic BP': list(st.session_state.data['sbp_hist']),
            'Diastolic BP': list(st.session_state.data['dbp_hist']),
            'Time': range(len(st.session_state.data['sbp_hist']))
        })
        st.line_chart(bp_df.set_index('Time')[['Systolic BP', 'Diastolic BP']])

with tab3:
    if st.session_state.data['spo2_hist']:
        spo2_df = pd.DataFrame({
            'SpO₂ (%)': list(st.session_state.data['spo2_hist']),
            'Time': range(len(st.session_state.data['spo2_hist']))
        })
        st.line_chart(spo2_df.set_index('Time')['SpO₂ (%)'])

with tab4:
    if st.session_state.data['risk_hist']:
        risk_df = pd.DataFrame({
            'Risk Probability': list(st.session_state.data['risk_hist']),
            'Time': range(len(st.session_state.data['risk_hist']))
        })
        st.line_chart(risk_df.set_index('Time')['Risk Probability'])

# Recent alerts history
if st.session_state.data['alerts_hist']:
    st.subheader("Recent Alerts History")
    recent_alerts = list(st.session_state.data['alerts_hist'])[-10:]  # Last 10 alerts
    
    for alert_entry in reversed(recent_alerts):
        if alert_entry['alerts']:
            patient_name = alert_entry.get('patient_name', 'Unknown')
            risk_pattern = alert_entry.get('risk_pattern', 'Unknown')
            timestamp = alert_entry['timestamp'].strftime('%H:%M:%S')
            alerts_text = ', '.join(alert_entry['alerts'])
            
            # Color code based on risk pattern
            if risk_pattern == "Normal":
                color_icon = "🟢"
            elif risk_pattern == "Moderate":
                color_icon = "🟡"
            elif risk_pattern == "High":
                color_icon = "🔴"
            else:
                color_icon = "⚪"
            
            st.warning(f"{color_icon} **{patient_name}** ({risk_pattern}) - {timestamp}: {alerts_text}")
        else:
            # Show patient switch even without alerts
            patient_name = alert_entry.get('patient_name', 'Unknown')
            risk_pattern = alert_entry.get('risk_pattern', 'Unknown')
            timestamp = alert_entry['timestamp'].strftime('%H:%M:%S')
            
            if risk_pattern == "Normal":
                color_icon = "🟢"
            elif risk_pattern == "Moderate":
                color_icon = "🟡"
            elif risk_pattern == "High":
                color_icon = "🔴"
            else:
                color_icon = "⚪"
            
            st.info(f"{color_icon} **{patient_name}** ({risk_pattern}) - {timestamp}: No alerts")

# Auto-refresh functionality
if auto_refresh:
    time.sleep(refresh_interval)
    st.rerun()

# Manual refresh button
if st.button("🔄 Refresh Now"):
    st.rerun()

# Footer
st.markdown("---")
st.markdown("**Note:** This is a simulation for demonstration purposes. In a real implementation, data would come from actual medical devices.")
