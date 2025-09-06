# 🫀 Real-time Cardiac Risk Monitor

A Streamlit dashboard for live vitals monitoring with anomaly detection and Hugging Face risk prediction.

## Features

- **Live Vitals Simulation**: Heart rate, blood pressure, and SpO₂ monitoring
- **Anomaly Detection**: Threshold-based alerts for critical values
- **Risk Prediction**: Integration with Hugging Face model for cardiac risk assessment
- **Real-time Charts**: Live updating charts for all vital signs
- **Alert System**: Visual alerts for abnormal readings

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the application:
```bash
streamlit run app.py
```

## Usage

1. The dashboard will open in your browser (usually at `http://localhost:8501`)
2. Enable auto-refresh in the sidebar for continuous monitoring
3. Adjust refresh interval as needed
4. View live charts in the different tabs
5. Monitor alerts and risk predictions in real-time

## Model Integration

The app expects a Hugging Face model file named `advanced_heart_risk_model_v4.pkl` in the same directory. If not found, it will use mock predictions for demonstration.


## Controls

- **Auto-refresh**: Toggle continuous data updates
- **Refresh Interval**: Set update frequency (1-10 seconds)
- **Manual Refresh**: Update data on demand

## Alerts

The system monitors for:
- **Bradycardia**: Heart rate < 50 bpm
- **Tachycardia**: Heart rate > 120 bpm
- **Hypotension**: Systolic BP < 90 or Diastolic BP < 60
- **Hypertension**: Systolic BP > 140 or Diastolic BP > 90
- **Hypoxemia**: SpO₂ < 92%

## Risk Categories

- **Low**: < 20% risk
- **Moderate**: 20-45% risk
- **High**: 45-70% risk
- **Critical**: > 70% risk
