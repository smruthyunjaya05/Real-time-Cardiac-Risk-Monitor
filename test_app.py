#!/usr/bin/env python3
"""
Test script for the cardiac risk monitor app
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app import generate_fake_vitals, check_thresholds, predict_risk

def test_vitals_generation():
    """Test vitals generation"""
    print("Testing vitals generation...")
    vitals = generate_fake_vitals()
    print(f"Generated vitals: {vitals}")
    
    # Check if all required keys are present
    required_keys = ['heart_rate', 'systolic_bp', 'diastolic_bp', 'spo2']
    for key in required_keys:
        assert key in vitals, f"Missing key: {key}"
        assert isinstance(vitals[key], int), f"Invalid type for {key}"
    
    print("✅ Vitals generation test passed")

def test_threshold_alerts():
    """Test threshold alert system"""
    print("\nTesting threshold alerts...")
    
    # Test normal vitals
    normal_vitals = {
        "heart_rate": 75,
        "systolic_bp": 120,
        "diastolic_bp": 80,
        "spo2": 98
    }
    alerts = check_thresholds(normal_vitals)
    assert len(alerts) == 0, f"Expected no alerts, got: {alerts}"
    print("✅ Normal vitals test passed")
    
    # Test abnormal vitals
    abnormal_vitals = {
        "heart_rate": 45,  # Bradycardia
        "systolic_bp": 150,  # Hypertension
        "diastolic_bp": 95,  # Hypertension
        "spo2": 88  # Hypoxemia
    }
    alerts = check_thresholds(abnormal_vitals)
    assert len(alerts) > 0, "Expected alerts for abnormal vitals"
    print(f"✅ Abnormal vitals test passed - Alerts: {alerts}")

def test_risk_prediction():
    """Test risk prediction"""
    print("\nTesting risk prediction...")
    
    vitals = generate_fake_vitals()
    prob, category, pred = predict_risk(vitals)
    
    assert 0 <= prob <= 1, f"Invalid probability: {prob}"
    assert category in ["Low", "Moderate", "High", "Critical"], f"Invalid category: {category}"
    assert pred in [0, 1], f"Invalid prediction: {pred}"
    
    print(f"✅ Risk prediction test passed - Prob: {prob:.3f}, Category: {category}")

if __name__ == "__main__":
    print("🧪 Running Cardiac Risk Monitor Tests\n")
    
    try:
        test_vitals_generation()
        test_threshold_alerts()
        test_risk_prediction()
        print("\n🎉 All tests passed!")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        sys.exit(1)
