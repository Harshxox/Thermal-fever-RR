import pytest
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from status_flagger import evaluate_vitals_status

def test_temp_boundaries():
    # Exactly 34.9 C -> Hypothermia (critical)
    res_hypo = evaluate_vitals_status(34.9)
    assert res_hypo["temp_category"] == "Hypothermia"
    assert res_hypo["temp_flag"] == "critical"

    # Exactly 35.0 C -> Normal
    res_norm = evaluate_vitals_status(35.0)
    assert res_norm["temp_category"] == "Normal Temperature"
    assert res_norm["temp_flag"] == "normal"

    # Exactly 37.4 C -> Normal
    res_374 = evaluate_vitals_status(37.4)
    assert res_374["temp_category"] == "Normal Temperature"

    # Exactly 37.5 C -> Low-Grade Fever (warning)
    res_375 = evaluate_vitals_status(37.5)
    assert res_375["temp_category"] == "Low-Grade Fever"
    assert res_375["temp_flag"] == "warning"

    # Exactly 38.0 C -> Low-Grade Fever
    res_380 = evaluate_vitals_status(38.0)
    assert res_380["temp_category"] == "Low-Grade Fever"

    # Exactly 38.1 C -> Moderate Fever
    res_381 = evaluate_vitals_status(38.1)
    assert res_381["temp_category"] == "Moderate Fever"

    # Exactly 39.0 C -> Moderate Fever
    res_390 = evaluate_vitals_status(39.0)
    assert res_390["temp_category"] == "Moderate Fever"

    # Exactly 39.1 C -> High Fever (critical)
    res_high = evaluate_vitals_status(39.1)
    assert res_high["temp_category"] == "High Fever"
    assert res_high["temp_flag"] == "critical"

def test_rr_boundaries():
    # Exactly 11.9 bpm -> Bradypnea
    res_brady = evaluate_vitals_status(36.6, 11.9)
    assert "Bradypnea" in res_brady["rr_category"]
    assert res_brady["rr_flag"] == "warning"

    # Exactly 12.0 bpm -> Normal
    res_norm12 = evaluate_vitals_status(36.6, 12.0)
    assert "Normal Respiration" in res_norm12["rr_category"]
    assert res_norm12["rr_flag"] == "normal"

    # Exactly 20.0 bpm -> Normal
    res_norm20 = evaluate_vitals_status(36.6, 20.0)
    assert "Normal Respiration" in res_norm20["rr_category"]
    assert res_norm20["rr_flag"] == "normal"

    # Exactly 20.1 bpm -> Tachypnea
    res_tachy = evaluate_vitals_status(36.6, 20.1)
    assert "Tachypnea" in res_tachy["rr_category"]
    assert res_tachy["rr_flag"] == "warning"
