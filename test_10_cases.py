#!/usr/bin/env python3
"""Run 10 heart disease prediction test cases against the saved RF model."""

from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "heart-disease-prediction" / "model"
RF_MODEL_PATH = MODEL_DIR / "random_forest_model.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"

FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

TEST_CASES = [
    {
        "label": "High Risk",
        "expected": 1,
        "patient": [63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1],
        "reason": (
            "Older male, asymptomatic chest pain, high BP, high cholesterol, "
            "high fasting blood sugar, significant ST depression"
        ),
    },
    {
        "label": "Low Risk",
        "expected": 0,
        "patient": [29, 0, 1, 105, 165, 0, 0, 185, 0, 0.0, 2, 0, 2],
        "reason": (
            "Young female, atypical angina, low BP, low cholesterol, "
            "high max heart rate, no ST depression, no angina"
        ),
    },
    {
        "label": "High Risk",
        "expected": 1,
        "patient": [57, 1, 0, 150, 276, 0, 2, 112, 1, 0.6, 2, 1, 1],
        "reason": (
            "Male, typical angina, high BP, high cholesterol, LV hypertrophy, "
            "exercise induced angina, reduced max heart rate, vessel blockage"
        ),
    },
    {
        "label": "Low Risk",
        "expected": 0,
        "patient": [45, 0, 2, 112, 190, 0, 0, 170, 0, 0.0, 2, 0, 2],
        "reason": (
            "Female, non-anginal chest pain, normal BP, normal cholesterol, "
            "good max heart rate, no ST changes, no vessel issues"
        ),
    },
    {
        "label": "High Risk",
        "expected": 1,
        "patient": [71, 1, 3, 160, 302, 1, 1, 108, 1, 3.1, 1, 2, 3],
        "reason": (
            "Elderly male, asymptomatic chest pain, very high BP, very high cholesterol, "
            "diabetic, ST abnormality, exercise angina, severe ST depression, "
            "multiple vessel blockages, thalassemia"
        ),
    },
    {
        "label": "Low Risk",
        "expected": 0,
        "patient": [32, 1, 1, 108, 170, 0, 0, 190, 0, 0.0, 2, 0, 2],
        "reason": (
            "Young male, atypical angina, very low BP, low cholesterol, "
            "very high max heart rate (athletic), no exercise issues"
        ),
    },
    {
        "label": "High Risk",
        "expected": 1,
        "patient": [54, 0, 3, 135, 273, 0, 2, 125, 1, 1.8, 1, 1, 2],
        "reason": (
            "Female but with asymptomatic chest pain, elevated BP, high cholesterol, "
            "LV hypertrophy, exercise angina, ST depression, vessel blockage"
        ),
    },
    {
        "label": "Low Risk",
        "expected": 0,
        "patient": [58, 0, 2, 120, 215, 0, 0, 160, 0, 0.2, 2, 0, 2],
        "reason": (
            "Older female, non-anginal pain, normal BP, borderline cholesterol but acceptable, "
            "good heart rate, minimal ST change, clean vessels"
        ),
    },
    {
        "label": "High Risk",
        "expected": 1,
        "patient": [52, 1, 3, 138, 223, 0, 0, 169, 0, 0.0, 2, 4, 2],
        "reason": (
            "Male, asymptomatic chest pain, multiple major vessel blockages (ca=4) "
            "which is the strongest predictor of heart disease in UCI dataset"
        ),
    },
    {
        "label": "Low Risk",
        "expected": 0,
        "patient": [38, 0, 1, 110, 175, 0, 0, 178, 0, 0.0, 2, 0, 2],
        "reason": (
            "Young female, atypical angina, normal everything, excellent max heart rate, "
            "zero risk markers"
        ),
    },
]


def load_model_and_scaler():
    if not RF_MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model file: {RF_MODEL_PATH}")
    if not SCALER_PATH.exists():
        raise FileNotFoundError(f"Missing scaler file: {SCALER_PATH}")
    model = joblib.load(RF_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def format_profile(values):
    return ", ".join(f"{name}={value}" for name, value in zip(FEATURE_COLUMNS, values))


def main():
    model, scaler = load_model_and_scaler()

    print("=" * 56)
    print("HEART DISEASE MODEL TEST SUITE")
    print("=" * 56)

    total_cases = len(TEST_CASES)
    passed_cases = 0
    failed_cases = 0
    high_risk_correct = 0
    low_risk_correct = 0
    tp = tn = fp = fn = 0

    for idx, case in enumerate(TEST_CASES, start=1):
        values = case["patient"]
        expected = int(case["expected"])
        label = case["label"]
        reason = case["reason"]

        profile_df = pd.DataFrame([values], columns=FEATURE_COLUMNS)
        scaled = scaler.transform(profile_df)
        proba = float(model.predict_proba(scaled)[0][1])
        predicted = int(proba >= 0.5)
        confidence = proba if predicted == 1 else 1.0 - proba
        is_pass = predicted == expected

        expected_label = "High Risk (1)" if expected == 1 else "Low Risk (0)"
        predicted_label = "High Risk (1)" if predicted == 1 else "Low Risk (0)"
        result_text = "✅ PASS" if is_pass else "❌ FAIL"

        print("-" * 47)
        print(f"CASE {idx} — {label}")
        print("-" * 47)
        print(f"Patient Profile: {format_profile(values)}")
        print(f"Reason: {reason}")
        print(f"Expected:   {expected_label}")
        print(f"Predicted:  {predicted_label}")
        print(f"Confidence: {confidence * 100:.1f}%")
        print(f"Result:     {result_text}")
        print()

        if predicted == 1 and expected == 1:
            tp += 1
        elif predicted == 0 and expected == 0:
            tn += 1
        elif predicted == 1 and expected == 0:
            fp += 1
        elif predicted == 0 and expected == 1:
            fn += 1

        if is_pass:
            passed_cases += 1
            if expected == 1:
                high_risk_correct += 1
            else:
                low_risk_correct += 1
        else:
            failed_cases += 1

    accuracy = (passed_cases / total_cases) * 100 if total_cases else 0.0

    print("=" * 56)
    print("FINAL TEST REPORT")
    print("=" * 56)
    print(f"Total Cases  : {total_cases}")
    print(f"Passed       : {passed_cases}")
    print(f"Failed       : {failed_cases}")
    print(f"Accuracy     : {accuracy:.1f}%")
    print("-" * 56)
    print(f"High Risk Cases : {high_risk_correct}/5 correct")
    print(f"Low Risk Cases  : {low_risk_correct}/5 correct")
    print("-" * 56)
    print("                  PREDICTED")
    print("                  Pos    Neg")
    print(f"ACTUAL  Pos  [ {tp:>2}  |  {fn:>2} ]")
    print(f"        Neg  [ {fp:>2}  |  {tn:>2} ]")

    if failed_cases == 0:
        print("\n✅ SYSTEM VERIFIED — All 10 test cases passed successfully!")
    else:
        print(f"\n⚠️ WARNING — {failed_cases} case(s) failed. Review model training.")


if __name__ == "__main__":
    main()