from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


BASE = Path(__file__).resolve().parent
RF_MODEL_PATH = BASE / "model" / "random_forest_model.pkl"
LR_MODEL_PATH = BASE / "model" / "logistic_regression_model.pkl"
BEST_MODEL_PATH = BASE / "model" / "best_model.pkl"
SCALER_PATH = BASE / "model" / "scaler.pkl"
THRESH_PATH = BASE / "model" / "thresholds.pkl"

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


def inject_css():
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(160deg, #0a0a1a 0%, #111828 45%, #1a1a2e 100%);
            color: #f4f7fb;
            font-family: 'Segoe UI', 'Inter', sans-serif;
        }

        html, body, [class*="css"] {
            font-family: 'Segoe UI', 'Inter', sans-serif !important;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #08101f 0%, #101a33 100%);
            color: #ffffff;
        }

        [data-testid="stSidebar"] * {
            color: #ffffff !important;
        }

        .stats-banner {
            background: linear-gradient(90deg, #8b0f1a 0%, #c1121f 50%, #8b0f1a 100%);
            color: #ffffff;
            padding: 0.55rem 1rem;
            border-radius: 14px;
            border: 1px solid rgba(255,255,255,0.18);
            box-shadow: 0 0 18px rgba(255, 52, 52, 0.35);
            text-align: center;
            font-weight: 700;
            letter-spacing: 0.2px;
            margin-bottom: 1rem;
        }

        .hero-card {
            background: linear-gradient(135deg, rgba(26, 33, 64, 0.9), rgba(9, 14, 27, 0.95));
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 22px;
            padding: 1.2rem 1.4rem;
            box-shadow: 0 18px 44px rgba(0,0,0,0.35);
            margin-bottom: 1rem;
        }

        .hero-title {
            font-size: 2.2rem;
            font-weight: 800;
            margin: 0;
            background: linear-gradient(90deg, #ff6b6b, #7dd3fc, #f87171);
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
            text-shadow: 0 0 20px rgba(255, 107, 107, 0.28);
            animation: pulseGlow 3s ease-in-out infinite;
        }

        .hero-subtitle {
            color: #c8d4f0;
            margin-top: 0.35rem;
            font-size: 1.02rem;
        }

        .glow-card {
            background: rgba(10, 16, 32, 0.88);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 20px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 14px 32px rgba(0,0,0,0.28);
            margin-bottom: 1rem;
        }

        .result-box {
            border-radius: 18px;
            padding: 1rem 1.15rem;
            font-size: 1.08rem;
            font-weight: 800;
            text-align: center;
            margin: 0.75rem 0 1rem 0;
            border: 1px solid rgba(255,255,255,0.12);
        }

        .result-high {
            color: #ffe7ea;
            background: linear-gradient(135deg, rgba(122, 14, 14, 0.95), rgba(57, 7, 7, 0.92));
            box-shadow: 0 0 20px rgba(255, 69, 69, 0.55), inset 0 0 12px rgba(255,255,255,0.05);
        }

        .result-low {
            color: #e9fff0;
            background: linear-gradient(135deg, rgba(11, 91, 61, 0.95), rgba(8, 43, 29, 0.92));
            box-shadow: 0 0 20px rgba(51, 214, 122, 0.42), inset 0 0 12px rgba(255,255,255,0.05);
        }

        .section-title {
            color: #f4f7fb;
            font-size: 1.15rem;
            font-weight: 800;
            margin: 0 0 0.7rem 0;
            letter-spacing: 0.2px;
        }

        .indicator-chip {
            display: inline-block;
            padding: 0.35rem 0.7rem;
            border-radius: 999px;
            margin: 0.18rem 0.35rem 0.18rem 0;
            font-size: 0.92rem;
            font-weight: 700;
        }

        .chip-red { background: rgba(255, 76, 76, 0.18); color: #ffb4b4; border: 1px solid rgba(255, 76, 76, 0.35); }
        .chip-yellow { background: rgba(255, 211, 77, 0.15); color: #ffe59a; border: 1px solid rgba(255, 211, 77, 0.32); }
        .chip-green { background: rgba(56, 201, 123, 0.16); color: #b4f1cf; border: 1px solid rgba(56, 201, 123, 0.3); }

        @keyframes pulseGlow {
            0%, 100% { filter: drop-shadow(0 0 0 rgba(255, 90, 90, 0.2)); }
            50% { filter: drop-shadow(0 0 18px rgba(255, 90, 90, 0.45)); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def status_label(value):
    return "High Risk (1)" if int(value) == 1 else "Low Risk (0)"


def build_gauge(probability):
    risk_pct = float(max(0.0, min(100.0, probability * 100.0)))
    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_pct,
            number={"suffix": "%", "font": {"size": 38, "color": "#f4f7fb"}},
            title={"text": "Risk Meter", "font": {"size": 22, "color": "#f4f7fb"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#cbd5e1"},
                "bar": {"color": "#f43f5e", "thickness": 0.28},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 2,
                "bordercolor": "#334155",
                "steps": [
                    {"range": [0, 40], "color": "rgba(34, 197, 94, 0.28)"},
                    {"range": [40, 60], "color": "rgba(250, 204, 21, 0.32)"},
                    {"range": [60, 100], "color": "rgba(239, 68, 68, 0.35)"},
                ],
                "threshold": {"line": {"color": "#ffffff", "width": 4}, "value": risk_pct},
            },
        )
    )
    gauge.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Segoe UI, Inter, sans-serif", "color": "#f4f7fb"},
        margin={"l": 20, "r": 20, "t": 65, "b": 20},
        height=320,
    )
    return gauge


def build_feature_importance_chart(model, feature_values):
    importances = np.array(model.feature_importances_)
    order = np.argsort(importances)[::-1][:5]
    top_features = [FEATURE_COLUMNS[i] for i in order]
    top_importances = importances[order]
    top_values = [feature_values[i] for i in order]

    fig = go.Figure(
        go.Bar(
            x=top_importances[::-1],
            y=top_features[::-1],
            orientation="h",
            text=[f"{v:.3f}" for v in top_importances[::-1]],
            textposition="outside",
            marker={
                "color": top_importances[::-1],
                "colorscale": [[0.0, "#60a5fa"], [0.5, "#fb7185"], [1.0, "#f97316"]],
                "line": {"color": "rgba(255,255,255,0.15)", "width": 1},
            },
            hovertemplate="%{y}: importance=%{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title={"text": "Top 5 Feature Importances (Random Forest)", "font": {"color": "#f4f7fb", "size": 20}},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Segoe UI, Inter, sans-serif", "color": "#f4f7fb"},
        margin={"l": 12, "r": 12, "t": 55, "b": 20},
        height=360,
        xaxis={"title": "Importance", "gridcolor": "rgba(255,255,255,0.08)", "zerolinecolor": "rgba(255,255,255,0.08)"},
        yaxis={"title": "", "gridcolor": "rgba(255,255,255,0.03)"},
    )
    return fig, list(zip(top_features, top_importances, top_values))


def build_breakdown(values):
    dangerous = []
    borderline = []
    healthy = []

    trestbps = values[FEATURE_COLUMNS.index("trestbps")]
    chol = values[FEATURE_COLUMNS.index("chol")]
    thalach = values[FEATURE_COLUMNS.index("thalach")]
    oldpeak = values[FEATURE_COLUMNS.index("oldpeak")]
    ca = values[FEATURE_COLUMNS.index("ca")]

    if trestbps > 140:
        dangerous.append(f"trestbps {trestbps} > 140")
    elif 120 <= trestbps <= 140:
        borderline.append(f"trestbps {trestbps} in 120-140")
    else:
        healthy.append(f"trestbps {trestbps}")

    if chol > 240:
        dangerous.append(f"chol {chol} > 240")
    elif 200 <= chol <= 240:
        borderline.append(f"chol {chol} in 200-240")
    else:
        healthy.append(f"chol {chol}")

    if thalach < 120:
        dangerous.append(f"thalach {thalach} < 120")
    else:
        healthy.append(f"thalach {thalach}")

    if oldpeak > 2.0:
        dangerous.append(f"oldpeak {oldpeak} > 2.0")
    else:
        healthy.append(f"oldpeak {oldpeak}")

    if ca >= 2:
        dangerous.append(f"ca {ca} >= 2")
    else:
        healthy.append(f"ca {ca}")

    return dangerous, borderline, healthy


def load_artifacts():
    missing = []
    if not SCALER_PATH.exists():
        missing.append(str(SCALER_PATH))
    if not RF_MODEL_PATH.exists():
        missing.append(str(RF_MODEL_PATH))
    if not LR_MODEL_PATH.exists():
        missing.append(str(LR_MODEL_PATH))
    if not BEST_MODEL_PATH.exists():
        missing.append(str(BEST_MODEL_PATH))
    if missing:
        return None, None, None, None, missing
    rf_model = joblib.load(RF_MODEL_PATH)
    lr_model = joblib.load(LR_MODEL_PATH)
    best_model = joblib.load(BEST_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return rf_model, lr_model, best_model, scaler, None


def load_artifacts():
    missing = []
    if not SCALER_PATH.exists():
        missing.append(str(SCALER_PATH))
    if not RF_MODEL_PATH.exists():
        missing.append(str(RF_MODEL_PATH))
    if not LR_MODEL_PATH.exists():
        missing.append(str(LR_MODEL_PATH))
    if not BEST_MODEL_PATH.exists():
        missing.append(str(BEST_MODEL_PATH))
    if missing:
        return None, None, None, None, missing
    rf_model = joblib.load(RF_MODEL_PATH)
    lr_model = joblib.load(LR_MODEL_PATH)
    best_model = joblib.load(BEST_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return rf_model, lr_model, best_model, scaler, None


def main():
    st.set_page_config(page_title="Heart Disease Prediction System", page_icon="🫀", layout="wide")
    inject_css()

    st.markdown(
        '<div class="stats-banner">17.9M deaths/year from CVD globally | Early detection saves lives</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">🫀 Heart Disease Prediction System</div>
            <div class="hero-subtitle">Professional clinical screening dashboard for fast risk estimation and decision support.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    rf_model, lr_model, best_model, scaler, missing = load_artifacts()
    if missing is not None:
        st.error("Model or scaler not found. Please run `train_model.py` first.")
        st.write("Missing:", missing)
        return

    # Load recommended thresholds if present
    recommended_threshold = 0.5
    recall85_threshold = 0.5
    if THRESH_PATH.exists():
        try:
            thresh_info = joblib.load(THRESH_PATH)
            recommended_threshold = float(thresh_info.get("recommended_threshold", 0.5))
            recall85_threshold = float(thresh_info.get("threshold_for_recall_0_85", 0.5))
        except Exception:
            pass

    st.sidebar.markdown("## Patient Clinical Data")
    st.sidebar.caption("Enter the measurements below to estimate cardiovascular risk.")

    age = st.sidebar.number_input("age", min_value=1, max_value=120, value=50)
    sex_str = st.sidebar.selectbox("sex", ["Female (0)", "Male (1)"])
    sex = 0 if sex_str.startswith("Female") else 1

    cp_label = st.sidebar.selectbox(
        "cp",
        [
            "0: Typical Angina",
            "1: Atypical Angina",
            "2: Non-anginal Pain",
            "3: Asymptomatic",
        ],
    )
    cp = int(cp_label.split(":")[0])

    trestbps = st.sidebar.number_input("trestbps", min_value=80, max_value=200, value=120)
    chol = st.sidebar.number_input("chol", min_value=100, max_value=600, value=200)

    fbs_label = st.sidebar.selectbox("fbs", ["No (0)", "Yes (1)"])
    fbs = 0 if fbs_label.startswith("No") else 1

    restecg_label = st.sidebar.selectbox(
        "restecg", ["0: Normal", "1: ST-T Abnormality", "2: LV Hypertrophy"]
    )
    restecg = int(restecg_label.split(":")[0])

    thalach = st.sidebar.number_input("thalach", min_value=60, max_value=220, value=150)

    exang_label = st.sidebar.selectbox("exang", ["No (0)", "Yes (1)"])
    exang = 0 if exang_label.startswith("No") else 1

    oldpeak = st.sidebar.number_input("oldpeak", min_value=0.0, max_value=10.0, value=1.0, step=0.1)

    slope_label = st.sidebar.selectbox("slope", ["0: Upsloping", "1: Flat", "2: Downsloping"])
    slope = int(slope_label.split(":")[0])

    ca = st.sidebar.selectbox("ca", [0, 1, 2, 3, 4])

    thal_label = st.sidebar.selectbox(
        "thal",
        ["0: Normal", "1: Fixed Defect", "2: Reversible Defect", "3: Unknown"],
    )
    thal = int(thal_label.split(":")[0])

    # Allow user to select which model to use
    model_choice = st.sidebar.selectbox("Model", ["Best model", "Random Forest", "Logistic Regression"])

    st.sidebar.markdown("---")
    st.sidebar.write("Decision threshold for 'disease' probability")
    threshold = st.sidebar.slider("Threshold", 0.0, 1.0, float(recommended_threshold), 0.01)

    if st.sidebar.button("Predict", use_container_width=True):
        try:
            features = np.array(
                [[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]],
                dtype=float,
            )
            scaled = scaler.transform(features)

            if model_choice == "Random Forest":
                use_model = rf_model
            elif model_choice == "Logistic Regression":
                use_model = lr_model
            else:
                use_model = best_model

            proba = use_model.predict_proba(scaled)[0]
            prob_pos = float(proba[1])
            pred = 1 if prob_pos >= threshold else 0
            risk_pct = prob_pos * 100.0

            result_class = "result-high" if pred == 1 else "result-low"
            result_text = (
                f"⚠️ High Risk: Heart Disease Detected — probability {risk_pct:.1f}% (threshold {threshold:.2f})"
                if pred == 1
                else f"✅ Low Risk: No Heart Disease Detected — probability {risk_pct:.1f}% (threshold {threshold:.2f})"
            )

            st.markdown(f'<div class="result-box {result_class}">{result_text}</div>', unsafe_allow_html=True)

            gauge_col, breakdown_col = st.columns([1.1, 1])
            with gauge_col:
                st.markdown('<div class="glow-card">', unsafe_allow_html=True)
                st.plotly_chart(build_gauge(prob_pos), use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            dangerous, borderline, healthy = build_breakdown(features[0])
            with breakdown_col:
                st.markdown('<div class="glow-card">', unsafe_allow_html=True)
                st.markdown('<div class="section-title">Risk Breakdown</div>', unsafe_allow_html=True)
                st.markdown("<div class='indicator-chip chip-red'>🔴 Dangerous indicators</div>", unsafe_allow_html=True)
                if dangerous:
                    for item in dangerous:
                        st.markdown(f"- {item}")
                else:
                    st.write("- None")

                st.markdown("<div class='indicator-chip chip-yellow'>🟡 Borderline indicators</div>", unsafe_allow_html=True)
                if borderline:
                    for item in borderline:
                        st.markdown(f"- {item}")
                else:
                    st.write("- None")

                st.markdown("<div class='indicator-chip chip-green'>🟢 Healthy indicators</div>", unsafe_allow_html=True)
                if healthy:
                    for item in healthy:
                        st.markdown(f"- {item}")
                else:
                    st.write("- None")
                st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<div class="glow-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Clinical Input Summary</div>', unsafe_allow_html=True)

            data = {
                "feature": FEATURE_COLUMNS,
                "value": [age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal],
            }
            st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)
            st.markdown('</div>', unsafe_allow_html=True)

            importance_chart, top_items = build_feature_importance_chart(rf_model, features[0])
            st.markdown('<div class="glow-card">', unsafe_allow_html=True)
            st.plotly_chart(importance_chart, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<div class="glow-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Top Influential Features</div>', unsafe_allow_html=True)
            for name, importance, value in top_items:
                st.write(f"{name}: importance {importance:.3f} | input value {value}")
            st.markdown('</div>', unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Error during prediction: {e}")


if __name__ == "__main__":
    main()
