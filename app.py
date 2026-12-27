from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="HousePrice ML — House Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Styling: White background, soft lavender & purple accents, Inter typography
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #1E1B4B;
        }
        .stApp {
            background-color: #FFFFFF;
        }
        .block-container {
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background-color: #FAF9FF;
            border-right: 1px solid #EDE9FE;
        }
        .brand-wrap {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            padding: 0.5rem 0.25rem 1.25rem 0.25rem;
            border-bottom: 1px solid #EDE9FE;
            margin-bottom: 1rem;
        }
        .brand-icon {
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background: #7C3AED;
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.1rem;
            font-weight: 700;
        }
        .brand-text {
            font-size: 1.05rem;
            font-weight: 700;
            color: #1E1B4B;
            letter-spacing: -0.01em;
        }

        /* Sidebar radio styled as clean nav items */
        div[data-testid="stSidebar"] div[role="radiogroup"] label {
            border-radius: 10px;
            padding: 0.55rem 0.75rem;
            margin-bottom: 0.25rem;
            transition: background-color 0.15s ease;
        }
        div[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            background-color: #EDE9FE;
            color: #5B21B6;
            font-weight: 600;
        }
        div[data-testid="stSidebar"] div[role="radiogroup"] label p {
            font-size: 0.94rem;
            color: #3730A3;
        }

        /* Header */
        .page-title {
            font-size: 2rem;
            font-weight: 800;
            color: #1E1B4B;
            letter-spacing: -0.02em;
            margin: 0 0 0.35rem 0;
        }
        .page-subtitle {
            font-size: 0.98rem;
            color: #64748B;
            margin: 0 0 1.75rem 0;
        }
        .section-title {
            font-size: 1.1rem;
            font-weight: 700;
            color: #1E1B4B;
            margin: 1.25rem 0 0.75rem 0;
        }

        /* Cards */
        .ui-card {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            margin-bottom: 1rem;
        }
        .pred-card {
            background: #FFFFFF;
            border: 1px solid #DDD6FE;
            border-top: 4px solid #7C3AED;
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 2px 6px rgba(124, 58, 237, 0.06);
        }
        .pred-card-lr {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-top: 4px solid #A78BFA;
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }
        .pred-label {
            font-size: 0.82rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #6D28D9;
            margin-bottom: 0.35rem;
        }
        .pred-value {
            font-size: 2rem;
            font-weight: 800;
            color: #1E1B4B;
            line-height: 1.15;
            margin: 0;
        }
        .pred-note {
            font-size: 0.84rem;
            color: #64748B;
            margin-top: 0.35rem;
        }

        .metric-card {
            background: #FAF9FF;
            border: 1px solid #EDE9FE;
            border-radius: 12px;
            padding: 0.95rem 1rem;
            text-align: center;
        }
        .metric-title {
            font-size: 0.76rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 0.25rem;
        }
        .metric-num {
            font-size: 1.2rem;
            font-weight: 700;
            color: #4C1D95;
        }

        /* Primary button */
        div.stButton > button[kind="primary"] {
            background-color: #7C3AED;
            border: 1px solid #7C3AED;
            color: #FFFFFF;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.55rem 1.25rem;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #6D28D9;
            border-color: #6D28D9;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Load existing model bundle (logic preserved)
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = BASE_DIR / "house_price_bundle.joblib"


@st.cache_resource
def load_bundle():
    return joblib.load(BUNDLE_PATH)


if not BUNDLE_PATH.exists():
    st.error("Missing `house_price_bundle.joblib` in the app root folder.")
    st.stop()

bundle = load_bundle()
rf_model = bundle["rf_model"]
lr_model = bundle["lr_model"]
features = list(bundle["features"])
val_prices = np.asarray(bundle["val_prices"], dtype=float)
metrics = bundle.get("metrics", {})


def fmt_usd(val: float) -> str:
    return f"${val:,.0f}"


def fmt_metric(val) -> str:
    if val is None:
        return "—"
    if isinstance(val, (int, float, np.number)):
        return f"{val:,.3f}" if abs(float(val)) < 10 else f"{float(val):,.0f}"
    return str(val)


def extract_model_metrics(metrics_dict: dict):
    """Read existing RMSE and R² metrics directly from the saved bundle."""
    primary_rmse = primary_r2 = baseline_rmse = baseline_r2 = None

    if not isinstance(metrics_dict, dict):
        return primary_rmse, primary_r2, baseline_rmse, baseline_r2

    for k, v in metrics_dict.items():
        kl = str(k).lower()
        if isinstance(v, dict):
            sub = {str(sk).lower(): sv for sk, sv in v.items()}
            rmse_val = next((sv for sk, sv in sub.items() if "rmse" in sk), None)
            r2_val = next((sv for sk, sv in sub.items() if "r2" in sk or "r²" in sk), None)
            if "rf" in kl or "random" in kl:
                primary_rmse = primary_rmse if primary_rmse is not None else rmse_val
                primary_r2 = primary_r2 if primary_r2 is not None else r2_val
            elif "lr" in kl or "linear" in kl:
                baseline_rmse = baseline_rmse if baseline_rmse is not None else rmse_val
                baseline_r2 = baseline_r2 if baseline_r2 is not None else r2_val
        else:
            if ("rf" in kl or "random" in kl) and "rmse" in kl:
                primary_rmse = v
            elif ("rf" in kl or "random" in kl) and ("r2" in kl or "r²" in kl):
                primary_r2 = v
            elif ("lr" in kl or "linear" in kl) and "rmse" in kl:
                baseline_rmse = v
            elif ("lr" in kl or "linear" in kl) and ("r2" in kl or "r²" in kl):
                baseline_r2 = v

    return primary_rmse, primary_r2, baseline_rmse, baseline_r2


def default_for(feat: str) -> float:
    defaults = {
        "GrLivArea": 1750.0,
        "TotalBsmtSF": 900.0,
        "1stFlrSF": 1100.0,
        "BedroomAbvGr": 3.0,
        "FullBath": 2.0,
        "HalfBath": 1.0,
    }
    if feat in defaults:
        return defaults[feat]
    name = feat.lower()
    if "bath" in name:
        return 2.0
    if "bed" in name or "room" in name:
        return 3.0
    if "area" in name or "sf" in name:
        return 1000.0
    return 0.0


def step_for(feat: str) -> float:
    name = feat.lower()
    if any(k in name for k in ("bath", "bed", "room", "yr", "year", "car", "qual", "cond")):
        return 1.0
    return 50.0


def label_for(feat: str) -> str:
    labels = {
        "GrLivArea": "GrLivArea (Above-Ground Living Area, sq ft)",
        "TotalBsmtSF": "TotalBsmtSF (Total Basement Area, sq ft)",
        "1stFlrSF": "1stFlrSF (First Floor Area, sq ft)",
        "BedroomAbvGr": "BedroomAbvGr (Bedrooms Above Ground)",
        "FullBath": "FullBath (Full Bathrooms)",
        "HalfBath": "HalfBath (Half Bathrooms)",
    }
    return labels.get(feat, feat)


if "history" not in st.session_state:
    st.session_state.history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

# -----------------------------------------------------------------------------
# Sidebar Navigation
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-wrap">
            <div class="brand-icon">🏠</div>
            <div class="brand-text">HousePrice ML</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        options=["🏠  Home", "📊  Analytics", "🕒  Prediction History", "ℹ️  About"],
        label_visibility="collapsed",
    )

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
    st.caption("Bundle loaded from `house_price_bundle.joblib`. Values displayed in USD.")

# -----------------------------------------------------------------------------
# Shared Analytics Charts Function (preserves existing calculations)
# -----------------------------------------------------------------------------
def render_analytics_charts(highlight_price=None):
    col_g1, col_g2 = st.columns([1.15, 1.0], gap="large")

    with col_g1:
        st.markdown('<div class="section-title">Validation Price Distribution</div>', unsafe_allow_html=True)
        if val_prices.size > 0:
            fig_dist = px.histogram(
                x=val_prices,
                nbins=32,
                labels={"x": "Sale Price (USD)", "y": "Count"},
                color_discrete_sequence=["#7C3AED"],
            )
            if highlight_price is not None:
                fig_dist.add_vline(
                    x=highlight_price,
                    line_width=2.5,
                    line_dash="dash",
                    line_color="#1E1B4B",
                    annotation_text=f"Estimate ({fmt_usd(highlight_price)})",
                    annotation_position="top right",
                )
            fig_dist.update_layout(
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                height=360,
                margin=dict(l=16, r=16, t=24, b=24),
                xaxis=dict(gridcolor="#F1F5F9", title="Sale Price (USD)"),
                yaxis=dict(gridcolor="#F1F5F9", title="Number of Homes"),
                bargap=0.06,
            )
            st.plotly_chart(fig_dist, use_container_width=True)
        else:
            st.info("No validation prices available in the bundle.")

    with col_g2:
        st.markdown('<div class="section-title">Feature Importance</div>', unsafe_allow_html=True)
        if hasattr(rf_model, "feature_importances_") and len(rf_model.feature_importances_) == len(features):
            imp_df = pd.DataFrame(
                {"Feature": features, "Importance": rf_model.feature_importances_}
            ).sort_values("Importance", ascending=True)
            fig_imp = px.bar(
                imp_df,
                x="Importance",
                y="Feature",
                orientation="h",
                text=imp_df["Importance"].map(lambda x: f"{x:.3f}"),
                color="Importance",
                color_continuous_scale=["#DDD6FE", "#7C3AED", "#4C1D95"],
            )
            fig_imp.update_traces(textposition="outside", cliponaxis=False)
            fig_imp.update_layout(
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                height=360,
                margin=dict(l=16, r=32, t=24, b=24),
                coloraxis_showscale=False,
                xaxis=dict(gridcolor="#F1F5F9", title="Importance"),
                yaxis=dict(title=""),
            )
            st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.info("Feature importances are not available for this model.")


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown('<h1 class="page-title">House Price Prediction</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="page-subtitle">Enter the details of a property and get an estimated price using Machine Learning.</p>',
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Page 1: Home
# -----------------------------------------------------------------------------
if page.startswith("🏠"):
    st.markdown('<div class="section-title">Property Input</div>', unsafe_allow_html=True)

    with st.form("property_form", clear_on_submit=False):
        input_values = {}
        left_col, right_col = st.columns(2, gap="large")

        for idx, feat in enumerate(features):
            target_col = left_col if idx % 2 == 0 else right_col
            with target_col:
                input_values[feat] = st.number_input(
                    label_for(feat),
                    min_value=0.0,
                    value=float(default_for(feat)),
                    step=float(step_for(feat)),
                    key=f"input_{feat}",
                )

        submitted = st.form_submit_button("Predict House Price", type="primary", use_container_width=False)

    if submitted:
        x_df = pd.DataFrame([input_values], columns=features)
        primary_pred = float(rf_model.predict(x_df)[0])
        baseline_pred = float(lr_model.predict(x_df)[0])

        st.session_state.last_prediction = {
            "primary_pred": primary_pred,
            "baseline_pred": baseline_pred,
            "inputs": dict(input_values),
        }

        record = {
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            **input_values,
            "Primary Estimate (USD)": round(primary_pred, 2),
            "Baseline Estimate (USD)": round(baseline_pred, 2),
        }
        st.session_state.history.insert(0, record)

    # Prediction Result Section
    st.markdown('<div class="section-title">Prediction Result</div>', unsafe_allow_html=True)

    if st.session_state.last_prediction is not None:
        primary_pred = st.session_state.last_prediction["primary_pred"]
        baseline_pred = st.session_state.last_prediction["baseline_pred"]

        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown(
                f"""
                <div class="pred-card">
                    <div class="pred-label">Estimated Price (Primary)</div>
                    <p class="pred-value">{fmt_usd(primary_pred)}</p>
                    <div class="pred-note">Primary model estimate (USD)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="pred-card-lr">
                    <div class="pred-label">Estimated Price (Baseline)</div>
                    <p class="pred-value">{fmt_usd(baseline_pred)}</p>
                    <div class="pred-note">Reference model estimate (USD)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("Enter property details above and click **Predict House Price** to generate an estimate.")

    # Model Evaluation Metrics
    primary_rmse, primary_r2, baseline_rmse, baseline_r2 = extract_model_metrics(metrics)
    st.markdown('<div class="section-title">Model Evaluation Metrics</div>', unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4, gap="medium")
    metric_cards = [
        ("Primary RMSE", fmt_metric(primary_rmse)),
        ("Primary R²", fmt_metric(primary_r2)),
        ("Baseline RMSE", fmt_metric(baseline_rmse)),
        ("Baseline R²", fmt_metric(baseline_r2)),
    ]
    for col, (label, val) in zip((m1, m2, m3, m4), metric_cards):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">{label}</div>
                    <div class="metric-num">{val}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")
    highlight = st.session_state.last_prediction["primary_pred"] if st.session_state.last_prediction else None
    render_analytics_charts(highlight_price=highlight)

# -----------------------------------------------------------------------------
# Page 2: Analytics
# -----------------------------------------------------------------------------
elif page.startswith("📊"):
    highlight = st.session_state.last_prediction["primary_pred"] if st.session_state.last_prediction else None
    render_analytics_charts(highlight_price=highlight)

# -----------------------------------------------------------------------------
# Page 3: Prediction History
# -----------------------------------------------------------------------------
elif page.startswith("🕒"):
    st.markdown('<div class="section-title">Prediction History</div>', unsafe_allow_html=True)
    if st.session_state.history:
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True, hide_index=True)
        if st.button("Clear History"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("No predictions made yet in this session. Head to **Home** and run a prediction to see it logged here.")

# -----------------------------------------------------------------------------
# Page 4: About
# -----------------------------------------------------------------------------
else:
    st.markdown(
        """
        <div class="ui-card">
            <h3 style="margin-top:0; color:#1E1B4B;">About HousePrice ML</h3>
            <p style="color:#475569; line-height:1.6;">
                This dashboard connects directly to your saved <code>house_price_bundle.joblib</code> file to generate
                property price estimates in USD alongside evaluation metrics and validation analytics without altering
                the underlying bundle or calculations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-title">Loaded Property Features</div>', unsafe_allow_html=True)
    st.write(", ".join(f"`{f}`" for f in features))