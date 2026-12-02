import joblib
import pandas as pd
import streamlit as st

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Nirnay AI | Credit Intelligence",
    page_icon="🏦",
    layout="wide",
)

# Labels from the model that should be treated as the "positive" outcome.
# Edit this if your target_classes use different names.
POSITIVE_LABELS = {"1", "approved", "approve",
                   "yes", "y", "eligible", "true", "good"}


def is_positive(label) -> bool:
    s = str(label).strip().lower()
    return s in POSITIVE_LABELS or "approv" in s


# ==================================================
# LOAD MODEL
# ==================================================


@st.cache_resource
def load_model():
    return joblib.load("models/Nirnay_AI_Model.pkl")


try:
    artifacts = load_model()
    model = artifacts["model"]
    scaler = artifacts["scaler"]
    encoder = artifacts["encoder"]
    feature_names = artifacts["feature_names"]
    target_classes = artifacts["target_classes"]
except Exception as e:  # noqa: BLE001
    st.error(
        "Could not load the model file `models/Nirnay_AI_Model.pkl`. "
        "Check that it exists and that your scikit-learn version matches "
        "the one used for training."
    )
    st.exception(e)
    st.stop()


# ==================================================
# THEME  (Navy + Teal fintech palette)
# ==================================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #0B1F3A;
    --navy-soft: #16315A;
    --teal: #0E9F8E;
    --teal-soft: #E6F6F4;
    --bg: #F4F6FA;
    --card: #FFFFFF;
    --border: #E2E8F0;
    --text: #0F172A;
    --text-2: #475569;
    --text-3: #94A3B8;
    --green: #16A34A;
    --green-soft: #E8F7EE;
    --red: #DC2626;
    --red-soft: #FDECEC;
    --amber: #D97706;
}

/* ---------- Global ---------- */
.stApp { background: var(--bg); color: var(--text); }
.stApp, .stApp p, .stApp label, .stApp span, .stApp div, .stApp li, .stApp button, .stApp input {
    font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif;
}
.block-container { max-width: 1200px; padding-top: 1.5rem; padding-bottom: 3rem; }
#MainMenu, footer { visibility: hidden; }

/* Remove the dark default Streamlit header bar so it never covers the nav */
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] {
    display: none !important;
}
[data-testid="stAppViewContainer"] > .main { padding-top: 0 !important; }

h1, h2, h3, h4 { color: var(--navy) !important; font-weight: 700 !important; letter-spacing: -0.01em; }
p, label { color: var(--text-2); }
hr, [data-testid="stDivider"] hr {
    border: none !important;
    height: 1px !important;
    background-color: var(--border) !important;
    margin: 1rem 0 !important;
}

/* ---------- Top bar ---------- */
.brand-wrap { display: flex; align-items: center; gap: 12px; padding: 6px 0; }
.brand-logo {
    width: 40px; height: 40px; border-radius: 10px;
    background: linear-gradient(135deg, var(--navy), var(--teal));
    display: flex; align-items: center; justify-content: center;
    color: #fff; font-weight: 800; font-size: 20px;
}
.brand { font-size: 20px; font-weight: 800; letter-spacing: 1.5px; color: var(--navy); line-height: 1.1; }
.brand-subtitle { font-size: 10.5px; color: var(--text-3); letter-spacing: 2px; font-weight: 600; }

/* ---------- Navigation (pill radio) ---------- */
div[role="radiogroup"] { gap: 8px; justify-content: flex-end; }
div[role="radiogroup"] label {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 8px 20px;
    cursor: pointer;
    transition: all .15s ease;
}
div[role="radiogroup"] label:hover { border-color: var(--teal); }
/* hide the radio dot: any child div that does not hold the label text */
div[role="radiogroup"] label > div:not(:has([data-testid="stMarkdownContainer"])) { display: none !important; }
div[role="radiogroup"] label { align-items: center; justify-content: center; }
div[role="radiogroup"] label p { color: var(--text-2) !important; font-weight: 600; font-size: 14px; margin: 0; }
div[role="radiogroup"] label:has(input:checked) { background: var(--navy); border-color: var(--navy); }
div[role="radiogroup"] label:has(input:checked) p { color: #FFFFFF !important; }

/* ---------- Page header ---------- */
.page-title { font-size: 28px; font-weight: 800; color: var(--navy); margin: 6px 0 4px 0; letter-spacing: -0.02em; }
.page-description { font-size: 14.5px; color: var(--text-2); margin-bottom: 22px; }

/* ---------- Hero ---------- */
.hero {
    background: linear-gradient(135deg, var(--navy) 0%, var(--navy-soft) 60%, #0F5E66 100%);
    border-radius: 16px; padding: 34px 36px; color: #fff; margin-bottom: 22px;
}
.hero h2 { color: #fff !important; font-size: 28px; margin: 0 0 8px 0; }
.hero p { color: #CBD5E1; font-size: 15px; margin: 0; max-width: 680px; line-height: 1.6; }
.hero .tag {
    display: inline-block; background: rgba(14,159,142,.25); color: #7EE3D6;
    border: 1px solid rgba(126,227,214,.35); border-radius: 999px;
    padding: 3px 12px; font-size: 11px; font-weight: 700; letter-spacing: 1.5px; margin-bottom: 14px;
}

/* ---------- Metric cards ---------- */
[data-testid="stMetric"] {
    background: var(--card); border: 1px solid var(--border);
    border-left: 4px solid var(--teal);
    border-radius: 12px; padding: 18px 20px;
    box-shadow: 0 1px 2px rgba(15,23,42,.04);
}
[data-testid="stMetricLabel"] p { color: var(--text-3) !important; font-weight: 600; font-size: 12px !important; text-transform: uppercase; letter-spacing: .8px; }
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * { color: var(--navy) !important; font-weight: 800 !important; }
[data-testid="stMetricValue"] > div {
    font-size: 26px !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    line-height: 1.25 !important;
}

/* ---------- Feature cards ---------- */
.feature-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 22px; height: 100%; box-shadow: 0 1px 2px rgba(15,23,42,.04);
}
.feature-num {
    width: 34px; height: 34px; border-radius: 9px; background: var(--teal-soft); color: var(--teal);
    display: flex; align-items: center; justify-content: center; font-weight: 800; margin-bottom: 12px;
}
.feature-title { font-weight: 700; color: var(--navy); font-size: 15.5px; margin-bottom: 4px; }
.feature-text { font-size: 13.5px; color: var(--text-2); line-height: 1.55; }

/* ---------- Section card (generic) ---------- */
.section-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 22px 26px; margin-bottom: 14px; box-shadow: 0 1px 2px rgba(15,23,42,.04);
}

/* ---------- Form ---------- */
[data-testid="stForm"] {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 14px; padding: 26px 28px;
    box-shadow: 0 1px 2px rgba(15,23,42,.04);
}
[data-testid="stForm"] h3 { font-size: 16px !important; color: var(--navy) !important; }

.stNumberInput input, .stTextInput input {
    background: #FFFFFF !important; border-radius: 8px !important; color: var(--text) !important;
}
.stNumberInput > div > div, .stSelectbox div[data-baseweb="select"] > div {
    border-radius: 8px !important; border-color: var(--border) !important; background: #FFFFFF !important;
}
.stNumberInput > div > div:focus-within, .stSelectbox div[data-baseweb="select"] > div:focus-within {
    border-color: var(--teal) !important; box-shadow: 0 0 0 1px var(--teal) !important;
}

/* ---------- Buttons ---------- */
.stButton button, .stFormSubmitButton button {
    width: 100%;
    background: linear-gradient(135deg, var(--navy), var(--navy-soft));
    color: #FFFFFF; border: none; border-radius: 10px;
    font-weight: 700; padding: 12px 20px; font-size: 15px;
    transition: all .15s ease;
}
.stButton button:hover, .stFormSubmitButton button:hover {
    background: linear-gradient(135deg, var(--teal), #0B8576);
    color: #FFFFFF; transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(14,159,142,.3);
}
.stButton button p, .stFormSubmitButton button p { color: #FFFFFF !important; }

/* ---------- Result ---------- */
.result-card { border-radius: 16px; padding: 28px 30px; margin: 10px 0 18px 0; border: 1px solid; }
.result-card.positive { background: var(--green-soft); border-color: #B7E4C7; }
.result-card.negative { background: var(--red-soft); border-color: #F5B5B5; }
.result-label { font-size: 12px; font-weight: 700; letter-spacing: 1.5px; color: var(--text-2); text-transform: uppercase; }
.result-value { font-size: 36px; font-weight: 800; margin: 6px 0 2px 0; letter-spacing: -0.02em; }
.result-card.positive .result-value { color: var(--green); }
.result-card.negative .result-value { color: var(--red); }
.result-sub { color: var(--text-2); font-size: 14px; }

.prob-row { margin: 10px 0; }
.prob-head { display: flex; justify-content: space-between; font-size: 13px; font-weight: 600; color: var(--text-2); margin-bottom: 5px; }
.prob-track { height: 10px; background: #E8EDF3; border-radius: 999px; overflow: hidden; }
.prob-fill { height: 100%; border-radius: 999px; }

.summary-item { padding: 10px 0; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; }
.summary-item:last-child { border-bottom: none; }
.summary-key { color: var(--text-3); font-size: 13px; font-weight: 600; }
.summary-val { color: var(--navy); font-size: 14px; font-weight: 700; }

/* ---------- Footer ---------- */
.footer { text-align: center; color: var(--text-3); font-size: 12px; padding: 18px 0 6px 0; line-height: 1.8; }
.footer b { color: var(--navy); letter-spacing: 1.5px; }
</style>
""",
    unsafe_allow_html=True,
)


# ==================================================
# HELPERS
# ==================================================


def page_header(title: str, description: str):
    st.markdown(
        f'<div class="page-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="page-description">{description}</div>', unsafe_allow_html=True)


def summary_row(key: str, value) -> str:
    return (
        f'<div class="summary-item"><span class="summary-key">{key}</span>'
        f'<span class="summary-val">{value}</span></div>'
    )


# ==================================================
# TOP NAVIGATION
# ==================================================

nav_col1, nav_col2 = st.columns([1.2, 2.8])

with nav_col1:
    st.markdown(
        """
        <div class="brand-wrap">
            <div class="brand-logo">N</div>
            <div>
                <div class="brand">NIRNAY AI</div>
                <div class="brand-subtitle">CREDIT INTELLIGENCE</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with nav_col2:
    page = st.radio(
        "Navigation",
        ["Dashboard", "Loan Prediction", "About Model"],
        horizontal=True,
        label_visibility="collapsed",
    )

st.divider()


# ==================================================
# DASHBOARD
# ==================================================

if page == "Dashboard":

    st.markdown(
        """
        <div class="hero">
            <div class="tag">MACHINE LEARNING · CREDIT RISK</div>
            <h2>Smarter credit decisions, powered by data.</h2>
            <p>Nirnay AI analyses applicant information with a trained Logistic Regression
            model and returns an instant, explainable credit risk prediction.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("ML Algorithm", "Logistic Regression")
    col2.metric("Model Accuracy", "88%")
    col3.metric("Input Features", "27")

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Platform Features")

    features = [
        ("01", "Applicant Analysis",
         "Capture personal, employment, financial and loan details in one structured form."),
        ("02", "ML Predictions",
         "Generate class predictions and probabilities from the trained model instantly."),
        ("03", "Model Insights",
         "Review evaluation metrics, algorithm details and the technology stack."),
    ]
    cols = st.columns(3)
    for col, (num, title, text) in zip(cols, features):
        with col:
            st.markdown(
                f"""
                <div class="feature-card">
                    <div class="feature-num">{num}</div>
                    <div class="feature-title">{title}</div>
                    <div class="feature-text">{text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.info(
        "Nirnay AI is an educational demonstration. "
        "It is not intended for real-world lending decisions."
    )


# ==================================================
# LOAN PREDICTION
# ==================================================

elif page == "Loan Prediction":

    page_header(
        "Applicant Assessment",
        "Enter applicant information to generate a machine learning prediction.",
    )

    with st.form("loan_prediction_form"):

        # ---- Personal ----
        st.subheader("01 · Personal Information")
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Age", min_value=18, max_value=100, value=25)
        with col2:
            education = st.selectbox(
                "Education Level", ["Graduate", "Not Graduate"])
        with col3:
            gender = st.selectbox("Gender", ["Male", "Female"])

        col1, col2 = st.columns(2)
        with col1:
            marital_status = st.selectbox(
                "Marital Status", ["Married", "Single"])
        with col2:
            dependents = st.number_input(
                "Number of Dependents", min_value=0, value=0)

        st.divider()

        # ---- Employment ----
        st.subheader("02 · Employment Information")
        col1, col2 = st.columns(2)
        with col1:
            employment_status = st.selectbox(
                "Employment Status",
                ["Contract", "Salaried", "Self-employed", "Unemployed"],
            )
        with col2:
            employer_category = st.selectbox(
                "Employer Category",
                ["Business", "Government", "MNC", "Private", "Unemployed"],
            )

        st.divider()

        # ---- Financial ----
        st.subheader("03 · Financial Information")
        col1, col2, col3 = st.columns(3)
        with col1:
            applicant_income = st.number_input(
                "Applicant Income (₹)", min_value=0.0, value=50000.0)
        with col2:
            coapplicant_income = st.number_input(
                "Co-applicant Income (₹)", min_value=0.0, value=0.0)
        with col3:
            savings = st.number_input(
                "Savings (₹)", min_value=0.0, value=100000.0)

        col1, col2, col3 = st.columns(3)
        with col1:
            existing_loans = st.number_input(
                "Existing Loans", min_value=0, value=0)
        with col2:
            credit_score = st.number_input(
                "Credit Score", min_value=0.0, value=700.0)
        with col3:
            dti_ratio = st.number_input("DTI Ratio", min_value=0.0, value=0.3)

        st.divider()

        # ---- Loan ----
        st.subheader("04 · Loan Information")
        col1, col2, col3 = st.columns(3)
        with col1:
            loan_amount = st.number_input(
                "Loan Amount (₹)", min_value=0.0, value=200000.0)
        with col2:
            loan_term = st.number_input("Loan Term", min_value=1, value=12)
        with col3:
            collateral_value = st.number_input(
                "Collateral Value (₹)", min_value=0.0, value=250000.0)

        col1, col2 = st.columns(2)
        with col1:
            loan_purpose = st.selectbox(
                "Loan Purpose", ["Business", "Car",
                                 "Education", "Home", "Personal"]
            )
        with col2:
            property_area = st.selectbox(
                "Property Area", ["Rural", "Semiurban", "Urban"])

        st.markdown("<br>", unsafe_allow_html=True)
        submit = st.form_submit_button("Generate Prediction")

    # ---------------- Prediction ----------------
    if submit:

        if loan_amount <= 0:
            st.warning("Please enter a loan amount greater than 0.")
            st.stop()

        education_mapping = {"Graduate": 0, "Not Graduate": 1}

        categorical_cols = [
            "Employment_Status",
            "Marital_Status",
            "Loan_Purpose",
            "Property_Area",
            "Gender",
            "Employer_Category",
        ]

        categorical_input = pd.DataFrame(
            [
                {
                    "Employment_Status": employment_status,
                    "Marital_Status": marital_status,
                    "Loan_Purpose": loan_purpose,
                    "Property_Area": property_area,
                    "Gender": gender,
                    "Employer_Category": employer_category,
                }
            ]
        )

        encoded_array = encoder.transform(categorical_input)
        encoded_df = pd.DataFrame(
            encoded_array,
            columns=encoder.get_feature_names_out(categorical_cols),
        )

        numerical_input = pd.DataFrame(
            [
                {
                    "Applicant_Income": applicant_income,
                    "Coapplicant_Income": coapplicant_income,
                    "Age": age,
                    "Dependents": dependents,
                    "Existing_Loans": existing_loans,
                    "Savings": savings,
                    "Collateral_Value": collateral_value,
                    "Loan_Amount": loan_amount,
                    "Loan_Term": loan_term,
                    "Education_Level": education_mapping[education],
                    "DTI_Ratio_sq": dti_ratio ** 2,
                    "Credit_Score_sq": credit_score ** 2,
                }
            ]
        )

        final_input = pd.concat([numerical_input, encoded_df], axis=1)
        final_input = final_input.reindex(columns=feature_names, fill_value=0)

        scaled_input = scaler.transform(final_input)

        prediction = model.predict(scaled_input)
        pred_idx = int(prediction[0])
        predicted_label = target_classes[pred_idx]

        probabilities = model.predict_proba(scaled_input)[0]
        prediction_probability = probabilities[pred_idx] * 100

        positive = is_positive(predicted_label)
        css_class = "positive" if positive else "negative"
        icon = "✓" if positive else "✕"

        st.divider()
        page_header("Prediction Result",
                    "Model output for the applicant details provided.")

        res_col, sum_col = st.columns([1.3, 1])

        with res_col:
            st.markdown(
                f"""
                <div class="result-card {css_class}">
                    <div class="result-label">Predicted Class</div>
                    <div class="result-value">{icon} {predicted_label}</div>
                    <div class="result-sub">Model confidence: <b>{prediction_probability:.2f}%</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("**Class probabilities**")
            bars = ""
            for i, cls in enumerate(target_classes):
                p = float(probabilities[i]) * 100
                color = "#16A34A" if is_positive(cls) else "#DC2626"
                bars += f"""
                <div class="prob-row">
                    <div class="prob-head"><span>{cls}</span><span>{p:.2f}%</span></div>
                    <div class="prob-track"><div class="prob-fill" style="width:{p:.2f}%;background:{color};"></div></div>
                </div>
                """
            st.markdown(bars, unsafe_allow_html=True)

        with sum_col:
            total_income = applicant_income + coapplicant_income
            lti = (loan_amount / total_income) if total_income > 0 else None
            coverage = collateral_value / loan_amount

            rows = (
                summary_row("Age", age)
                + summary_row("Education", education)
                + summary_row("Employment", employment_status)
                + summary_row("Credit Score", f"{credit_score:,.0f}")
                + summary_row("Total Income", f"₹{total_income:,.0f}")
                + summary_row("Loan Amount", f"₹{loan_amount:,.0f}")
                + summary_row("Loan-to-Income",
                              f"{lti:.2f}×" if lti is not None else "N/A")
                + summary_row("Collateral Coverage", f"{coverage:.2f}×")
            )
            st.markdown(
                f'<div class="section-card"><b style="color:#0B1F3A;">Applicant Summary</b>'
                f'<div style="margin-top:8px;">{rows}</div></div>',
                unsafe_allow_html=True,
            )

        st.caption(
            "Prediction probability is a model-estimated class probability, "
            "not a guarantee or a validated lending confidence score."
        )
        st.warning(
            "Educational demonstration only. "
            "This prediction must not be used as a real lending decision."
        )


# ==================================================
# ABOUT MODEL
# ==================================================

elif page == "About Model":

    page_header(
        "About the ML Model",
        "Explore the algorithm, evaluation metrics and technology stack.",
    )

    st.subheader("Model Information")
    col1, col2, col3 = st.columns(3)
    col1.metric("Algorithm", "Logistic Regression")
    col2.metric("Accuracy", "88%")
    col3.metric("Features", "27")

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Model Evaluation")
    col1, col2, col3 = st.columns(3)
    col1.metric("Precision", "78.46%")
    col2.metric("Recall", "83.61%")
    col3.metric("F1 Score", "80.95%")

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Technology Stack")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="section-card">
            <b style="color:#0B1F3A;">Programming & Data</b>
            <ul style="margin-top:8px;color:#475569;">
                <li>Python</li><li>Pandas</li><li>NumPy</li><li>Scikit-learn</li>
            </ul></div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="section-card">
            <b style="color:#0B1F3A;">Machine Learning & Deployment</b>
            <ul style="margin-top:8px;color:#475569;">
                <li>Logistic Regression</li><li>StandardScaler</li><li>OneHotEncoder</li>
                <li>Streamlit</li><li>Joblib</li>
            </ul></div>
            """,
            unsafe_allow_html=True,
        )

    st.info(
        "Evaluation metrics represent the current model's test-set results. "
        "They do not guarantee real-world prediction performance."
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()
st.markdown(
    """
    <div class="footer">
        <b>NIRNAY AI</b> &nbsp;|&nbsp; CREDIT INTELLIGENCE PLATFORM<br>
        Built with Python, Machine Learning &amp; Streamlit · Educational Demonstration Project
    </div>
    """,
    unsafe_allow_html=True,
)
