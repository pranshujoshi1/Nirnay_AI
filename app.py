import json

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go

st.set_page_config(
    page_title="Nirnay AI | Credit Intelligence",
    layout="wide",
)

GITHUB_URL = ""  # optional: paste your repo link to show a GitHub button

# ML: Labels from the model that should be treated as the "positive" outcome.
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
    # ML: pickled dict saved after training; cached so it loads only once.
    return joblib.load("models/Nirnay_AI_Model.pkl")


try:
    artifacts = load_model()
    model = artifacts["model"]                    # Logistic Regression
    # StandardScaler (fit on training data)
    scaler = artifacts["scaler"]
    # OneHotEncoder for categorical columns
    encoder = artifacts["encoder"]
    # exact training column order (27)
    feature_names = artifacts["feature_names"]
    target_classes = artifacts["target_classes"]  # class index -> label name
except Exception as e:  # noqa: BLE001
    st.error(
        "Could not load the model file `models/Nirnay_AI_Model.pkl`. "
        "Check that it exists and that your scikit-learn version matches "
        "the one used for training."
    )
    st.exception(e)
    st.stop()

# ==================================================
# STATE
# ==================================================
PAGES = ["Dashboard", "Loan Prediction", "About Model"]

_DEFAULTS = {
    "page": "Dashboard",
    "submitted": False,
    "editing": False,
    "run_id": 0,
    "last_run": 0,
    "last_track": 0,
    "anim_run": 0,
    "prev_metrics": None,
    "curr_metrics": None,
    "prev_snapshot": None,
    "curr_snapshot": None,
    "prev_label": None,
    "curr_label": None,
    "saved_inputs": {},
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

FORM_KEYS = [
    "age", "education", "gender", "marital_status", "dependents",
    "employment_status", "employer_category",
    "applicant_income", "coapplicant_income", "savings",
    "existing_loans", "credit_score", "dti_ratio",
    "loan_amount", "loan_term", "collateral_value",
    "loan_purpose", "property_area",
]


def go_page(name):
    s = st.session_state
    # Streamlit forgets widgets that are not rendered, so save form values first.
    if s.page == "Loan Prediction":
        s.saved_inputs = {k: s[k] for k in FORM_KEYS if k in s}
    s.page = name


def go_results():
    st.session_state.submitted = True
    st.session_state.editing = False
    st.session_state.run_id += 1


def new_applicant():
    st.session_state.submitted = False
    st.session_state.editing = False


def toggle_edit():
    st.session_state.editing = not st.session_state.editing


# ==================================================
# THEME  (Black + Blue)
# ==================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Poppins:wght@600;700;800&display=swap');

:root {
    --bg: #0a0c10;
    --card: #12151c;
    --border: #222733;
    --accent: #2f80ff;
    --accent-h: #1d6bf0;
    --text: #ffffff;
    --text-2: #c3c9d6;
    --text-3: #8b93a5;
    --green: #22c55e;
    --red: #ef4444;
}

.stApp { background-color: var(--bg); color: var(--text); }
header[data-testid="stHeader"] { background: transparent; }

.block-container {
    max-width: 1900px;
    padding-top: 3.2rem;
    padding-left: 2.5rem;
    padding-right: 2.5rem;
    padding-bottom: 4rem;
}

/* brand (centered) */
.brand-title {
    font-family: 'Poppins', sans-serif;
    font-weight: 800;
    font-size: 2.6rem;
    letter-spacing: 6px;
    color: var(--accent);
    text-align: center;
    width: 100%;
    margin: 0; padding: 0; line-height: 1.2;
}

h1, h2, h3, h4 { color: #ffffff; line-height: 1.3; margin: 0; padding: 0.2rem 0; }
p, label, span { line-height: 1.5; }
[data-testid="stVerticalBlock"] { gap: 0.8rem; }

/* inputs */
label[data-testid="stWidgetLabel"] { margin-bottom: 0.25rem; }
label[data-testid="stWidgetLabel"] p { font-size: 0.85rem; color: var(--text-2); }
div[data-baseweb="input"], div[data-baseweb="select"] > div {
    min-height: 40px;
    background: var(--card) !important;
    border-color: var(--border) !important;
}
div[data-baseweb="input"] input,
div[data-baseweb="select"] div { color: #ffffff !important; }
div[data-baseweb="input"]:focus-within,
div[data-baseweb="select"] > div:focus-within {
    border-color: var(--accent) !important;
}

/* form */
[data-testid="stForm"] {
    padding: 1.2rem 1.4rem;
    border: 1px solid var(--border);
    background: #0f1218;
    border-radius: 12px;
}
.form-sec {
    font-family: 'Poppins', sans-serif;
    font-weight: 700;
    font-size: 1.05rem;
    color: var(--accent);
    margin: 0.6rem 0 0.2rem 0;
}

/* buttons */
div.stButton > button,
div[data-testid="stFormSubmitButton"] > button,
a[data-testid="stBaseLinkButton-secondary"] {
    background-color: var(--accent);
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 0.5rem 1.5rem;
    font-weight: 600;
    white-space: nowrap;
}
div.stButton > button p,
div[data-testid="stFormSubmitButton"] > button p { white-space: nowrap; color: #ffffff; }
div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background-color: var(--accent-h);
    color: #ffffff;
}

/* animations */
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}
.st-key-form_panel, .st-key-dash_panel, .st-key-page_panel { animation: fadeIn 0.6s ease-out; }

/* top bar: brand center, nav buttons below it */
.st-key-top_bar { margin-bottom: 0.6rem; position: relative; z-index: 1000; }
.st-key-top_bar [data-testid="stHorizontalBlock"] { align-items: center; position: relative; z-index: 1001; }
.st-key-top_bar div.stButton > button,
.st-key-top_bar a[data-testid="stBaseLinkButton-secondary"],
.st-key-top_bar div[data-testid="stLinkButton"] a {
    background: transparent;
    border: 1px solid var(--accent);
    color: var(--accent);
    padding: 0.3rem 0.8rem;
    font-size: 0.88rem;
    min-height: 2.2rem;
    border-radius: 6px;
    display: flex;
    justify-content: center;
    text-decoration: none;
    cursor: pointer;
}
.st-key-top_bar div.stButton > button p { color: var(--accent); }
.st-key-top_bar div.stButton > button:hover,
.st-key-top_bar a[data-testid="stBaseLinkButton-secondary"]:hover,
.st-key-top_bar div[data-testid="stLinkButton"] a:hover {
    background: rgba(47,128,255,0.14);
    color: var(--accent);
}

/* intro line (dashboard) */
.intro {
    font-family: 'Inter', sans-serif;
    text-align: center;
    max-width: 860px;
    margin: 0.6rem auto 1.4rem auto;
    color: var(--text-2);
    font-size: 1.05rem;
    line-height: 1.6;
}

/* stat cards */
.stat-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
.stat {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 12px;
    text-align: center;
}
.stat .num {
    font-family: 'Poppins', sans-serif;
    font-weight: 700;
    font-size: 1.6rem;
    color: var(--accent);
    line-height: 1.25;
}
.stat .lbl { font-size: 0.82rem; color: var(--text-3); margin-top: 4px; font-family: 'Inter', sans-serif; }

.sec-h {
    font-family: 'Poppins', sans-serif;
    font-weight: 700;
    font-size: 1.35rem;
    color: var(--accent);
    margin: 1.6rem 0 0.7rem 0;
}
.page-title {
    font-family: 'Poppins', sans-serif;
    font-weight: 700; font-size: 1.6rem; color: #ffffff; margin: 0.4rem 0 0.2rem 0;
}
.page-desc { font-family: 'Inter', sans-serif; font-size: 0.95rem; color: var(--text-3); margin-bottom: 1rem; }

/* cards */
.three-col { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
.two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
    font-family: 'Inter', sans-serif;
    font-size: 0.93rem;
    line-height: 1.6;
    color: var(--text-2);
}
.card .ct { color: #ffffff; font-weight: 600; margin-bottom: 6px; }
.card ul { margin: 0; padding-left: 1.1rem; }
.card li { margin-bottom: 4px; }
.fnum {
    width: 32px; height: 32px; border-radius: 8px;
    background: #1a1f2b; color: var(--accent);
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; margin-bottom: 10px;
    font-family: 'Poppins', sans-serif;
}
.pills { display: flex; flex-wrap: wrap; gap: 8px; }
.pill {
    background: var(--card);
    border: 1px solid var(--accent);
    color: #ffffff;
    border-radius: 999px;
    padding: 5px 14px;
    font-family: 'Inter', sans-serif;
    font-size: 0.85rem;
}
.note-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 16px;
    font-family: 'Inter', sans-serif;
    font-size: 0.88rem;
    color: var(--text-3);
    margin-top: 1rem;
}

/* dashboard */
.st-key-dash_actions [data-testid="stHorizontalBlock"] { align-items: center; }
.st-key-dash_actions { margin-bottom: 0.4rem; }
.st-key-edit_form { animation: fadeIn 0.5s ease-out; margin-bottom: 1.4rem; }
.st-key-edit_form [data-testid="stMarkdownContainer"] { overflow: visible; }
.edit-title {
    display: block;
    font-family: 'Poppins', sans-serif;
    font-weight: 700; font-size: 1.2rem; color: var(--accent);
    line-height: 1.5; min-height: 1.8rem; padding-bottom: 0.9rem;
}
.st-key-edit_form [data-testid="stForm"] { margin-top: 0.6rem; }

.dash-kicker { font-family: 'Inter', sans-serif; font-size: 0.85rem; color: var(--text-3); margin: 0; }
.res-value {
    font-family: 'Poppins', sans-serif;
    font-weight: 700; font-size: 2.2rem; line-height: 1.25; margin: 0 0 0.2rem 0;
}
.res-value.pos { color: var(--green); }
.res-value.neg { color: var(--red); }

.chg-wrap {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    font-family: 'Inter', sans-serif;
}
.chg-title { font-size: 0.8rem; color: var(--text-3); margin-bottom: 8px; }
.chg-list { display: flex; flex-wrap: wrap; gap: 8px; }
.chg {
    background: var(--bg);
    border: 1px solid var(--accent);
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 0.82rem;
    color: #ffffff;
}
.chg .old { color: var(--text-3); text-decoration: line-through; margin-right: 2px; }
.chg-note { margin-top: 10px; font-size: 0.88rem; color: var(--accent); font-weight: 600; }

/* summary card */
.sum-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 20px;
}
.sum-title { font-family: 'Poppins', sans-serif; font-weight: 700; color: #ffffff; font-size: 1.1rem; margin-bottom: 6px; }
.summary-item { padding: 9px 0; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; }
.summary-item:last-child { border-bottom: none; }
.summary-key { color: var(--text-3); font-size: 0.85rem; font-weight: 500; font-family: 'Inter', sans-serif; }
.summary-val { color: #ffffff; font-size: 0.9rem; font-weight: 600; font-family: 'Inter', sans-serif; }

.center-note {
    text-align: center; width: 100%;
    font-family: 'Inter', sans-serif; font-size: 0.85rem;
    color: var(--text-3); line-height: 1.5; padding: 0.4rem 0 0.2rem 0;
}

.site-footer {
    display: block; width: 100%;
    font-family: 'Inter', sans-serif;
    text-align: center !important;
    font-size: 0.88rem; color: var(--text-3);
    padding-bottom: 1rem; line-height: 1.8;
}
.site-footer b { color: #ffffff; }

/* mobile */
@media (max-width: 768px) {
    .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 3rem; padding-bottom: 4rem; }
    .brand-title { font-size: 1.9rem; letter-spacing: 3px; }
    h2, h3 { font-size: 1.3rem !important; }

    [data-testid="stForm"] { padding: 0.9rem; }
    [data-testid="stForm"] [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: 0.5rem !important; }
    [data-testid="stForm"] [data-testid="stHorizontalBlock"] > div {
        min-width: calc(50% - 0.5rem) !important;
        flex: 1 1 calc(50% - 0.5rem) !important;
    }
    input, select, textarea { font-size: 16px !important; }

    .stat-grid, .three-col, .two-col { grid-template-columns: 1fr; }
    .intro { font-size: 0.95rem; }
    .res-value { font-size: 1.7rem; }

    /* nav: 3 buttons in one line, spacer columns hidden */
    .st-key-top_bar [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: 0.4rem !important; }
    .st-key-top_bar [data-testid="stHorizontalBlock"] > div:first-child,
    .st-key-top_bar [data-testid="stHorizontalBlock"] > div:last-child { display: none; }
    .st-key-top_bar [data-testid="stHorizontalBlock"] > div {
        flex: 1 1 0 !important; min-width: 0 !important; width: auto !important;
    }
    .st-key-top_bar div.stButton > button { padding: 0.2rem 0.3rem; font-size: 0.72rem; }

    .st-key-dash_actions [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: 0.5rem !important; }
    .st-key-dash_actions [data-testid="stHorizontalBlock"] > div:nth-child(1) { display: none; }
    .st-key-dash_actions [data-testid="stHorizontalBlock"] > div:nth-child(n+2) {
        flex: 1 1 45% !important; width: auto !important; min-width: 0 !important;
    }
    .st-key-dash_actions div.stButton > button { padding: 0.4rem 0.6rem; font-size: 0.85rem; }
}
</style>
""", unsafe_allow_html=True)

BG = "#0a0c10"
ACCENT = "#2f80ff"
GREEN = "#22c55e"
RED = "#ef4444"
CHART_H = 380


# ==================================================
# HELPERS
# ==================================================
def page_header(title: str, description: str):
    st.markdown(f"<div class='page-title'>{title}</div>"
                f"<div class='page-desc'>{description}</div>",
                unsafe_allow_html=True)


def summary_row(key: str, value) -> str:
    return (
        f'<div class="summary-item"><span class="summary-key">{key}</span>'
        f'<span class="summary-val">{value}</span></div>'
    )


def render_header():
    """Brand centered on top, navigation buttons centered below it."""
    page = st.session_state.page
    slug = {"Dashboard": "dashboard",
            "Loan Prediction": "loan", "About Model": "about"}[page]
    # highlight the active page button
    st.markdown(
        f"<style>.st-key-nav_{slug} button {{ background: var(--accent) !important; }}"
        f".st-key-nav_{slug} button p {{ color: #ffffff !important; }}</style>",
        unsafe_allow_html=True,
    )

    # spacer | Dashboard | Loan Prediction | About Model | (GitHub) | spacer
    widths = [1.6, 1, 1.2, 1, *([0.8] if GITHUB_URL else []), 1.6]

    with st.container(key="top_bar"):
        st.markdown("<div class='brand-title'>NIRNAY AI</div>",
                    unsafe_allow_html=True)

        cols = st.columns(widths, gap="small")
        nav_items = [("Dashboard", "nav_dashboard"),
                     ("Loan Prediction", "nav_loan"),
                     ("About Model", "nav_about")]
        for col, (name, key) in zip(cols[1:4], nav_items):
            col.button(name, key=key, on_click=go_page, args=(name,),
                       use_container_width=True)
        if GITHUB_URL:
            cols[4].link_button("GitHub", GITHUB_URL, use_container_width=True)


# ==================================================
# DASHBOARD PAGE
# ==================================================
def render_dashboard():
    with st.container(key="page_panel"):
        st.markdown(
            """
            <div class="intro">Nirnay AI analyses applicant information with a trained
            Logistic Regression model and returns an instant credit risk prediction.</div>
            <div class="stat-grid">
                <div class="stat"><div class="num">Logistic Regression</div><div class="lbl">ML Algorithm</div></div>
                <div class="stat"><div class="num">88%</div><div class="lbl">Model Accuracy</div></div>
                <div class="stat"><div class="num">27</div><div class="lbl">Input Features</div></div>
            </div>
            <div class="sec-h">Platform Features</div>
            <div class="three-col">
                <div class="card"><div class="fnum">01</div><div class="ct">Applicant Analysis</div>
                Capture personal, employment, financial and loan details in one structured form.</div>
                <div class="card"><div class="fnum">02</div><div class="ct">ML Predictions</div>
                Generate class predictions and probabilities from the trained model instantly.</div>
                <div class="card"><div class="fnum">03</div><div class="ct">Model Insights</div>
                Review evaluation metrics, algorithm details and the technology stack.</div>
            </div>
            <div class="note-box">Nirnay AI is an educational demonstration.
            It is not intended for real-world lending decisions.</div>
            """,
            unsafe_allow_html=True,
        )


# ==================================================
# ABOUT PAGE
# ==================================================
def render_about():
    with st.container(key="page_panel"):
        page_header("About the ML Model",
                    "Explore the algorithm, evaluation metrics and technology stack.")
        st.markdown(
            """
            <div class="sec-h" style="margin-top:0.4rem;">Model Information</div>
            <div class="stat-grid">
                <div class="stat"><div class="num">Logistic Regression</div><div class="lbl">Algorithm</div></div>
                <div class="stat"><div class="num">88%</div><div class="lbl">Accuracy</div></div>
                <div class="stat"><div class="num">27</div><div class="lbl">Features</div></div>
            </div>
            <div class="sec-h">Model Evaluation</div>
            <div class="stat-grid">
                <div class="stat"><div class="num">78.46%</div><div class="lbl">Precision</div></div>
                <div class="stat"><div class="num">83.61%</div><div class="lbl">Recall</div></div>
                <div class="stat"><div class="num">80.95%</div><div class="lbl">F1 Score</div></div>
            </div>
            <div class="sec-h">Technology Stack</div>
            <div class="two-col">
                <div class="card"><div class="ct">Programming &amp; Data</div>
                <div class="pills" style="margin-top:8px;">
                    <span class="pill">Python</span><span class="pill">Pandas</span>
                    <span class="pill">NumPy</span><span class="pill">Scikit-learn</span>
                </div></div>
                <div class="card"><div class="ct">Machine Learning &amp; Deployment</div>
                <div class="pills" style="margin-top:8px;">
                    <span class="pill">Logistic Regression</span><span class="pill">StandardScaler</span>
                    <span class="pill">OneHotEncoder</span><span class="pill">Streamlit</span>
                    <span class="pill">Joblib</span>
                </div></div>
            </div>
            <div class="note-box">Evaluation metrics represent the current model's test-set results.
            They do not guarantee real-world prediction performance.</div>
            """,
            unsafe_allow_html=True,
        )


# ==================================================
# LOAN FORM (same fields, defaults and limits as before)
# ==================================================
SECTIONS = [
    ("01 · Personal Information", [
        ("num", "Age", "age", dict(min_value=18, max_value=100, value=25)),
        ("sel", "Education Level", "education", dict(
            options=["Graduate", "Not Graduate"])),
        ("sel", "Gender", "gender", dict(options=["Male", "Female"])),
        ("sel", "Marital Status", "marital_status",
         dict(options=["Married", "Single"])),
        ("num", "Number of Dependents", "dependents", dict(min_value=0, value=0)),
    ]),
    ("02 · Employment Information", [
        ("sel", "Employment Status", "employment_status",
         dict(options=["Contract", "Salaried", "Self-employed", "Unemployed"])),
        ("sel", "Employer Category", "employer_category",
         dict(options=["Business", "Government", "MNC", "Private", "Unemployed"])),
    ]),
    ("03 · Financial Information", [
        ("num", "Applicant Income (₹)", "applicant_income",
         dict(min_value=0.0, value=50000.0)),
        ("num", "Co-applicant Income (₹)",
         "coapplicant_income", dict(min_value=0.0, value=0.0)),
        ("num", "Savings (₹)", "savings", dict(min_value=0.0, value=100000.0)),
        ("num", "Existing Loans", "existing_loans", dict(min_value=0, value=0)),
        ("num", "Credit Score", "credit_score", dict(min_value=0.0, value=700.0)),
        ("num", "DTI Ratio", "dti_ratio", dict(min_value=0.0, value=0.3)),
    ]),
    ("04 · Loan Information", [
        ("num", "Loan Amount (₹)", "loan_amount",
         dict(min_value=0.0, value=200000.0)),
        ("num", "Loan Term", "loan_term", dict(min_value=1, value=12)),
        ("num", "Collateral Value (₹)", "collateral_value",
         dict(min_value=0.0, value=250000.0)),
        ("sel", "Loan Purpose", "loan_purpose",
         dict(options=["Business", "Car", "Education", "Home", "Personal"])),
        ("sel", "Property Area", "property_area", dict(
            options=["Rural", "Semiurban", "Urban"])),
    ]),
]

LABELS = {key: lbl for _t, fields in SECTIONS for _k, lbl, key, _kw in fields}
MONEY_KEYS = {"applicant_income", "coapplicant_income", "savings",
              "loan_amount", "collateral_value"}


def render_form(label):
    saved = st.session_state.saved_inputs
    with st.form("loan_prediction_form"):
        for title, fields in SECTIONS:
            st.markdown(
                f"<div class='form-sec'>{title}</div>", unsafe_allow_html=True)
            cols = st.columns(4)
            for j, (kind, lbl, key, kw) in enumerate(fields):
                kw = dict(kw)
                # restore values after coming back from another page
                if key in saved and key not in st.session_state:
                    if kind == "num":
                        kw["value"] = saved[key]
                    elif saved[key] in kw["options"]:
                        kw["index"] = kw["options"].index(saved[key])
                with cols[j % 4]:
                    if kind == "num":
                        st.number_input(lbl, key=key, **kw)
                    else:
                        st.selectbox(lbl, key=key, **kw)
        st.form_submit_button(
            label, use_container_width=True, on_click=go_results)


# ==================================================
# ML PIPELINE (logic unchanged)
# ==================================================
def run_model():
    """Runs the saved pipeline: encode -> align columns -> scale -> predict."""
    s = st.session_state

    # ML: Education is label-encoded manually (same mapping as training).
    education_mapping = {"Graduate": 0, "Not Graduate": 1}

    categorical_cols = [
        "Employment_Status",
        "Marital_Status",
        "Loan_Purpose",
        "Property_Area",
        "Gender",
        "Employer_Category",
    ]

    # ML: One-hot encode categorical inputs with the encoder fit during training.
    categorical_input = pd.DataFrame(
        [
            {
                "Employment_Status": s.employment_status,
                "Marital_Status": s.marital_status,
                "Loan_Purpose": s.loan_purpose,
                "Property_Area": s.property_area,
                "Gender": s.gender,
                "Employer_Category": s.employer_category,
            }
        ]
    )

    encoded_array = encoder.transform(categorical_input)
    encoded_df = pd.DataFrame(
        encoded_array,
        columns=encoder.get_feature_names_out(categorical_cols),
    )

    # ML: Numeric features. DTI and Credit Score are squared, exactly like in training.
    numerical_input = pd.DataFrame(
        [
            {
                "Applicant_Income": s.applicant_income,
                "Coapplicant_Income": s.coapplicant_income,
                "Age": s.age,
                "Dependents": s.dependents,
                "Existing_Loans": s.existing_loans,
                "Savings": s.savings,
                "Collateral_Value": s.collateral_value,
                "Loan_Amount": s.loan_amount,
                "Loan_Term": s.loan_term,
                "Education_Level": education_mapping[s.education],
                "DTI_Ratio_sq": s.dti_ratio ** 2,
                "Credit_Score_sq": s.credit_score ** 2,
            }
        ]
    )

    # ML: Join numeric + encoded columns, then force the exact training column order.
    final_input = pd.concat([numerical_input, encoded_df], axis=1)
    final_input = final_input.reindex(columns=feature_names, fill_value=0)

    # ML: Scale with the training StandardScaler, then predict.
    scaled_input = scaler.transform(final_input)

    prediction = model.predict(scaled_input)
    pred_idx = int(prediction[0])
    predicted_label = target_classes[pred_idx]

    # ML: Class probabilities from Logistic Regression (sigmoid/softmax output).
    probabilities = model.predict_proba(scaled_input)[0]
    return pred_idx, predicted_label, probabilities


# ==================================================
# ANIMATED NUMBERS
# ==================================================
METRICS_HTML = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500&display=swap');
* { box-sizing: border-box; }
body { margin: 0; font-family: 'Inter', sans-serif; color: #fafafa; background: transparent; }
.grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px 12px; }
.label { font-size: 0.8rem; color: #8b93a5; margin-bottom: 4px; line-height: 1.3; }
.val { font-size: 1.6rem; font-weight: 500; white-space: nowrap;
       font-variant-numeric: tabular-nums; line-height: 1.3; }
@media (max-width: 480px) {
  .val { font-size: 1.2rem; }
  .label { font-size: 0.72rem; }
}
</style>
<!-- run __RUN__ -->
<div class="grid" id="g"></div>
<script>
const ITEMS = __DATA__;
const DURATION = 1400;
const g = document.getElementById('g');
ITEMS.forEach(it => {
  const d = document.createElement('div');
  d.innerHTML = '<div class="label">' + it.label + '</div><div class="val" id="' + it.id + '"></div>';
  g.appendChild(d);
});
function fmt(v, dec) {
  return v.toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec });
}
function ease(t) { return 1 - Math.pow(1 - t, 3); }
const start = performance.now();
function tick(now) {
  const t = Math.min((now - start) / DURATION, 1);
  const e = ease(t);
  ITEMS.forEach(it => {
    const v = it.from + (it.to - it.from) * e;
    document.getElementById(it.id).textContent = it.prefix + fmt(v, it.dec) + it.suffix;
  });
  if (t < 1) requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
try {
  if (window.parent.innerWidth < 768) {
    const p = window.parent.document;
    const m = p.querySelector('[data-testid="stMain"]')
           || p.querySelector('section.main')
           || p.querySelector('[data-testid="stAppViewContainer"]');
    if (m) m.scrollTo({ top: 0, behavior: 'smooth' });
  }
} catch (e) {}
</script>
"""

METRIC_DEFS = [
    ("conf",     "Model Confidence",    "",  "%", 2),
    ("income",   "Total Income",        "₹", "",  0),
    ("loan",     "Loan Amount",         "₹", "",  0),
    ("coverage", "Collateral Coverage", "",  "×", 2),
]


def animated_metrics(new):
    s = st.session_state

    if s.run_id != s.last_run:
        s.prev_metrics = s.curr_metrics
        s.curr_metrics = new
        s.last_run = s.run_id

    prev = s.prev_metrics or {k: 0 for k in new}
    curr = s.curr_metrics or new

    # count only on a new submit, not on every rerun
    animate = s.run_id != s.anim_run
    s.anim_run = s.run_id

    items = [
        {
            "id": key, "label": label, "prefix": prefix, "suffix": suffix, "dec": dec,
            "from": float(prev.get(key, 0)) if animate else float(curr[key]),
            "to": float(curr[key]),
        }
        for key, label, prefix, suffix, dec in METRIC_DEFS
    ]
    html = (METRICS_HTML
            .replace("__DATA__", json.dumps(items))
            .replace("__RUN__", str(s.run_id)))
    components.html(html, height=170)


# ==================================================
# TRACK CHANGES BETWEEN SUBMITS
# ==================================================
def _fmt_val(key, v):
    if isinstance(v, (int, float)):
        txt = f"{v:,.0f}" if float(v).is_integer() else f"{v:,.2f}"
        return f"₹{txt}" if key in MONEY_KEYS else txt
    return str(v)


def track_run(label):
    s = st.session_state
    if s.run_id != s.last_track:
        s.prev_snapshot = s.curr_snapshot
        s.curr_snapshot = {k: s[k] for k in FORM_KEYS}
        s.prev_label = s.curr_label
        s.curr_label = str(label)
        s.last_track = s.run_id


def render_changes():
    s = st.session_state
    prev, curr = s.prev_snapshot, s.curr_snapshot
    if not prev or not curr:
        return

    chips = ""
    for k in FORM_KEYS:
        if prev.get(k) != curr.get(k):
            chips += (
                f"<span class='chg'>{LABELS[k]}: "
                f"<span class='old'>{_fmt_val(k, prev[k])}</span> → "
                f"{_fmt_val(k, curr[k])}</span>"
            )

    note = ""
    if s.prev_label is not None and s.prev_label != s.curr_label:
        note = (f"<div class='chg-note'>Prediction changed: "
                f"{s.prev_label} → {s.curr_label}</div>")

    if not chips and not note:
        return

    st.markdown(
        "<div class='chg-wrap'><div class='chg-title'>Updated since last result</div>"
        f"<div class='chg-list'>{chips}</div>{note}</div>",
        unsafe_allow_html=True,
    )


# ==================================================
# CHARTS
# ==================================================
def chart_probabilities(pred_idx, probabilities, positive):
    labels = [str(c) for c in target_classes]
    values = [float(p) * 100 for p in probabilities]
    hi = GREEN if positive else RED
    colors = [hi if i == pred_idx else "#3a4252" for i in range(len(labels))]

    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.65, sort=False,
        marker=dict(colors=colors, line=dict(color=BG, width=3)),
        textinfo="percent",
        hovertemplate="%{label}<br>Probability: %{value:.2f}%<extra></extra>",
    ))
    fig.update_layout(
        title={"text": "Class Probabilities",
               "font": {"size": 18, "color": "#ffffff"}},
        height=CHART_H + 40,
        paper_bgcolor=BG, plot_bgcolor=BG,
        font={"color": "#ffffff", "family": "Inter"},
        legend={"orientation": "h", "y": -0.05, "x": 0.5,
                "xanchor": "center", "yanchor": "top"},
        margin={"l": 10, "r": 10, "t": 60, "b": 60},
        annotations=[dict(
            text=f"<b>{values[pred_idx]:.1f}%</b><br>confidence",
            x=0.5, y=0.5, font=dict(size=18, color="#ffffff"), showarrow=False,
        )],
    )
    st.plotly_chart(fig, use_container_width=True,
                    config={"displayModeBar": False})
    st.caption("The highlighted slice is the predicted class. "
               "Probabilities are model estimates, not guarantees.")


def chart_financials(total_income, savings, loan_amount, collateral):
    labels = ["Total Income", "Savings", "Loan Amount", "Collateral"]
    values = [total_income, savings, loan_amount, collateral]
    colors = [ACCENT, ACCENT, "#9cc3ff", ACCENT]

    fig = go.Figure(go.Bar(
        x=labels, y=values, marker_color=colors,
        text=[f"₹{v:,.0f}" for v in values],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{x}: ₹%{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(
        title={"text": "Financial Snapshot", "font": {
            "size": 18, "color": "#ffffff"}},
        height=CHART_H,
        paper_bgcolor=BG, plot_bgcolor=BG,
        font={"color": "#ffffff", "family": "Inter"},
        xaxis={"title": "", "automargin": True},
        yaxis={"title": "Amount (₹)", "gridcolor": "#222733", "automargin": True,
               "range": [0, max(max(values), 1) * 1.25]},
        margin={"l": 10, "r": 10, "t": 60, "b": 40},
    )
    st.plotly_chart(fig, use_container_width=True,
                    config={"displayModeBar": False})
    st.caption("Loan amount is highlighted for easy comparison with income, "
               "savings and collateral.")


def chart_credit_score(credit_score):
    axis_max = max(900, credit_score)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=credit_score,
        number={"font": {"size": 38, "color": "#ffffff"}},
        gauge={
            "axis": {"range": [0, axis_max], "tickcolor": "#8b93a5"},
            "bar": {"color": ACCENT},
            "bgcolor": "#12151c",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 580], "color": "rgba(239,68,68,0.22)"},
                {"range": [580, 670], "color": "rgba(245,158,11,0.22)"},
                {"range": [670, 740], "color": "rgba(47,128,255,0.18)"},
                {"range": [740, axis_max], "color": "rgba(34,197,94,0.22)"},
            ],
        },
    ))
    fig.update_layout(
        title={"text": "Credit Score", "font": {
            "size": 18, "color": "#ffffff"}},
        height=CHART_H,
        paper_bgcolor=BG,
        font={"color": "#ffffff", "family": "Inter"},
        margin={"l": 30, "r": 30, "t": 70, "b": 30},
    )
    st.plotly_chart(fig, use_container_width=True,
                    config={"displayModeBar": False})
    st.caption("Shaded bands are generic reference ranges for visual context only. "
               "The model does not use them.")


# ==================================================
# RESULT DASHBOARD
# ==================================================
def render_result():
    s = st.session_state

    pred_idx, predicted_label, probabilities = run_model()
    confidence = float(probabilities[pred_idx]) * 100
    positive = is_positive(predicted_label)
    icon = "✓" if positive else "✕"
    cls = "pos" if positive else "neg"
    track_run(predicted_label)

    total_income = s.applicant_income + s.coapplicant_income
    lti = (s.loan_amount / total_income) if total_income > 0 else None
    # loan_amount > 0 is checked by caller
    coverage = s.collateral_value / s.loan_amount

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown(
            f"<p class='dash-kicker'>Predicted Class</p>"
            f"<div class='res-value {cls}'>{icon} {predicted_label}</div>",
            unsafe_allow_html=True,
        )
        st.write(f"Model confidence: {confidence:.2f}%")
        render_changes()
        animated_metrics({
            "conf": confidence,
            "income": total_income,
            "loan": s.loan_amount,
            "coverage": coverage,
        })

    with right:
        chart_probabilities(pred_idx, probabilities, positive)

    st.divider()
    st.subheader("Visual Insights")

    c1, c2, c3 = st.columns(3, gap="large")
    with c1:
        chart_financials(total_income, s.savings,
                         s.loan_amount, s.collateral_value)
    with c2:
        chart_credit_score(s.credit_score)
    with c3:
        rows = (
            summary_row("Age", s.age)
            + summary_row("Education", s.education)
            + summary_row("Employment", s.employment_status)
            + summary_row("Credit Score", f"{s.credit_score:,.0f}")
            + summary_row("Total Income", f"₹{total_income:,.0f}")
            + summary_row("Loan Amount", f"₹{s.loan_amount:,.0f}")
            + summary_row("Loan-to-Income",
                          f"{lti:.2f}×" if lti is not None else "N/A")
            + summary_row("Collateral Coverage", f"{coverage:.2f}×")
        )
        st.markdown(
            f"<div class='sum-card'><div class='sum-title'>Applicant Summary</div>{rows}</div>",
            unsafe_allow_html=True,
        )

    _l, mid, _r = st.columns([1, 2, 1])
    with mid:
        st.markdown(
            "<div class='center-note'>Prediction probability is a model-estimated class "
            "probability, not a guarantee or a validated lending confidence score.<br>"
            "Educational demonstration only. This prediction must not be used as a "
            "real lending decision.</div>",
            unsafe_allow_html=True,
        )


# ==================================================
# LOAN PREDICTION PAGE
# ==================================================
def render_loan_page():
    s = st.session_state

    if not s.submitted:
        with st.container(key="form_panel"):
            page_header("Applicant Assessment",
                        "Enter applicant information to generate a machine learning prediction.")
            render_form("Generate Prediction")
        return

    # keep the editor open if the loan amount is invalid
    invalid = s.get("loan_amount", 1) <= 0
    editing = s.editing or invalid

    st.markdown(
        f"<style>.st-key-edit_form {{ display: {'block' if editing else 'none'}; }}</style>",
        unsafe_allow_html=True,
    )

    with st.container(key="dash_actions"):
        a1, a2, a3 = st.columns([5, 1.1, 1.2], gap="small")
        a1.subheader("Prediction Result")
        a2.button("Close Editor" if s.editing else "Edit Details",
                  on_click=toggle_edit, key="edit_btn", use_container_width=True)
        a3.button("New Applicant", on_click=new_applicant, key="new_btn",
                  use_container_width=True)

    with st.container(key="edit_form"):
        st.markdown("<span class='edit-title'>Edit Applicant Details</span>",
                    unsafe_allow_html=True)
        render_form("Update Results")

    with st.container(key="dash_panel"):
        if invalid:
            st.warning("Please enter a loan amount greater than 0.")
            return
        try:
            render_result()
        except Exception as e:  # noqa: BLE001
            st.error(f"Prediction Error: {e}")


# ==================================================
# FOOTER
# ==================================================
def render_footer():
    st.markdown(
        """
        <hr style="border:none; border-top:1px solid #222733; margin:2.5rem 0 1rem 0;">
        <div class="site-footer" style="text-align:center; width:100%;">
            <b>NIRNAY AI</b> &nbsp;|&nbsp; CREDIT INTELLIGENCE PLATFORM<br>
            Built with Python, Machine Learning &amp; Streamlit · Educational Demonstration Project<br>
            Built by <b>Pranshu Joshi</b> &nbsp;|&nbsp; B-Tech CSE (AI/ML) &nbsp;|&nbsp;
            <a href="https://www.linkedin.com/in/pranshu-joshiiii/"
               target="_blank" rel="noopener noreferrer"
               style="color:#2f80ff; font-weight:600; text-decoration:none;">LinkedIn</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==================================================
# ROUTER
# ==================================================
render_header()

page = st.session_state.page
if page == "Dashboard":
    render_dashboard()
elif page == "Loan Prediction":
    render_loan_page()
else:
    render_about()

render_footer()
