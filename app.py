# ===================================================================
# Universal AI Data Analyst Dashboard (Streamlit + Groq)
# Upload ANY CSV -> auto clean -> auto charts -> AI business insights
# ===================================================================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from groq import Groq

# -------------------------------------------------------------
# STEP 1: Page setup + professional theme (grey background, animations)
# -------------------------------------------------------------
st.set_page_config(page_title="AI Data Analyst Dashboard", layout="wide", page_icon="📊")

st.markdown(
    """
    <style>
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    .stApp {
        background-color: #f2f3f5;
        color: #1c1c1e;
    }

    /* Animated gradient header */
    .hero-banner {
        background: linear-gradient(120deg, #2b2d42, #3a506b, #5bc0be, #3a506b, #2b2d42);
        background-size: 300% 300%;
        animation: gradientShift 12s ease infinite;
        padding: 28px 24px;
        border-radius: 14px;
        margin-bottom: 22px;
        box-shadow: 0 6px 18px rgba(0,0,0,0.15);
        animation-name: gradientShift;
    }
    .hero-banner h1 {
        color: #ffffff !important;
        margin: 0;
        font-size: 2rem;
    }
    .hero-banner p {
        color: #e0e0e0;
        margin: 6px 0 0 0;
    }

    /* Section cards */
    .section-card {
        background-color: #ffffff;
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 18px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        animation: fadeIn 0.6s ease-in-out;
        border-left: 5px solid #5bc0be;
    }

    h2, h3 {
        color: #2b2d42;
    }

    section[data-testid="stSidebar"] {
        background-color: #2b2d42;
    }
    section[data-testid="stSidebar"] * {
        color: #ffffff !important;
    }

    .stButton>button {
        background: linear-gradient(90deg, #3a506b, #5bc0be);
        color: #ffffff;
        border-radius: 8px;
        border: none;
        padding: 0.5em 1.4em;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.2);
    }

    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border-radius: 10px;
        padding: 10px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.06);
    }
    </style>

    <div class="hero-banner">
        <h1>📊 AI Data Analyst Dashboard</h1>
        <p>Upload any CSV — it gets auto-cleaned, visualized, and explained by AI in seconds.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# A small, consistent chart size so graphs stay compact
CHART_SIZE = (4, 2.6)
sns.set_style("whitegrid")
plt.rcParams["axes.titlesize"] = 10
plt.rcParams["axes.labelsize"] = 8
plt.rcParams["xtick.labelsize"] = 7
plt.rcParams["ytick.labelsize"] = 7
plt.rcParams["figure.facecolor"] = "#ffffff"
plt.rcParams["axes.facecolor"] = "#ffffff"

PALETTE = ["#3a506b", "#5bc0be", "#1c2541", "#6fffe9", "#0b132b"]

# -------------------------------------------------------------
# STEP 2: Sidebar - file upload ONLY (no API key here)
# -------------------------------------------------------------
st.sidebar.header("Upload")
uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is None:
    st.info("Upload a CSV file from the sidebar to get started.")
    st.stop()

# -------------------------------------------------------------
# STEP 3: Load data
# -------------------------------------------------------------
df = pd.read_csv(uploaded_file, encoding="latin1")

st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.subheader("1. Raw Data Preview")
st.dataframe(df.head(), use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

original_shape = df.shape

# -------------------------------------------------------------
# STEP 4: Auto-clean the data
# -------------------------------------------------------------
missing_before = df.isnull().sum().sum()
df = df.drop_duplicates()

for col in df.columns:
    if df[col].dtype in ["int64", "float64"]:
        df[col] = df[col].fillna(df[col].median())
    else:
        if df[col].isnull().any():
            mode_val = df[col].mode()
            if not mode_val.empty:
                df[col] = df[col].fillna(mode_val[0])

st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.subheader("2. Auto-Cleaning Report")
col1, col2 = st.columns(2)
col1.metric("Rows after cleaning", f"{df.shape[0]}", f"{df.shape[0] - original_shape[0]}")
col2.metric("Missing values filled", f"{missing_before}")
st.markdown('</div>', unsafe_allow_html=True)

# -------------------------------------------------------------
# STEP 5: Auto-detect column types
# -------------------------------------------------------------
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

date_cols = []
for col in df.columns:
    if "date" in col.lower():
        try:
            df[col] = pd.to_datetime(df[col], errors="coerce")
            date_cols.append(col)
        except Exception:
            pass

categorical_cols = [
    col for col in df.columns
    if col not in numeric_cols and col not in date_cols and df[col].nunique() <= 30
]

with st.expander("See detected column types"):
    st.write(f"**Numeric columns:** {numeric_cols}")
    st.write(f"**Categorical columns:** {categorical_cols}")
    st.write(f"**Date columns:** {date_cols}")

# -------------------------------------------------------------
# STEP 6: Summary statistics
# -------------------------------------------------------------
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.subheader("3. Summary Statistics")
if numeric_cols:
    st.dataframe(df[numeric_cols].describe(), use_container_width=True)
else:
    st.write("No numeric columns found to summarize.")
st.markdown('</div>', unsafe_allow_html=True)

# -------------------------------------------------------------
# STEP 7: Auto-generate charts
# Bar charts stay the main focus; pie charts and a trend line are added;
# the correlation heatmap has been removed per request.
# -------------------------------------------------------------
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.subheader("4. Auto-Generated Charts")

# --- Bar charts for numeric columns (top values as bars) ---
if numeric_cols:
    st.markdown("**Numeric Overview (Bar Charts)**")
    bar_num_cols = numeric_cols[:4]
    for i in range(0, len(bar_num_cols), 2):
        row = st.columns(2)
        for j, col in enumerate(bar_num_cols[i:i + 2]):
            fig, ax = plt.subplots(figsize=CHART_SIZE)
            sns.histplot(df[col], kde=False, ax=ax, color=PALETTE[0])
            ax.set_title(f"Distribution of {col}")
            row[j].pyplot(fig, use_container_width=False)

# --- Bar charts for categorical columns ---
if categorical_cols:
    st.markdown("**Category Breakdown (Bar Charts)**")
    bar_cat_cols = categorical_cols[:4]
    for i in range(0, len(bar_cat_cols), 2):
        row = st.columns(2)
        for j, col in enumerate(bar_cat_cols[i:i + 2]):
            fig, ax = plt.subplots(figsize=CHART_SIZE)
            df[col].value_counts().head(10).plot(kind="bar", ax=ax, color=PALETTE[1])
            ax.set_title(f"Top categories in {col}")
            row[j].pyplot(fig, use_container_width=False)

# --- Pie charts for up to 2 categorical columns ---
if categorical_cols:
    st.markdown("**Share Breakdown (Pie Charts)**")
    pie_cols = categorical_cols[:2]
    for i in range(0, len(pie_cols), 2):
        row = st.columns(2)
        for j, col in enumerate(pie_cols[i:i + 2]):
            counts = df[col].value_counts().head(6)
            fig, ax = plt.subplots(figsize=CHART_SIZE)
            ax.pie(
                counts.values,
                labels=counts.index,
                autopct="%1.0f%%",
                colors=PALETTE,
                textprops={"fontsize": 7},
            )
            ax.set_title(f"{col} share")
            row[j].pyplot(fig, use_container_width=False)

# --- Trend line (if date + numeric columns exist) ---
trend = None
if date_cols and numeric_cols:
    st.markdown("**Trend Over Time (Line Chart)**")
    date_col = date_cols[0]
    num_col = numeric_cols[0]
    trend = df.groupby(df[date_col].dt.to_period("M"))[num_col].sum()
    fig, ax = plt.subplots(figsize=CHART_SIZE)
    trend.plot(kind="line", marker="o", ax=ax, color=PALETTE[2])
    ax.set_title(f"{num_col} trend over time")
    st.pyplot(fig, use_container_width=False)

st.markdown('</div>', unsafe_allow_html=True)

# -------------------------------------------------------------
# STEP 8: Build a text summary of the data (to send to AI)
# -------------------------------------------------------------
summary_parts = [f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns."]

if numeric_cols:
    summary_parts.append("Numeric column stats:\n" + df[numeric_cols].describe().to_string())

for col in categorical_cols[:5]:
    summary_parts.append(f"Top values in '{col}':\n" + df[col].value_counts().head(5).to_string())

if trend is not None:
    summary_parts.append(
        f"Monthly trend of '{numeric_cols[0]}' (last 6 periods):\n" + trend.tail(6).to_string()
    )

data_summary_text = "\n\n".join(summary_parts)

# -------------------------------------------------------------
# STEP 9: AI-generated business insights (Groq API)
# API key is entered here in the main area, not in the sidebar
# -------------------------------------------------------------
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.subheader("5. AI Business Insights")

with st.expander("⚙️ Connect your Groq API key", expanded=True):
    groq_api_key = st.text_input("Groq API key", type="password", placeholder="gsk_...")
    st.caption("Get a free key at console.groq.com — it is used only for this session and never stored.")

if st.button("Generate AI Insights"):
    if not groq_api_key:
        st.error("Please enter your Groq API key above first.")
    else:
        with st.spinner("Generating AI insights..."):
            client = Groq(api_key=groq_api_key)

            prompt = f"""You are a business data analyst.
Based on the data summary below, give:
1. Four key insights in simple business language (no jargon)
2. Three actionable recommendations
Keep it short, clear, and practical for a non-technical business owner.

Data Summary:
{data_summary_text}
"""

            response = client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=[{"role": "user", "content": prompt}],
            )

            ai_text = response.choices[0].message.content
            st.success("Insights ready!")
            st.markdown(ai_text)
else:
    st.info("Click 'Generate AI Insights' above — the AI will read your analysis and generate insights.")

st.markdown('</div>', unsafe_allow_html=True)
