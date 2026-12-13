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
# STEP 1: Page setup + custom theme (blue / black / white)
# -------------------------------------------------------------
st.set_page_config(page_title="AI Data Analyst Dashboard", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background-color: #ffffff;
        color: #0a0a0a;
    }
    h1, h2, h3 {
        color: #0b3d91;
    }
    section[data-testid="stSidebar"] {
        background-color: #0b3d91;
    }
    section[data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    .stButton>button {
        background-color: #0b3d91;
        color: #ffffff;
        border-radius: 6px;
        border: none;
    }
    .stButton>button:hover {
        background-color: #072a66;
        color: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# A small, consistent chart size so graphs don't look oversized on screen
CHART_SIZE = (4, 2.5)
sns.set_style("whitegrid")
plt.rcParams["axes.titlesize"] = 10
plt.rcParams["axes.labelsize"] = 8
plt.rcParams["xtick.labelsize"] = 7
plt.rcParams["ytick.labelsize"] = 7

st.title("📊 AI Data Analyst Dashboard")
st.write("Upload any CSV — this app will clean it, generate charts, and give you AI insights.")

# -------------------------------------------------------------
# STEP 2: Sidebar inputs (API key + file upload)
# -------------------------------------------------------------
st.sidebar.header("Settings")
groq_api_key = st.sidebar.text_input("Enter your Groq API key", type="password")
uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is None:
    st.info("Upload a CSV file from the sidebar to get started.")
    st.stop()

# -------------------------------------------------------------
# STEP 3: Load data
# -------------------------------------------------------------
df = pd.read_csv(uploaded_file, encoding="latin1")
st.subheader("1. Raw Data Preview")
st.dataframe(df.head(), use_container_width=True)

original_shape = df.shape

# -------------------------------------------------------------
# STEP 4: Auto-clean the data
# -------------------------------------------------------------
st.subheader("2. Auto-Cleaning Report")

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

col1, col2 = st.columns(2)
col1.metric("Rows after cleaning", f"{df.shape[0]}", f"{df.shape[0] - original_shape[0]}")
col2.metric("Missing values filled", f"{missing_before}")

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
st.subheader("3. Summary Statistics")
if numeric_cols:
    st.dataframe(df[numeric_cols].describe(), use_container_width=True)
else:
    st.write("No numeric columns found to summarize.")

# -------------------------------------------------------------
# STEP 7: Auto-generate charts (small size, blue theme, grid layout)
# -------------------------------------------------------------
st.subheader("4. Auto-Generated Charts")

BLUE = "#0b3d91"

# Histograms for up to 3 numeric columns, 2 per row
hist_cols = numeric_cols[:3]
for i in range(0, len(hist_cols), 2):
    row = st.columns(2)
    for j, col in enumerate(hist_cols[i:i + 2]):
        fig, ax = plt.subplots(figsize=CHART_SIZE)
        sns.histplot(df[col], kde=True, ax=ax, color=BLUE)
        ax.set_title(f"Distribution of {col}")
        row[j].pyplot(fig, use_container_width=False)

# Bar charts for up to 3 categorical columns, 2 per row
bar_cols = categorical_cols[:3]
for i in range(0, len(bar_cols), 2):
    row = st.columns(2)
    for j, col in enumerate(bar_cols[i:i + 2]):
        fig, ax = plt.subplots(figsize=CHART_SIZE)
        df[col].value_counts().head(10).plot(kind="bar", ax=ax, color=BLUE)
        ax.set_title(f"Top categories in {col}")
        row[j].pyplot(fig, use_container_width=False)

# Trend line + correlation heatmap side by side
trend = None
trend_col, corr_col = st.columns(2)

if date_cols and numeric_cols:
    date_col = date_cols[0]
    num_col = numeric_cols[0]
    trend = df.groupby(df[date_col].dt.to_period("M"))[num_col].sum()
    fig, ax = plt.subplots(figsize=CHART_SIZE)
    trend.plot(kind="line", marker="o", ax=ax, color=BLUE)
    ax.set_title(f"{num_col} trend over time")
    trend_col.pyplot(fig, use_container_width=False)

if len(numeric_cols) >= 2:
    fig, ax = plt.subplots(figsize=CHART_SIZE)
    sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="Blues", ax=ax, cbar=False, annot_kws={"size": 7})
    ax.set_title("Correlation Heatmap")
    corr_col.pyplot(fig, use_container_width=False)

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
# -------------------------------------------------------------
st.subheader("5. AI Business Insights")

if st.button("Generate AI Insights"):
    if not groq_api_key:
        st.error("Please enter your Groq API key in the sidebar first.")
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
