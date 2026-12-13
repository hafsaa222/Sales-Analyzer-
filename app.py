# ===================================================================
# Universal AI Data Analyst Dashboard (Streamlit + Groq)
# Upload ANY CSV -> auto clean -> auto charts -> AI business insights
# Beginner-friendly, heavily commented
# ===================================================================

# ---------- Install first (run in terminal, not here) ----------
# pip install streamlit pandas matplotlib seaborn groq

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from groq import Groq

# -------------------------------------------------------------
# STEP 1: Page setup
# -------------------------------------------------------------
st.set_page_config(page_title="AI Data Analyst Dashboard", layout="wide")
st.title("📊 AI Data Analyst Dashboard")
st.write("Koi bhi CSV upload karo — ye app khud clean karega, charts banayega, aur AI insights dega.")

# -------------------------------------------------------------
# STEP 2: Sidebar inputs (API key + file upload)
# -------------------------------------------------------------
st.sidebar.header("Settings")
groq_api_key = st.sidebar.text_input("Enter your Groq API key", type="password")
uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

# Stop here until a file is uploaded
if uploaded_file is None:
    st.info("👈 Sidebar se ek CSV file upload karo shuru karne ke liye.")
    st.stop()

# -------------------------------------------------------------
# STEP 3: Load data
# -------------------------------------------------------------
df = pd.read_csv(uploaded_file, encoding="latin1")
st.subheader("1. Raw Data Preview")
st.dataframe(df.head())

original_shape = df.shape

# -------------------------------------------------------------
# STEP 4: Auto-clean the data
# -------------------------------------------------------------
st.subheader("2. Auto-Cleaning Report")

missing_before = df.isnull().sum().sum()
df = df.drop_duplicates()  # remove duplicate rows

# Fill missing values: numeric -> median, text -> mode
for col in df.columns:
    if df[col].dtype in ["int64", "float64"]:
        df[col] = df[col].fillna(df[col].median())
    else:
        if df[col].isnull().any():
            mode_val = df[col].mode()
            if not mode_val.empty:
                df[col] = df[col].fillna(mode_val[0])

st.write(f"Original shape: {original_shape} → After cleaning: {df.shape}")
st.write(f"Missing values filled: {missing_before}")

# -------------------------------------------------------------
# STEP 5: Auto-detect column types
# -------------------------------------------------------------
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

# Try to detect date columns automatically (by name or by parsing)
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

st.write(f"Numeric columns detected: {numeric_cols}")
st.write(f"Categorical columns detected: {categorical_cols}")
st.write(f"Date columns detected: {date_cols}")

# -------------------------------------------------------------
# STEP 6: Summary statistics
# -------------------------------------------------------------
st.subheader("3. Summary Statistics")
if numeric_cols:
    st.dataframe(df[numeric_cols].describe())
else:
    st.write("No numeric columns found to summarize.")

# -------------------------------------------------------------
# STEP 7: Auto-generate charts
# -------------------------------------------------------------
st.subheader("4. Auto-Generated Charts")

# Histograms for up to 3 numeric columns
for col in numeric_cols[:3]:
    fig, ax = plt.subplots()
    sns.histplot(df[col], kde=True, ax=ax)
    ax.set_title(f"Distribution of {col}")
    st.pyplot(fig)

# Bar charts for up to 3 categorical columns (top 10 categories each)
for col in categorical_cols[:3]:
    fig, ax = plt.subplots()
    df[col].value_counts().head(10).plot(kind="bar", ax=ax)
    ax.set_title(f"Top categories in {col}")
    st.pyplot(fig)

# Trend line if a date column + numeric column both exist
if date_cols and numeric_cols:
    date_col = date_cols[0]
    num_col = numeric_cols[0]
    trend = df.groupby(df[date_col].dt.to_period("M"))[num_col].sum()
    fig, ax = plt.subplots()
    trend.plot(kind="line", marker="o", ax=ax)
    ax.set_title(f"{num_col} trend over time")
    st.pyplot(fig)

# Correlation heatmap if 2+ numeric columns
if len(numeric_cols) >= 2:
    fig, ax = plt.subplots()
    sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", ax=ax)
    ax.set_title("Correlation Heatmap")
    st.pyplot(fig)

# -------------------------------------------------------------
# STEP 8: Build a text summary of the data (to send to AI)
# -------------------------------------------------------------
summary_parts = [f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns."]

if numeric_cols:
    summary_parts.append("Numeric column stats:\n" + df[numeric_cols].describe().to_string())

for col in categorical_cols[:5]:
    summary_parts.append(f"Top values in '{col}':\n" + df[col].value_counts().head(5).to_string())

if date_cols and numeric_cols:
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
        st.error("Pehle sidebar mein apna Groq API key daalo.")
    else:
        with st.spinner("AI insights generate ho rahe hain..."):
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
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
            )

            ai_text = response.choices[0].message.content
            st.success("Insights ready!")
            st.markdown(ai_text)
else:
    st.info("Button dabao upar 'Generate AI Insights' — AI tumhara analysis padh ke insights dega.")
