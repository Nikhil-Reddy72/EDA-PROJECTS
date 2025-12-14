import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from scipy.stats import spearmanr
from sklearn.preprocessing import LabelEncoder

# ================= CONFIG =================
st.set_page_config("Simple Automated EDA", "📊", layout="wide")

# ================= HERO =================
st.markdown("""
<style>
.hero{text-align:center;padding:3rem 1rem}
.hero h1{font-size:3rem;font-weight:800}
.hero p{font-size:1.2rem;color:#9aa0a6;max-width:700px;margin:auto}
.hero span{color:#ff4b4b}
</style>
<div class="hero">
<h1>📊 A faster way to <span>analyze data</span></h1>
<p>Automated Exploratory Data Analysis for any CSV dataset — beginner friendly.</p>
</div>
""", unsafe_allow_html=True)

# ================= UPLOAD =================
file = st.file_uploader("📂 Upload CSV file", type="csv")
if not file:
    st.info("Upload a CSV file to start")
    st.stop()

df = pd.read_csv(file)
st.success("File loaded successfully!")

num_cols = df.select_dtypes(include=np.number).columns.tolist()
cat_cols = df.select_dtypes(include="object").columns.tolist()

# ================= OVERVIEW =================
st.subheader("✅ Dataset Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", df.shape[0])
c2.metric("Columns", df.shape[1])
c3.metric("Duplicates", df.duplicated().sum())
c4.metric("Missing", df.isnull().sum().sum())

st.dataframe(df.head())

# ================= MISSING VALUES =================
st.subheader("❓ Missing Values Analysis")

miss = df.isnull().sum()
miss = miss[miss > 0]

if miss.empty:
    st.success("No missing values found")
else:
    st.dataframe(miss.reset_index(name="Missing Count"))

    if st.checkbox("Show Missing heatmap"):
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.heatmap(df.isnull(), cbar=False, ax=ax)
        st.pyplot(fig)

    if st.checkbox("Fill Missing Values"):
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
        df[cat_cols] = df[cat_cols].fillna("Unknown")
        st.success("Missing values handled")

# ================= STATISTICAL ANALYSIS =================
st.subheader("📐 Statistical Analysis")

if num_cols:
    col = st.selectbox("Select Numeric Column", num_cols)

    c1, c2, c3 = st.columns(3)
    c1.metric("Mean", round(df[col].mean(), 2))
    c2.metric("Median", round(df[col].median(), 2))
    c3.metric("Std Dev", round(df[col].std(), 2))

    c4, c5, c6 = st.columns(3)
    c4.metric("Min", df[col].min())
    c5.metric("Max", df[col].max())
    c6.metric("IQR", round(df[col].quantile(.75) - df[col].quantile(.25), 2))

# ================= UNIVARIATE =================
st.subheader("📊 Univariate Analysis")

if num_cols:
    n = st.selectbox("Numeric Feature", num_cols, key="uni")
    fig, ax = plt.subplots()
    sns.histplot(df[n].dropna(), kde=True, ax=ax)
    st.pyplot(fig)

if cat_cols:
    c = st.selectbox("Categorical Feature", cat_cols)
    st.bar_chart(df[c].value_counts().head(10))

# ================= GROUP-WISE STATISTICS (REPLACEMENT) =================
st.subheader("📊 Group-wise Statistical Analysis")

if num_cols and cat_cols:
    num = st.selectbox("Numeric Column", num_cols, key="grp_num")
    cat = st.selectbox("Categorical Column", cat_cols, key="grp_cat")

    grouped = (
        df.groupby(cat)[num]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
        .round(2)
    )

    st.dataframe(grouped)

    fig = px.bar(grouped, x=cat, y="mean",
                 title=f"Mean {num} by {cat}")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.warning("Need numeric and categorical columns")

# ================= CORRELATION =================
st.subheader("🔥 Correlation Matrix")

if len(num_cols) > 1:
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# ================= TARGET CORRELATION =================
st.subheader("🎯 Target Feature Correlation")

target = st.selectbox("Select Target Column", df.columns)
enc = df.copy()

for c in enc.select_dtypes(include="object"):
    enc[c] = LabelEncoder().fit_transform(enc[c].astype(str))

corr = [
    (c, spearmanr(enc[target], enc[c])[0])
    for c in enc.columns if c != target
]

st.dataframe(
    pd.DataFrame(corr, columns=["Feature", "Spearman Correlation"])
    .sort_values("Spearman Correlation", ascending=False)
)

# ================= OUTLIERS =================
st.subheader("🚨 Outlier Detection (IQR)")

if num_cols:
    o = st.selectbox("Select Numeric Column", num_cols, key="out")
    q1, q3 = df[o].quantile([.25, .75])
    iqr = q3 - q1
    out = df[(df[o] < q1 - 1.5*iqr) | (df[o] > q3 + 1.5*iqr)]

    st.write("Outliers Count:", out.shape[0])
    st.dataframe(out.head(30))

# ================= DOWNLOAD =================
st.download_button(
    "⬇ Download Processed CSV",
    df.to_csv(index=False),
    "processed_data.csv",
    "text/csv"
)