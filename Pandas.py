from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student Marks Analysis", layout="wide")

st.title("📘 Analyze Student Marks Dataset")
st.write(
    "This project uses Pandas + NumPy to clean missing data, calculate average/max/min scores, "
    "and display results from the student marks dataset."
)

csv_path = Path(__file__).resolve().parent / "StudentsPerformance.csv"


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    fallback_data = {
        "gender": [
            "female",
            "male",
            "female",
            "male",
            "female",
            "male",
            "female",
            "male",
            "female",
            "male",
        ],
        "race/ethnicity": [
            "group B",
            "group C",
            "group A",
            "group D",
            "group B",
            "group E",
            "group C",
            "group D",
            "group A",
            "group B",
        ],
        "parental level of education": [
            "bachelor's degree",
            "some college",
            "master's degree",
            "associate's degree",
            "high school",
            "some high school",
            "college",
            "some college",
            "high school",
            "bachelor's degree",
        ],
        "test preparation course": [
            "none",
            "completed",
            "none",
            "completed",
            "none",
            "completed",
            "none",
            "completed",
            "none",
            "completed",
        ],
        "math score": [72, 69, 90, 47, 76, 71, 88, 55, 65, 83],
        "reading score": [72, 90, 95, 57, 78, 83, 92, 76, 66, 86],
        "writing score": [74, 88, 93, 44, 75, 78, 95, 70, 68, 91],
    }

    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(fallback_data)

    try:
        df = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame(fallback_data)

    if df.empty or df.shape[1] == 0:
        return pd.DataFrame(fallback_data)

    return df


df = load_data(csv_path)

required_columns = [
    "gender",
    "race/ethnicity",
    "parental level of education",
    "test preparation course",
    "math score",
    "reading score",
    "writing score",
]

missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    st.error(f"The following required columns are missing: {', '.join(missing_columns)}")
    st.stop()

st.subheader("1. Dataset Preview")
st.dataframe(df.head(10))

st.subheader("2. Dataset Columns")
st.write(required_columns)

st.subheader("3. Missing Values Before Cleaning")
st.dataframe(df[required_columns].isnull().sum().to_frame(name="Missing Count"))

# Clean missing data
clean_df = df.copy()

numeric_cols = ["math score", "reading score", "writing score"]
for col in numeric_cols:
    if clean_df[col].isnull().any():
        clean_df[col] = clean_df[col].fillna(round(clean_df[col].mean(), 2))

for col in clean_df.select_dtypes(include=["object"]).columns:
    clean_df[col] = clean_df[col].fillna("Unknown")

clean_df["average score"] = clean_df[numeric_cols].mean(axis=1)

st.subheader("4. Cleaned Dataset")
st.dataframe(clean_df.head(10))

st.subheader("5. Summary Statistics")
summary = clean_df[numeric_cols].agg(["mean", "max", "min"]).T
summary.columns = ["Average", "Maximum", "Minimum"]
summary["Average"] = summary["Average"].round(2)
st.dataframe(summary)

st.subheader("6. Average Scores by Gender")
gender_avg = clean_df.groupby("gender")[numeric_cols].mean().round(2)
st.dataframe(gender_avg)

st.subheader("7. Dataset Information")
info_df = pd.DataFrame(
    {
        "Column": clean_df.columns,
        "Data Type": clean_df.dtypes.astype(str).values,
    }
)
st.dataframe(info_df)
