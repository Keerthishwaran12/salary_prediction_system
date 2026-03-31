"""
Salary Prediction System - Preprocessing Pipeline
Handles cleaning, encoding, feature engineering and scaling
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import joblib
import os

# ─────────────────────────────────────────────
# FEATURE DEFINITIONS
# ─────────────────────────────────────────────
CATEGORICAL_FEATURES = [
    'education_level', 'job_title', 'industry',
    'city', 'employment_type', 'company_size'
]

NUMERICAL_FEATURES = [
    'age', 'years_experience', 'skills_count',
    'certifications', 'performance_rating'
]

TARGET = 'salary'

EDUCATION_ORDER = {
    'High School': 0, 'Associate': 1,
    "Bachelor's": 2, "Master's": 3, 'PhD': 4
}


def load_data(filepath="data/salary_data.csv"):
    """Load raw dataset"""
    print(f"📂 Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    print(f"   Shape: {df.shape}")
    print(f"   Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    return df


def clean_data(df):
    """
    Step 1: Data Cleaning
    - Remove duplicates
    - Fix outliers
    - Handle invalid values
    """
    print("\n🧹 Cleaning data...")
    initial_shape = df.shape

    # Remove duplicates
    df = df.drop_duplicates()
    print(f"   Removed {initial_shape[0] - len(df)} duplicate rows")

    # Fix age outliers
    df = df[(df['age'] >= 18) & (df['age'] <= 70)]

    # Fix salary outliers (remove extreme outliers using IQR)
    Q1 = df['salary'].quantile(0.01)
    Q3 = df['salary'].quantile(0.99)
    df = df[(df['salary'] >= Q1) & (df['salary'] <= Q3)]

    # Fix experience (cap at 40 years)
    df['years_experience'] = df['years_experience'].clip(0, 40)

    # Fix skills_count
    df['skills_count'] = df['skills_count'].clip(0, 30)

    print(f"   Final shape after cleaning: {df.shape}")
    return df


def impute_missing(df):
    """
    Step 2: Handle Missing Values
    - Median imputation for numerical
    - Mode imputation for categorical
    """
    print("\n🔧 Imputing missing values...")

    # Numerical: median
    for col in ['years_experience', 'certifications', 'performance_rating']:
        missing_count = df[col].isnull().sum()
        if missing_count > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"   Filled {missing_count} missing in '{col}' with median={median_val:.2f}")

    # Categorical: mode
    for col in CATEGORICAL_FEATURES:
        missing_count = df[col].isnull().sum()
        if missing_count > 0:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"   Filled {missing_count} missing in '{col}' with mode='{mode_val}'")

    return df


def feature_engineer(df):
    """
    Step 3: Feature Engineering
    - Create interaction features
    - Ordinal encode education
    - Experience buckets
    """
    print("\n⚙️  Feature engineering...")

    # Ordinal encode education
    df['education_encoded'] = df['education_level'].map(EDUCATION_ORDER)

    # Experience buckets
    df['exp_bucket'] = pd.cut(
        df['years_experience'],
        bins=[-1, 1, 3, 7, 12, 20, 100],
        labels=['0-1yr', '1-3yr', '3-7yr', '7-12yr', '12-20yr', '20+yr']
    )

    # Age group
    df['age_group'] = pd.cut(
        df['age'],
        bins=[17, 25, 35, 45, 55, 100],
        labels=['21-25', '26-35', '36-45', '46-55', '55+']
    )

    # Interaction: experience × education
    df['exp_edu_interaction'] = df['years_experience'] * df['education_encoded']

    # Seniority score
    df['seniority_score'] = (
        df['years_experience'] * 0.5 +
        df['education_encoded'] * 2 +
        df['certifications'] * 0.5 +
        df['skills_count'] * 0.3
    )

    # Is senior role
    senior_titles = ['Cloud Architect', 'Machine Learning Engineer', 'Product Manager', 'Security Engineer']
    df['is_senior_role'] = df['job_title'].isin(senior_titles).astype(int)

    # Is tech industry
    df['is_tech'] = (df['industry'] == 'Technology').astype(int)

    # Is high cost city
    high_cost = ['San Francisco', 'New York', 'Seattle']
    df['is_high_cost_city'] = df['city'].isin(high_cost).astype(int)

    print(f"   Added features: education_encoded, exp_bucket, age_group,")
    print(f"                   exp_edu_interaction, seniority_score,")
    print(f"                   is_senior_role, is_tech, is_high_cost_city")
    return df


def build_preprocessing_pipeline():
    """
    Step 4: Build sklearn Pipeline
    """
    numerical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # Extend with engineered features
    extended_numerical = NUMERICAL_FEATURES + [
        'education_encoded', 'exp_edu_interaction', 'seniority_score',
        'is_senior_role', 'is_tech', 'is_high_cost_city'
    ]

    extended_categorical = [
        'job_title', 'industry', 'city',
        'employment_type', 'company_size', 'exp_bucket', 'age_group'
    ]

    preprocessor = ColumnTransformer(transformers=[
        ('num', numerical_pipeline, extended_numerical),
        ('cat', categorical_pipeline, extended_categorical)
    ], remainder='drop')

    return preprocessor, extended_numerical, extended_categorical


def preprocess_full_pipeline(df):
    """Run complete preprocessing"""
    df = clean_data(df)
    df = impute_missing(df)
    df = feature_engineer(df)

    # Convert exp_bucket and age_group to string for encoding
    df['exp_bucket'] = df['exp_bucket'].astype(str)
    df['age_group'] = df['age_group'].astype(str)

    return df


if __name__ == "__main__":
    df = load_data()
    df_clean = preprocess_full_pipeline(df)
    os.makedirs("data", exist_ok=True)
    df_clean.to_csv("data/salary_data_processed.csv", index=False)
    print(f"\n✅ Preprocessed data saved: data/salary_data_processed.csv")
    print(f"   Shape: {df_clean.shape}")
    print(f"\n📋 Columns: {list(df_clean.columns)}")