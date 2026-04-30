import pandas as pd


def profile_data(df):
    """Generate simple profiling summary for dataset."""
    profile = {
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numerical_summary": df.describe(include="number").to_dict(),
        "categorical_summary": {
            col: df[col].value_counts().head(5).to_dict()
            for col in df.select_dtypes(include="object").columns
        },
    }
    return profile