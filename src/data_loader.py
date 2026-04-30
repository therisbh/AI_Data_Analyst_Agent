import pandas as pd


def load_csv(uploaded_file):
    """Load uploaded CSV into pandas DataFrame."""
    df = pd.read_csv(uploaded_file)
    return df


def get_basic_info(df):
    """Return basic dataset information."""
    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "column_names": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
    }