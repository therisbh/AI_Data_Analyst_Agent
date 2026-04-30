import io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from langchain_core.tools import Tool
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

from src.rag import retrieve_context


# ─── Global state ────────────────────────────────────────────────────────────
CURRENT_DF = None


def set_dataframe(df):
    global CURRENT_DF
    CURRENT_DF = df


def get_dataframe():
    return CURRENT_DF


# ─── EXISTING TOOLS (unchanged) ──────────────────────────────────────────────

def schema_tool(_: str) -> str:
    df = get_dataframe()
    return f"Columns: {list(df.columns)}\nRows: {df.shape[0]}"


def summary_tool(_: str) -> str:
    df = get_dataframe()
    return df.describe(include="all").to_string()


def missing_tool(_: str) -> str:
    df = get_dataframe()
    return df.isnull().sum().to_string()


def query_tool(query: str) -> str:
    """Dynamic KPI calculator — works on any numeric column."""
    df = get_dataframe()
    q = query.lower()

    # Detect "average X" pattern
    for col in df.select_dtypes(include="number").columns:
        if col.lower() in q and ("average" in q or "mean" in q):
            return f"Average {col}: {df[col].mean():.2f}"

    # Detect "X rate" for binary/boolean columns
    for col in df.columns:
        if col.lower() in q and "rate" in q:
            if df[col].dtype == object:
                top_val = df[col].value_counts().index[0]
                rate = (df[col] == top_val).mean() * 100
                return f"{col} rate ({top_val}): {rate:.2f}%"
            else:
                rate = df[col].mean() * 100
                return f"{col} rate: {rate:.2f}%"

    # Detect "total X" for numeric columns
    for col in df.select_dtypes(include="number").columns:
        if col.lower() in q and "total" in q:
            return f"Total {col}: {df[col].sum():.2f}"

    return smart_pandas_tool(query)  # fallback to smart tool


def rag_tool(query: str) -> str:
    return retrieve_context(query)


def chart_tool(query: str) -> str:
    """Redirect all chart requests to the advanced chart tool."""
    return advanced_chart_tool(query)


# ─── NEW TOOL 1: Smart Pandas Query Tool ─────────────────────────────────────
def smart_pandas_tool(query: str) -> str:
    """
    Executes natural-language style pandas operations safely.
    Supports: groupby, filter, sort, count, value_counts, correlation.
    """
    df = get_dataframe()
    q = query.lower().strip()

    try:
        # Value counts
        if "value counts" in q or "distribution of" in q:
            for col in df.columns:
                if col.lower() in q:
                    result = df[col].value_counts()
                    return f"Value counts for '{col}':\n{result.to_string()}"

        # Group-by average
        if "average" in q and "by" in q:
            parts = q.split("by")
            metric_part = parts[0].replace("average", "").strip()
            group_part = parts[1].strip()
            metric_col = next((c for c in df.columns if c.lower() in metric_part), None)
            group_col = next((c for c in df.columns if c.lower() in group_part), None)
            if metric_col and group_col:
                result = df.groupby(group_col)[metric_col].mean().round(2)
                return f"Average {metric_col} by {group_col}:\n{result.to_string()}"

        # Top N rows by column
        if "top" in q:
            import re
            n_match = re.search(r"top\s+(\d+)", q)
            n = int(n_match.group(1)) if n_match else 5
            for col in df.columns:
                if col.lower() in q:
                    result = df.nlargest(n, col)[[col] + [c for c in df.columns if c != col][:3]]
                    return f"Top {n} rows by '{col}':\n{result.to_string()}"

        # Correlation
        if "correlat" in q:
            numeric_df = df.select_dtypes(include="number")
            corr = numeric_df.corr().round(3)
            return f"Correlation matrix:\n{corr.to_string()}"

        # Filter equals
        if "where" in q or "filter" in q:
            for col in df.columns:
                if col.lower() in q:
                    unique_vals = df[col].unique()
                    for val in unique_vals:
                        if str(val).lower() in q:
                            filtered = df[df[col] == val]
                            return f"Filtered data where {col}=={val}: {len(filtered)} rows\n{filtered.head(5).to_string()}"

        # Count by group
        if "count" in q and "by" in q:
            parts = q.split("by")
            group_part = parts[1].strip()
            group_col = next((c for c in df.columns if c.lower() in group_part), None)
            if group_col:
                result = df.groupby(group_col).size().sort_values(ascending=False)
                return f"Count by {group_col}:\n{result.to_string()}"

        return f"Could not parse query: '{query}'. Try phrases like 'average X by Y', 'top 10 by Z', 'distribution of W', 'correlation'."

    except Exception as e:
        return f"Error executing query: {str(e)}"


# ─── NEW TOOL 2: Outlier Detection Tool ──────────────────────────────────────
def outlier_tool(column_name: str) -> str:
    """
    Detects outliers in a numeric column using IQR and Z-score methods.
    Input: column name (e.g., 'MonthlyCharges')
    """
    df = get_dataframe()
    col = column_name.strip()

    # fuzzy match
    matched = next((c for c in df.columns if c.lower() == col.lower()), None)
    if not matched:
        return f"Column '{col}' not found. Available columns: {list(df.columns)}"

    if not pd.api.types.is_numeric_dtype(df[matched]):
        return f"Column '{matched}' is not numeric. Outlier detection requires a numeric column."

    series = df[matched].dropna()

    # IQR method
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    iqr_outliers = series[(series < Q1 - 1.5 * IQR) | (series > Q3 + 1.5 * IQR)]

    # Z-score method
    z_scores = np.abs(stats.zscore(series))
    z_outliers = series[z_scores > 3]

    result = (
        f"Outlier Analysis for '{matched}':\n"
        f"  Total rows: {len(series)}\n"
        f"  Mean: {series.mean():.2f}, Std: {series.std():.2f}\n"
        f"  Q1: {Q1:.2f}, Q3: {Q3:.2f}, IQR: {IQR:.2f}\n\n"
        f"  IQR Method (1.5×IQR rule):\n"
        f"    Outliers found: {len(iqr_outliers)}\n"
        f"    Range: below {Q1 - 1.5*IQR:.2f} or above {Q3 + 1.5*IQR:.2f}\n"
        f"    Sample outlier values: {sorted(iqr_outliers.values.tolist())[:5]}\n\n"
        f"  Z-score Method (|z| > 3):\n"
        f"    Outliers found: {len(z_outliers)}\n"
        f"    Sample outlier values: {sorted(z_outliers.values.tolist())[:5]}\n\n"
        f"  Recommendation: {'High outlier presence — consider capping or investigation.' if len(iqr_outliers) > len(series)*0.05 else 'Outlier count is within acceptable range.'}"
    )
    return result


# ─── NEW TOOL 3: Segment Analysis Tool ───────────────────────────────────────
def segment_tool(query: str) -> str:
    """
    Segments dataset by a categorical column and computes key metrics per segment.
    Input: column name to segment by (e.g., 'Contract' or 'PaymentMethod')
    """
    df = get_dataframe()
    col = query.strip()

    matched = next((c for c in df.columns if c.lower() == col.lower()), None)
    if not matched:
        return f"Column '{col}' not found. Available columns: {list(df.columns)}"

    if df[matched].nunique() > 20:
        return f"Column '{matched}' has {df[matched].nunique()} unique values — too many for segment analysis. Use a column with fewer categories."

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    result_lines = [f"Segment Analysis by '{matched}':"]
    result_lines.append(f"  Segments found: {df[matched].nunique()}\n")

    group = df.groupby(matched)

    for seg_val, seg_df in group:
        result_lines.append(f"  [{seg_val}] — {len(seg_df)} rows ({100*len(seg_df)/len(df):.1f}%)")
        for nc in numeric_cols[:4]:  # limit to 4 numeric columns
            result_lines.append(f"    Avg {nc}: {seg_df[nc].mean():.2f}")

        # Churn rate if applicable
        binary_cols = [c for c in df.columns if df[c].nunique() == 2 and c != matched]
        for bc in binary_cols[:2]:
            top_val = df[bc].value_counts().index[0]
            rate = (seg_df[bc] == top_val).mean() * 100
            result_lines.append(f"    {bc} ({top_val}) rate: {rate:.1f}%")
        result_lines.append("")

    return "\n".join(result_lines)


# ─── NEW TOOL 4: Advanced Chart Tool ─────────────────────────────────────────
def advanced_chart_tool(query: str) -> str:
    """
    Generates advanced charts. Supports:
    - 'histogram of <column>'
    - 'boxplot of <column>'
    - 'heatmap'
    - 'churn by <column>'
    - 'distribution of <column>'
    """
    df = get_dataframe()
    q = query.lower().strip()
    chart_path = "uploads/chart.png"

    try:
        sns.set_theme(style="whitegrid")

        # Correlation heatmap
        if "heatmap" in q or "correlation" in q:
            numeric_df = df.select_dtypes(include="number")
            fig, ax = plt.subplots(figsize=(10, 7))
            sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
            ax.set_title("Correlation Heatmap")
            plt.tight_layout()
            plt.savefig(chart_path)
            plt.close()
            return f"Heatmap saved: {chart_path}"

        # Histogram
        if "histogram" in q or "distribution" in q:
            for col in df.columns:
                if col.lower() in q:
                    if pd.api.types.is_numeric_dtype(df[col]):
                        fig, ax = plt.subplots()
                        sns.histplot(df[col].dropna(), kde=True, ax=ax)
                        ax.set_title(f"Distribution of {col}")
                        plt.tight_layout()
                        plt.savefig(chart_path)
                        plt.close()
                        return f"Histogram saved: {chart_path}"

        # Boxplot
        if "boxplot" in q or "box plot" in q:
            for col in df.columns:
                if col.lower() in q:
                    if pd.api.types.is_numeric_dtype(df[col]):
                        fig, ax = plt.subplots()
                        if "Churn" in df.columns:
                            sns.boxplot(x="Churn", y=col, data=df, ax=ax)
                        else:
                            sns.boxplot(y=df[col].dropna(), ax=ax)
                        ax.set_title(f"Boxplot of {col}")
                        plt.tight_layout()
                        plt.savefig(chart_path)
                        plt.close()
                        return f"Boxplot saved: {chart_path}"

        # Churn by any column
        if "churn by" in q and "Churn" in df.columns:
            for col in df.columns:
                if col.lower() in q and col != "Churn":
                    churn_data = df.groupby(col)["Churn"].apply(lambda x: (x == "Yes").mean() * 100)
                    fig, ax = plt.subplots(figsize=(8, 5))
                    churn_data.sort_values().plot(kind="barh", ax=ax, color="tomato")
                    ax.set_title(f"Churn Rate by {col}")
                    ax.set_xlabel("Churn Rate (%)")
                    plt.tight_layout()
                    plt.savefig(chart_path)
                    plt.close()
                    return f"Chart saved: {chart_path}"

        return (
            "Chart type not recognised. Try:\n"
            "  - 'histogram of MonthlyCharges'\n"
            "  - 'boxplot of tenure'\n"
            "  - 'heatmap'\n"
            "  - 'churn by PaymentMethod'"
        )

    except Exception as e:
        return f"Chart generation error: {str(e)}"


# NEW TOOL 5: Churn Prediction Tool 
def churn_prediction_tool(query: str) -> str:
    """
    Train a Random Forest classifier on any binary target column.
    Input: target column name (e.g., 'Churn') or leave blank to auto-detect.
    """
    df = get_dataframe()
    q = query.strip()

    # Auto-detect binary target column
    target = None
    if q and q in df.columns:
        target = q
    else:
        # Find first binary column (2 unique values)
        for col in df.columns:
            if df[col].nunique() == 2:
                target = col
                break

    if not target:
        return (
            "Could not find a binary target column for prediction. "
            "Please specify a column name, e.g., 'Churn' or 'Fraud'."
        )

    try:
        model_df = df.copy()
        model_df[target] = LabelEncoder().fit_transform(model_df[target].astype(str))

        drop_cols = [c for c in model_df.columns if model_df[c].nunique() > 50 and model_df[c].dtype == object]
        model_df = model_df.drop(columns=drop_cols, errors="ignore")

        le = LabelEncoder()
        for col in model_df.select_dtypes(include="object").columns:
            if col != target:
                model_df[col] = le.fit_transform(model_df[col].astype(str))

        for col in model_df.columns:
            model_df[col] = pd.to_numeric(model_df[col], errors="coerce")

        model_df = model_df.dropna()
        X = model_df.drop(columns=[target])
        y = model_df[target]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        labels = [f"Class 0", f"Class 1"]
        report = classification_report(y_test, y_pred, target_names=labels)

        importances = pd.Series(clf.feature_importances_, index=X.columns)
        top_features = importances.sort_values(ascending=False).head(8)

        return (
            f"Prediction Model — Target: '{target}'\n"
            f"{'='*40}\n"
            f"Training rows: {len(X_train)} | Test rows: {len(X_test)}\n\n"
            f"Classification Report:\n{report}\n"
            f"Top Predictors:\n{top_features.round(4).to_string()}\n\n"
            f"Insight: '{top_features.index[0]}' is the strongest predictor."
        )

    except Exception as e:
        return f"Model training error: {str(e)}"


# ─── NEW TOOL 6: Data Quality Report Tool ────────────────────────────────────
def data_quality_tool(_: str) -> str:
    """
    Generates a comprehensive data quality report covering:
    completeness, uniqueness, cardinality, and type consistency.
    """
    df = get_dataframe()
    total = len(df)
    lines = [f"Data Quality Report\n{'='*40}",
             f"Total Rows: {total} | Total Columns: {len(df.columns)}\n"]

    for col in df.columns:
        missing = df[col].isnull().sum()
        missing_pct = 100 * missing / total
        unique = df[col].nunique()
        dtype = df[col].dtype

        issues = []
        if missing_pct > 20:
            issues.append(f"HIGH missing ({missing_pct:.1f}%)")
        if unique == 1:
            issues.append("CONSTANT — zero variance")
        if unique == total and dtype == object:
            issues.append("Possible ID column")
        if dtype == object:
            try:
                pd.to_numeric(df[col])
                issues.append("Stored as string but numeric")
            except:
                pass

        status = "⚠ " + " | ".join(issues) if issues else "✓ OK"
        lines.append(
            f"  {col:<30} dtype={str(dtype):<12} missing={missing_pct:.1f}%  "
            f"unique={unique}  {status}"
        )

    duplicates = df.duplicated().sum()
    lines.append(f"\nDuplicate Rows: {duplicates} ({100*duplicates/total:.2f}%)")
    lines.append(
        "\nOverall Health: " +
        ("GOOD — no major issues detected." if duplicates == 0 and df.isnull().sum().sum() == 0
         else "REVIEW NEEDED — see flagged columns above.")
    )

    return "\n".join(lines)


# ─── NEW TOOL 7: Trend Analysis Tool ─────────────────────────────────────────
def trend_tool(query: str) -> str:
    """
    Detects trends and patterns in numeric columns.
    Input: column name (e.g., 'tenure' or 'MonthlyCharges')
    """
    df = get_dataframe()
    col = query.strip()
    matched = next((c for c in df.columns if c.lower() == col.lower()), None)

    if not matched:
        return f"Column '{col}' not found. Available: {list(df.columns)}"

    if not pd.api.types.is_numeric_dtype(df[matched]):
        return f"'{matched}' is not numeric."

    series = df[matched].dropna()
    skewness = series.skew()
    kurt = series.kurtosis()
    cv = series.std() / series.mean() if series.mean() != 0 else 0

    percentiles = series.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(2).to_dict()

    distribution_shape = (
        "Right-skewed (long tail on high end)" if skewness > 0.5 else
        "Left-skewed (long tail on low end)" if skewness < -0.5 else
        "Approximately symmetric"
    )

    spread = (
        "High variability (CV > 1)" if cv > 1 else
        "Moderate variability (0.5 < CV ≤ 1)" if cv > 0.5 else
        "Low variability (CV ≤ 0.5)"
    )

    result = (
        f"Trend & Distribution Analysis: '{matched}'\n"
        f"{'='*40}\n"
        f"  Count: {len(series)}\n"
        f"  Mean: {series.mean():.2f}  |  Median: {series.median():.2f}  |  Std: {series.std():.2f}\n"
        f"  Min: {series.min():.2f}  |  Max: {series.max():.2f}\n"
        f"  Skewness: {skewness:.3f}  ({distribution_shape})\n"
        f"  Kurtosis: {kurt:.3f}\n"
        f"  Coeff of Variation: {cv:.3f}  ({spread})\n"
        f"  Percentiles: {percentiles}\n"
    )

    binary_cols = [c for c in df.columns if df[c].nunique() == 2]
    if binary_cols:
        bc = binary_cols[0]
        groups = df[bc].unique()
        g1 = df[df[bc] == groups[0]][matched].dropna()
        g2 = df[df[bc] == groups[1]][matched].dropna()
        t_stat, p_val = stats.ttest_ind(g1, g2)
        result += (
            f"\n  Comparison by '{bc}':\n"
            f"    {groups[0]} avg: {g1.mean():.2f}  |  {groups[1]} avg: {g2.mean():.2f}\n"
            f"    T-test p-value: {p_val:.4f} — "
            f"{'Significant difference (p<0.05)' if p_val < 0.05 else 'No significant difference'}\n"
        )

    return result


# ─── Tool Registry ────────────────────────────────────────────────────────────
def get_tools():
    return [
        # ── Original tools ──
        Tool(name="Schema Tool", func=schema_tool,
             description="Inspect dataset columns, schema, and row counts."),
        Tool(name="Summary Tool", func=summary_tool,
             description="Get statistical summary (mean, std, min, max) of all columns."),
        Tool(name="Missing Values Tool", func=missing_tool,
             description="Check missing/null values per column."),
        Tool(name="Data Query Tool", func=query_tool,
             description="Calculate basic KPIs: churn rate, average tenure, average monthly charges."),
        Tool(name="Business Context Tool", func=rag_tool,
             description="Retrieve business glossary, KPI definitions, and column meanings from knowledge base."),
        Tool(name="Chart Tool", func=chart_tool,
             description="Generate a basic bar chart for churn by contract type."),

        # ── New tools ──
        Tool(name="Smart Pandas Tool", func=smart_pandas_tool,
             description=(
                 "Run flexible natural-language pandas queries on the dataset. "
                 "Supports: 'average X by Y', 'top 10 by Z', 'distribution of W', "
                 "'count by X', 'correlation', 'filter where X equals Y'."
             )),
        Tool(name="Outlier Detection Tool", func=outlier_tool,
             description=(
                 "Detect outliers in a numeric column using IQR and Z-score methods. "
                 "Input: just the column name (e.g., 'MonthlyCharges')."
             )),
        Tool(name="Segment Analysis Tool", func=segment_tool,
             description=(
                 "Segment the dataset by a categorical column and compute key metrics "
                 "(averages, churn rate) per segment. Input: column name (e.g., 'Contract')."
             )),
        Tool(name="Advanced Chart Tool", func=advanced_chart_tool,
             description=(
                 "Generate advanced charts: 'histogram of <column>', 'boxplot of <column>', "
                 "'heatmap', 'churn by <column>'. Supports any column in the dataset."
             )),
        Tool(name="Churn Prediction Tool", func=churn_prediction_tool,
             description=(
                 "Train a Random Forest model to predict churn. Returns accuracy, "
                 "classification report, and top feature importances. No input needed."
             )),
        Tool(name="Data Quality Tool", func=data_quality_tool,
             description=(
                 "Generate a full data quality report: completeness, uniqueness, "
                 "type issues, duplicates. No input needed."
             )),
        Tool(name="Trend Analysis Tool", func=trend_tool,
             description=(
                 "Analyse distribution shape, skewness, spread, and (if Churn column exists) "
                 "compare churned vs retained customers. Input: column name (e.g., 'tenure')."
             )),
    ]