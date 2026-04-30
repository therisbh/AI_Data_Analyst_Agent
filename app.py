import os
import streamlit as st
import pandas as pd

from src.data_loader import load_csv, get_basic_info
from src.profiler import profile_data
from src.tools import set_dataframe
from src.agent import build_agent

st.set_page_config(page_title="AI Data Analyst Agent", layout="wide")

st.title("AI Data Analyst Agent")
st.caption("Upload any CSV and analyze it with LangChain Agents, Pandas, and RAG")

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = load_csv(uploaded_file)
    set_dataframe(df)

    # ── Reset chart when a new file is uploaded ──────────────────────────────
    if "last_file" not in st.session_state or st.session_state.last_file != uploaded_file.name:
        st.session_state.last_file = uploaded_file.name
        if os.path.exists("uploads/chart.png"):
            os.remove("uploads/chart.png")

    basic_info = get_basic_info(df)
    profile = profile_data(df)

    # ── Sidebar ───────────────────────────────────────────────────────────────
    st.sidebar.header("Dataset Overview")
    st.sidebar.write(f"Rows: {basic_info['rows']}")
    st.sidebar.write(f"Columns: {basic_info['columns']}")
    st.sidebar.write(f"Duplicate Rows: {profile['duplicate_rows']}")

    # Dynamically show detected columns
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    st.sidebar.subheader("Detected Columns")
    if numeric_cols:
        st.sidebar.write(f"**Numeric ({len(numeric_cols)}):** {', '.join(numeric_cols[:6])}")
    if cat_cols:
        st.sidebar.write(f"**Categorical ({len(cat_cols)}):** {', '.join(cat_cols[:6])}")

    # Dynamically generate sample questions from actual column names
    st.sidebar.subheader("Try asking:")
    if numeric_cols:
        st.sidebar.markdown(f"- Average {numeric_cols[0]} by {cat_cols[0] if cat_cols else 'group'}")
        st.sidebar.markdown(f"- Histogram of {numeric_cols[0]}")
        st.sidebar.markdown(f"- Detect outliers in {numeric_cols[0]}")
    if cat_cols:
        st.sidebar.markdown(f"- Segment by {cat_cols[0]}")
    st.sidebar.markdown("- Data quality report")
    st.sidebar.markdown("- Predict target column")
    st.sidebar.markdown("- Show correlation heatmap")

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["Preview", "Profiling", "Ask AI"])

    with tab1:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(10))

    with tab2:
        st.subheader("Basic Information")
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Rows:** {basic_info['rows']}")
            st.write(f"**Columns:** {basic_info['columns']}")
            st.write("**Column Names:**")
            st.write(basic_info["column_names"])
        with col2:
            st.subheader("Column Data Types")
            st.json(basic_info["dtypes"])

        st.divider()
        st.subheader("Missing Values")
        st.json(profile["missing_values"])

    with tab3:
        st.subheader("Ask AI Data Analyst")
        user_query = st.text_input("Ask a question about your dataset")

        if user_query:
            with st.spinner("Thinking..."):

                # Clear previous chart before each new query
                if os.path.exists("uploads/chart.png"):
                    os.remove("uploads/chart.png")

                agent_executor = build_agent()
                try:
                    response_dict = agent_executor.invoke({"input": user_query})

                    st.write("### AI Analyst Response")
                    st.write(response_dict["output"])

                    # Only show chart if this query actually asked for one
                    chart_keywords = [
                        "chart", "plot", "histogram", "heatmap",
                        "boxplot", "box plot", "distribution",
                        "visuali", "graph", "show"
                    ]
                    if any(kw in user_query.lower() for kw in chart_keywords):
                        if os.path.exists("uploads/chart.png"):
                            st.image("uploads/chart.png", caption="Generated Chart")

                except Exception as e:
                    st.error(f"An error occurred: {e}")