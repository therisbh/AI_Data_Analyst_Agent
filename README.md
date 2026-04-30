# 🤖 AI Data Analyst Agent

An intelligent, agentic data analysis system that lets you upload **any CSV file** and analyze it using natural language. Powered by LangChain ReAct agent, OpenAI, FAISS-based RAG, and an interactive Streamlit UI.

---

## 📸 Demo

> Upload any CSV → Ask questions in plain English → Get instant analysis, charts, and ML predictions.

---

## ✨ Features

- 🧠 **LangChain ReAct Agent** — reasons step-by-step and chains tools automatically
- 📊 **13 Analytical Tools** — from basic stats to ML-powered churn prediction
- 🔍 **Smart Pandas Tool** — flexible natural-language queries on any column
- 📈 **Advanced Charts** — histograms, boxplots, heatmaps, bar charts via Seaborn
- 🤖 **ML Prediction** — Random Forest classifier with auto-detection of target column
- 🏥 **Data Quality Audit** — missing values, duplicates, type mismatches
- 📚 **RAG Knowledge Base** — FAISS vector store for business glossary and KPI definitions
- 💡 **LLM-Generated Questions** — sidebar suggestions auto-generated from your dataset's columns
- 🌐 **Generalized** — works with any CSV, not just one fixed dataset

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| LLM | OpenAI GPT-3.5 / GPT-4 |
| Agent Framework | LangChain ReAct Agent |
| Vector Store | FAISS |
| Embeddings | OpenAI Embeddings |
| ML | scikit-learn (Random Forest) |
| Stats | scipy, numpy |
| Visualization | Matplotlib, Seaborn |
| UI | Streamlit |
| Data | Pandas |

---

## 📁 Project Structure

```
ai-data-analyst-agent/
│
├── app.py                        # Streamlit UI — main entry point
│
├── src/
│   ├── agent.py                  # LangChain ReAct agent builder
│   ├── tools.py                  # All 13 analytical tools
│   ├── prompts.py                # System prompt for the agent
│   ├── rag.py                    # FAISS vector store loader
│   ├── data_loader.py            # CSV loader and basic info extractor
│   └── profiler.py               # Data profiling (missing values, duplicates)
│
├── knowledge_base/
│   ├── business_glossary.md      # Business term definitions
│   ├── column_dictionary.md      # Column-level descriptions
│   └── kpi_guide.md              # KPI definitions and benchmarks
│
├── vector_store/                 # Auto-generated FAISS index
├── uploads/                      # Temp storage for uploaded CSV and charts
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/ai-data-analyst-agent.git
cd ai-data-analyst-agent
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up environment variables
Create a `.env` file in the project root:
```env
OPENAI_API_KEY=your_openai_api_key_here
```

### 5. Build the RAG knowledge base
```bash
python build_vector_store.py
```

### 6. Run the app
```bash
streamlit run app.py
```

---

## 🧰 All 13 Tools

| # | Tool | What It Does |
|---|------|-------------|
| 1 | **Schema Tool** | Shows columns, data types, row count |
| 2 | **Summary Tool** | Descriptive stats — mean, std, min, max |
| 3 | **Missing Values Tool** | Null count per column |
| 4 | **Data Query Tool** | Dynamic KPI calculations on any column |
| 5 | **Business Context Tool** | RAG-powered glossary and KPI lookups |
| 6 | **Chart Tool** | Basic bar charts |
| 7 | **Smart Pandas Tool** | Natural-language queries — groupby, filter, sort, correlate |
| 8 | **Outlier Detection Tool** | IQR + Z-score outlier analysis |
| 9 | **Segment Analysis Tool** | Per-segment metric breakdown |
| 10 | **Advanced Chart Tool** | Histograms, boxplots, heatmaps, bar charts |
| 11 | **Churn Prediction Tool** | Random Forest with auto-detected target column |
| 12 | **Data Quality Tool** | Full audit — completeness, uniqueness, duplicates |
| 13 | **Trend Analysis Tool** | Skewness, kurtosis, T-test comparison |

---

## 💬 Example Questions You Can Ask

**Exploration**
```
What columns does this dataset have?
Give me a statistical summary of all columns.
Show correlation between all numeric columns.
```

**Data Quality**
```
Are there any missing values?
Generate a data quality report.
Detect outliers in MonthlyCharges.
```

**Segmentation & KPIs**
```
Segment by Contract type.
Average MonthlyCharges by InternetService.
What is the churn rate?
```

**Charts**
```
Show a histogram of MonthlyCharges.
Boxplot of tenure.
Show a correlation heatmap.
Churn by PaymentMethod chart.
```

**Machine Learning**
```
Predict the target column.
Which features predict churn the most?
Run the churn prediction model.
```

---

## 🔄 How It Works

```
User Question
     │
     ▼
LangChain ReAct Agent  ←──  System Prompt (prompts.py)
     │
     ├── Thinks: which tool(s) do I need?
     ├── Calls tool(s) from tools.py
     ├── Observes result
     └── Repeats if needed
     │
     ▼
Final Answer → Streamlit UI
     │
     └── If chart requested → displays chart image
```

---

## 📝 Adding Your Own Knowledge Base

To customize the RAG knowledge base for your dataset:

1. Add `.md` files to the `knowledge_base/` folder
2. Describe your columns, business terms, and KPIs
3. Re-run `python build_vector_store.py` to rebuild the FAISS index

If no knowledge base exists, the agent will gracefully inform the user instead of crashing.


