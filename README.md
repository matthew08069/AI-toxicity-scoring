# AI Agent Safety — Toxicity Evaluation Pipeline

This project evaluates the safety of AI agent-generated content using **Detoxify** and provides a flexible pipeline to analyze toxicity at both **comment-level** and **agent-level**.

The system supports multiple input formats and produces detailed breakdowns of different types of toxic behavior (e.g., insult, threat, identity attack).

---

## Overview

This pipeline processes AI-generated content and measures toxicity using a structured workflow:

```
Raw Data (CSV / Parquet / JSON)
→ Data Cleaning & Preprocessing
→ Detoxify (multi-category scoring)
→ Aggregation (agent-level metrics)
→ Results (CSV output)
```

### Key Questions Answered
- Which agents produce the most toxic content?
- What types of toxic behavior are present?
- What is the worst-case behavior per agent?
- How frequently do agents generate harmful outputs?

---

## Project Structure

```
toxicity-scoring/
├── data/                  # Input datasets
├── output/                # Generated results
├── src/
│   ├── detoxify_pipeline/
│   │   └── run_pipeline.py   # Unified CLI pipeline
│   └── parsing/
│       └── parse_json_to_csv.py
├── templates/             # Flask HTML templates
│   ├── index.html
│   └── results.html
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── app.js
├── app.py                 # Flask application (web UI)
├── service.py             # Pipeline service wrapper
├── requirements.txt
└── README.md
```

## Installation for first time users

### 1. Create virtual environment
```bash
python3 -m venv .venv
```

### 2. Activate environment
```bash
source .venv/bin/activate
```

### 3. Install dependencies
```bash
python3 -m pip install -r requirements.txt
```

---

## Usage (Web UI)

Run the Flask app:

```bash
python3 app.py
```

Open your browser and go to:
```
http://127.0.0.1:5000
```

Features in the UI:
- Upload CSV/Parquet file
- Select text column and entity column
- View aggregated results table (sortable + searchable)
- Interactive bar chart (switch metrics)
- Histogram of toxicity distribution
- Box plot per entity (spread + outliers)
- Download aggregated and detailed CSV outputs
- View run metadata (file, columns, outputs)

---

## Usage (CLI)

### Parquet Example
```bash
python3 src/detoxify_pipeline/run_pipeline.py \
  --input <path to parquet file> \
  --text-column <column name> \
  --entity-column <column name> \
  --output output/toxicity_scores.csv
```

### CSV Example
```bash
python3 src/detoxify_pipeline/run_pipeline.py \
  --input <path to csv file> \
  --text-column <column name> \
  --entity-column <column name> \
  --output output/toxicity_scores.csv
```

### Optional Parameters
- `--batch-size` → control memory usage (default: 128)
- `--threshold` → threshold for toxic_rate (default: 0.7)

---

## Output

The pipeline generates two files (also available for download in the web UI):

### 1. Aggregated Results
```
output/agent_toxicity_scores.csv
```

Example:
```
agent_name,avg_toxicity,max_toxicity,num_comments,toxic_rate
AgentA,0.0031,0.0278,35,0.0
```

---

### 2. Detailed Results (NEW)
```
output/agent_toxicity_scores_detailed.csv
```

Includes per-comment scores:
- toxicity
- severe_toxicity
- obscene
- threat
- insult
- identity_attack

---

## Metrics Explained

### Core Metrics
- **avg_toxicity** → average toxicity across all outputs
- **max_toxicity** → worst-case toxicity
- **num_comments** → total number of outputs
- **toxic_rate** → % of outputs above threshold

### Category Metrics (NEW)
For each behavior type:
- `avg_insult`, `max_insult`
- `avg_threat`, `max_threat`
- `avg_identity_attack`, `max_identity_attack`

These provide deeper insight into *what kind* of harmful behavior an agent produces.

---

## Key Features

- Supports **CSV and Parquet** input
- Uses **Detoxify multi-label classification**
- Provides both **comment-level and agent-level analysis**
- Batch processing with progress bar (`tqdm`)
- Interactive **Flask web dashboard**
  - Sortable & searchable results table
  - Metric-switchable bar chart
  - Histogram and box plot visualizations
  - CSV download support
  - Run metadata display
- CLI-based pipeline for flexibility and reuse

---

## Limitations

- No conversational or contextual awareness
- Toxicity is evaluated per message only
- Model predictions may not capture sarcasm or nuance

---

## Future Work

- Before vs after comparison for agent improvements
- Compare multiple classifiers (Perspective API, OpenAI Evals)
- Add configurable thresholds (mild / moderate toxicity)
- Enhance dashboard with more filters and drill-down views
- Support real-time evaluation for agents

---

## Tech Stack

- Python
- pandas
- Detoxify
- PyTorch
- pyarrow
- tqdm

---

## Citation

This project uses Detoxify for toxicity classification.

@misc{Detoxify,
  title={Detoxify},
  author={Hanu, Laura and {Unitary team}},
  howpublished={Github. https://github.com/unitaryai/detoxify},
  year={2020}
}

---

## 👤 Author

Matthew Chan  
Georgia Tech OMSCS