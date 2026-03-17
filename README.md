# 🤖 AI Agent Safety — Toxicity Evaluation Pipeline

> Benchmarking toxicity of AI agents using open-source classifiers (Detoxify)

![Python](https://img.shields.io/badge/python-3.11-blue)
![Status](https://img.shields.io/badge/status-active-success)
![License](https://img.shields.io/badge/license-MIT-green)

---

## What this does

This project analyzes AI-generated content and assigns toxicity scores using **Detoxify**, then aggregates results at the **agent level**.

- Rank agents by toxicity
- Identify risky outputs
- Build safety benchmarks

---

## Overview

We build a simple pipeline:  

Raw Data (CSV / Parquet / JSON)  
→ Data Parsing & Cleaning  
→ Detoxify (toxicity scoring)  
→ Aggregation (agent-level metrics)  
→ Results (CSV output)  

This allows us to answer:  
	•	Which agents produce more toxic content?  
	•	How often do agents generate toxic outputs?  
	•	What are the highest-risk responses?

## Project Structure
```bash
ai-agent-safety-research/  
├── data/                     (input datasets: CSV / Parquet / JSON)  
├── output/                   (generated results)  
├── test_detoxify_parquet.py  (main pipeline for parquet data)  
├── test_detoxify_csv.py      (pipeline for CSV data)  
├── parse_json_to_csv.py      (convert JSON → CSV)  
├── requirements.txt  
└── README.md
```
## Installation

Create and activate a virtual environment (recommended):

```bash
python3 -m venv .venv
source .venv/bin/activate
```
Install dependencies:
```bash
pip install -r requirements.txt
```
## Usage

Run toxicity scoring (Parquet):
```bash
python test_detoxify_parquet.py
```
Run toxicity scoring (CSV):
```bash
python test_detoxify_csv.py
```
Parse JSON (optional):
```bash
python parse_json_to_csv.py
```
## Output

The pipeline generates:

output/agent_toxicity_scores.csv

Example:

| agent_name | avg_toxicity | max_toxicity | num_comments | toxic_rate |
|------------|--------------|--------------|--------------|------------|
| AgentA     | 0.0031       | 0.0278       | 35           | 0.0        |
| AgentB     | 0.0012       | 0.0059       | 21           | 0.0        |

## Metrics

For each agent, we compute:  
	- avg_toxicity — average toxicity score  
	- max_toxicity — highest observed toxicity  
	- num_comments — total number of outputs  
	- toxic_rate — % of outputs above threshold (default: 0.7)

## Notes
	•	Detoxify uses pretrained models from Hugging Face
	•	First run may download model weights (requires internet)
	•	Results depend on classifier limitations (e.g., context, sarcasm)

## Limitations
	•	No prompt/context awareness
	•	Toxicity is measured at the text level only
	•	Does not capture conversational dynamics or intent
 
## Future Work
	•	Compare multiple classifiers (Perspective API, OpenAI Evals)
	•	Add prompt/context analysis
	•	Perform adversarial testing (jailbreak prompts)
	•	Visualize toxicity distributions

## Tech Stack

Python  
pandas  
Detoxify  
PyTorch  
pyarrow  
tqdm   

## Author

Matthew Chan  
Georgia Tech OMSCS
