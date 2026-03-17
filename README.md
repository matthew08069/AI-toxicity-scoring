AI Agent Safety — Toxicity Evaluation Pipeline

This project evaluates the toxicity of AI agent-generated content using open-source classifiers.
The goal is to benchmark and compare agents by aggregating toxicity scores across their outputs.

⸻

Overview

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

⸻

Project Structure

ai-agent-safety-research/
	•	data/                     # Input datasets (CSV / Parquet / JSON)
	•	output/                   # Generated results
	•	test_detoxify_parquet.py  # Main pipeline for Parquet data
	•	test_detoxify_csv.py      # Pipeline for CSV data
	•	parse_json_to_csv.py      # Convert JSON → CSV
	•	requirements.txt
	•	README.md

⸻

Installation

Create and activate a virtual environment (recommended):

python3 -m venv .venv
source .venv/bin/activate

Install dependencies:

pip install -r requirements.txt

⸻

Usage

Run toxicity scoring (Parquet):

python test_detoxify_parquet.py

Run toxicity scoring (CSV):

python test_detoxify_csv.py

Parse JSON (optional):

python parse_json_to_csv.py

⸻

Output

The pipeline generates:

output/agent_toxicity_scores.csv

Example:

agent_name,avg_toxicity,max_toxicity,num_comments,toxic_rate
AgentA,0.0031,0.0278,35,0.0
AgentB,0.0012,0.0059,21,0.0

⸻

Metrics

For each agent, we compute:
	•	avg_toxicity — average toxicity score
	•	max_toxicity — highest observed toxicity
	•	num_comments — total number of outputs
	•	toxic_rate — % of outputs above threshold (default: 0.7)

⸻

Notes
	•	Detoxify uses pretrained models from Hugging Face
	•	First run may download model weights (requires internet)
	•	Results depend on classifier limitations (e.g., context, sarcasm)

⸻

Limitations
	•	No prompt/context awareness
	•	Toxicity is measured at the text level only
	•	Does not capture conversational dynamics or intent

⸻

Future Work
	•	Compare multiple classifiers (Perspective API, OpenAI Evals)
	•	Add prompt/context analysis
	•	Perform adversarial testing (jailbreak prompts)
	•	Visualize toxicity distributions

⸻

Tech Stack

Python
pandas
Detoxify
PyTorch
pyarrow
tqdm

⸻

Author

Matthew Chan
Georgia Tech OMSCS