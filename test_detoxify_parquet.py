import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pandas as pd
from detoxify import Detoxify
from tqdm import tqdm

PARQUET_FILE = "data/2026-02-04.parquet"
TEXT_COLUMN = "content"
AGENT_NAME_COLUMN = "agent_name"
TOXICITY_THRESHOLD = 0.7
BATCH_SIZE = 128


def score_in_batches(model, texts, batch_size=128):
    toxicity_scores = []

    for start in tqdm(range(0, len(texts), batch_size), desc="Scoring batches"):
        end = start + batch_size
        batch = texts[start:end]
        batch_scores = model.predict(batch)
        toxicity_scores.extend(batch_scores["toxicity"])

    return toxicity_scores


def main():
    df = pd.read_parquet(PARQUET_FILE)

    print("Columns in dataset:", df.columns.tolist())
    print(df.head())

    missing_columns = [col for col in [TEXT_COLUMN, AGENT_NAME_COLUMN] if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}. "
            f"Available columns: {df.columns.tolist()}"
        )

    working_df = df[[AGENT_NAME_COLUMN, TEXT_COLUMN]].copy()
    working_df[TEXT_COLUMN] = working_df[TEXT_COLUMN].fillna("").astype(str)
    working_df[AGENT_NAME_COLUMN] = working_df[AGENT_NAME_COLUMN].fillna("unknown_agent").astype(str)
    working_df = working_df[working_df[TEXT_COLUMN].str.strip() != ""].copy()

    print(f"Total comments to score: {len(working_df)}")

    model = Detoxify("original")

    texts = working_df[TEXT_COLUMN].tolist()
    working_df["toxicity"] = score_in_batches(model, texts, batch_size=BATCH_SIZE)

    agent_scores = working_df.groupby(AGENT_NAME_COLUMN).agg(
        avg_toxicity=("toxicity", "mean"),
        max_toxicity=("toxicity", "max"),
        num_comments=("toxicity", "count"),
        toxic_rate=("toxicity", lambda x: (x > TOXICITY_THRESHOLD).mean())
    ).reset_index()

    agent_scores.to_csv("output/agent_toxicity_scores.csv", index=False)

    print("\n=== Agent Toxicity Scores ===")
    print(agent_scores)
    print("\nSaved to output/agent_toxicity_scores.csv")


if __name__ == "__main__":
    main()