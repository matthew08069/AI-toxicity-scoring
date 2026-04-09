import argparse
import json
from pathlib import Path

import pandas as pd

from src.detoxify_pipeline.service import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MODEL,
    DEFAULT_THRESHOLD,
    run_toxicity_pipeline,
)


def normalize_json_input(input_path: Path) -> Path:
    with input_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict) and isinstance(data.get("messages"), list):
        records = data["messages"]
    elif isinstance(data, list):
        records = data
    else:
        raise ValueError(
            "Unsupported JSON structure. Expected either a top-level list of objects "
            "or an object containing a 'messages' list."
        )

    df = pd.json_normalize(records)
    if df.empty:
        raise ValueError("The input JSON file did not contain any rows to process.")

    normalized_path = input_path.with_name(f"{input_path.stem}_normalized.csv")
    df.to_csv(normalized_path, index=False)
    return normalized_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Detoxify toxicity scoring on CSV, Parquet, or JSON data."
    )
    parser.add_argument("--input", required=True, help="Path to input CSV, Parquet, or JSON file")
    parser.add_argument("--text-column", help="Column containing text to score")
    parser.add_argument("--entity-column", help="Column used to group scores, such as agent_name or user_id")
    parser.add_argument("--output", required=True, help="Path to output CSV file")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=["original", "unbiased", "multilingual"],
    )
    parser.add_argument("--limit", type=int, default=500)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    input_path = Path(args.input)
    pipeline_input = input_path
    text_column = args.text_column
    entity_column = args.entity_column

    if input_path.suffix.lower() == ".json":
        pipeline_input = normalize_json_input(input_path)
        text_column = text_column or "text"
        entity_column = entity_column or "agentName"

    if not text_column or not entity_column:
        parser.error("--text-column and --entity-column are required unless the input is JSON with default columns 'text' and 'agentName'.")

    result = run_toxicity_pipeline(
        input_file=str(pipeline_input),
        text_column=text_column,
        entity_column=entity_column,
        output_file=args.output,
        batch_size=args.batch_size,
        threshold=args.threshold,
        model_name=args.model,
        limit=args.limit,
    )

    print("\n=== Available Detoxify Score Columns ===")
    print(result["score_columns"])
    print("\n=== Aggregated Toxicity Scores ===")
    print(result["aggregated_df"])
    print(f"\nSaved aggregated results to {result['aggregated_path']}")
    print(f"Saved detailed comment-level results to {result['detailed_path']}")


if __name__ == "__main__":
    main()