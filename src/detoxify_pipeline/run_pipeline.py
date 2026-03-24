import argparse
from pathlib import Path

from src.detoxify_pipeline.service import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MODEL,
    DEFAULT_THRESHOLD,
    run_toxicity_pipeline,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Detoxify toxicity scoring on CSV or Parquet data."
    )
    parser.add_argument("--input", required=True, help="Path to input CSV or Parquet file")
    parser.add_argument("--text-column", required=True, help="Column containing text to score")
    parser.add_argument("--entity-column", required=True, help="Column used to group scores, such as agent_name or user_id")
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

    result = run_toxicity_pipeline(
        input_file=args.input,
        text_column=args.text_column,
        entity_column=args.entity_column,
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