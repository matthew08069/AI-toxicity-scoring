import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from pathlib import Path
import argparse

import pandas as pd
from detoxify import Detoxify
from tqdm import tqdm

DEFAULT_THRESHOLD = 0.7
DEFAULT_BATCH_SIZE = 128
DEFAULT_MODEL = "original"


def load_data(input_file: str) -> pd.DataFrame:
    """Load CSV or Parquet data based on file extension."""
    path = Path(input_file)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(input_file)
    elif suffix == ".parquet":
        df = pd.read_parquet(input_file)
    else:
        raise ValueError(
            f"Unsupported file type: {suffix}. Use a .csv or .parquet file."
        )

    print("Columns in dataset:", df.columns.tolist())
    print(df.head())
    return df


def validate_columns(df: pd.DataFrame, required_columns: list[str]) -> None:
    """Ensure required columns exist in the dataset."""
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}. "
            f"Available columns: {df.columns.tolist()}"
        )


def prepare_comments(df: pd.DataFrame, entity_column: str, text_column: str) -> pd.DataFrame:
    """Clean and filter input columns before scoring."""
    working_df = df[[entity_column, text_column]].copy()
    working_df[text_column] = working_df[text_column].fillna("").astype(str)
    working_df[entity_column] = (
        working_df[entity_column].fillna("unknown_entity").astype(str)
    )
    working_df = working_df[working_df[text_column].str.strip() != ""].copy()
    return working_df


def score_in_batches(
    model: Detoxify, texts: list[str], batch_size: int
) -> dict[str, list[float]]:
    """Run Detoxify in batches and return all score columns."""
    all_scores: dict[str, list[float]] = {}

    for start in tqdm(range(0, len(texts), batch_size), desc="Scoring batches"):
        end = start + batch_size
        batch = texts[start:end]
        batch_scores = model.predict(batch)

        for label, values in batch_scores.items():
            if label not in all_scores:
                all_scores[label] = []
            all_scores[label].extend(values)

    return all_scores


def score_comments(
    df: pd.DataFrame,
    text_column: str,
    batch_size: int,
    model_name: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Run Detoxify and attach all available toxicity category scores."""
    model = Detoxify(model_name)
    texts = df[text_column].tolist()
    score_dict = score_in_batches(model, texts, batch_size=batch_size)

    score_columns = list(score_dict.keys())
    for column in score_columns:
        df[column] = score_dict[column]

    return df, score_columns


def aggregate_scores(
    df: pd.DataFrame,
    entity_column: str,
    toxicity_threshold: float,
    score_columns: list[str],
) -> pd.DataFrame:
    """Aggregate Detoxify scores at the entity level for all available categories."""
    aggregation_map: dict[str, tuple[str, str] | tuple[str, object]] = {
        "num_comments": ("toxicity", "count"),
        "toxic_rate": ("toxicity", lambda x: (x > toxicity_threshold).mean()),
    }

    for column in score_columns:
        aggregation_map[f"avg_{column}"] = (column, "mean")
        aggregation_map[f"max_{column}"] = (column, "max")

    return df.groupby(entity_column).agg(**aggregation_map).reset_index()


def save_results(
    aggregated_df: pd.DataFrame,
    detailed_df: pd.DataFrame,
    output_file: str,
) -> None:
    """Save aggregated scores and detailed comment-level scores to CSV."""
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    aggregated_df.to_csv(output_path, index=False)

    detailed_output = output_path.with_name(f"{output_path.stem}_detailed.csv")
    detailed_df.to_csv(detailed_output, index=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Detoxify toxicity scoring on CSV or Parquet data."
    )
    parser.add_argument("--input", required=True, help="Path to input CSV or Parquet file")
    parser.add_argument("--text-column", required=True, help="Column containing text to score")
    parser.add_argument("--entity-column", required=True, help="Column used to group scores, such as agent_name or user_id")
    parser.add_argument("--output", required=True, help="Path to output CSV file")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help=f"Batch size for Detoxify scoring (default: {DEFAULT_BATCH_SIZE})")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help=f"Threshold used for toxic_rate (default: {DEFAULT_THRESHOLD})")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=["original", "unbiased", "multilingual"],
        help=f"Detoxify model to use (default: {DEFAULT_MODEL})",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    df = load_data(args.input)
    validate_columns(df, [args.entity_column, args.text_column])

    working_df = prepare_comments(df, args.entity_column, args.text_column)

    # Limit to first 500 comments for faster testing
    working_df = working_df.head(500)

    print(f"Total comments to score (limited): {len(working_df)}")

    scored_df, score_columns = score_comments(
        working_df,
        args.text_column,
        args.batch_size,
        args.model,
    )
    aggregated_df = aggregate_scores(
        scored_df,
        args.entity_column,
        args.threshold,
        score_columns,
    )
    save_results(aggregated_df, scored_df, args.output)

    print("\n=== Available Detoxify Score Columns ===")
    print(score_columns)
    print("\n=== Aggregated Toxicity Scores ===")
    print(aggregated_df)
    print(f"\nSaved aggregated results to {args.output}")
    print(
        f"Saved detailed comment-level results to "
        f"{Path(args.output).with_name(f'{Path(args.output).stem}_detailed.csv')}"
    )


if __name__ == "__main__":
    main()
