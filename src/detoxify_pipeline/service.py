import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from pathlib import Path

import pandas as pd
from detoxify import Detoxify
from tqdm import tqdm

DEFAULT_THRESHOLD = 0.7
DEFAULT_BATCH_SIZE = 128
DEFAULT_MODEL = "original"


def load_data(input_file: str) -> pd.DataFrame:
    path = Path(input_file)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(input_file)
    if suffix == ".parquet":
        return pd.read_parquet(input_file)

    raise ValueError(f"Unsupported file type: {suffix}. Use a .csv or .parquet file.")


def validate_columns(df: pd.DataFrame, required_columns: list[str]) -> None:
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}. "
            f"Available columns: {df.columns.tolist()}"
        )


def prepare_comments(df: pd.DataFrame, entity_column: str, text_column: str) -> pd.DataFrame:
    working_df = df[[entity_column, text_column]].copy()
    working_df[text_column] = working_df[text_column].fillna("").astype(str)
    working_df[entity_column] = working_df[entity_column].fillna("unknown_entity").astype(str)
    working_df = working_df[working_df[text_column].str.strip() != ""].copy()
    return working_df


def score_in_batches(model: Detoxify, texts: list[str], batch_size: int) -> dict[str, list[float]]:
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
    aggregation_map = {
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
) -> tuple[str, str]:
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    aggregated_df.to_csv(output_path, index=False)

    detailed_output = output_path.with_name(f"{output_path.stem}_detailed.csv")
    detailed_df.to_csv(detailed_output, index=False)

    return str(output_path), str(detailed_output)


def run_toxicity_pipeline(
    input_file: str,
    text_column: str,
    entity_column: str,
    output_file: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
    threshold: float = DEFAULT_THRESHOLD,
    model_name: str = DEFAULT_MODEL,
    limit: int | None = 500,
) -> dict:
    df = load_data(input_file)
    validate_columns(df, [entity_column, text_column])

    working_df = prepare_comments(df, entity_column, text_column)

    if limit is not None:
        working_df = working_df.head(limit)

    if working_df.empty:
        raise ValueError("No valid comments were found after cleaning the input data.")

    scored_df, score_columns = score_comments(
        working_df,
        text_column,
        batch_size,
        model_name,
    )

    aggregated_df = aggregate_scores(
        scored_df,
        entity_column,
        threshold,
        score_columns,
    )

    aggregated_path, detailed_path = save_results(
        aggregated_df,
        scored_df,
        output_file,
    )

    return {
        "aggregated_df": aggregated_df,
        "detailed_df": scored_df,
        "score_columns": score_columns,
        "aggregated_path": aggregated_path,
        "detailed_path": detailed_path,
        "total_comments": len(working_df),
    }