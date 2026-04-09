import json
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from src.detoxify_pipeline.service import run_toxicity_pipeline

app = Flask(__name__)

UPLOAD_FOLDER = Path("data/uploads")
OUTPUT_FOLDER = Path("output")

ALLOWED_EXTENSIONS = {"csv", "parquet", "json"}

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def normalize_json_upload(input_path: Path) -> Path:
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
        raise ValueError("The uploaded JSON file did not contain any rows to process.")

    normalized_path = input_path.with_name(f"{input_path.stem}_normalized.csv")
    df.to_csv(normalized_path, index=False)
    return normalized_path


# Download route for output files
@app.route("/download/<path:filename>")
def download_file(filename: str):
    safe_name = Path(filename).name
    return send_from_directory(OUTPUT_FOLDER, safe_name, as_attachment=True)


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("file")
        text_column = request.form.get("text_column", "").strip()
        entity_column = request.form.get("entity_column", "").strip()

        if not file or file.filename == "":
            return render_template("index.html", error="Please upload a CSV, Parquet, or JSON file.")

        if not allowed_file(file.filename):
            return render_template("index.html", error="Unsupported file type. Please upload a .csv, .parquet, or .json file.")

        filename = secure_filename(file.filename)
        input_path = UPLOAD_FOLDER / filename
        file.save(input_path)

        pipeline_input_path = input_path
        if input_path.suffix.lower() == ".json":
            pipeline_input_path = normalize_json_upload(input_path)
            text_column = text_column or "text"
            entity_column = entity_column or "agentName"

        if not text_column or not entity_column:
            return render_template("index.html", error="Please provide both text column and entity column names.")

        output_path = OUTPUT_FOLDER / f"{Path(filename).stem}_result.csv"

        try:
            result = run_toxicity_pipeline(
                input_file=str(pipeline_input_path),
                text_column=text_column,
                entity_column=entity_column,
                output_file=str(output_path),
            )
        except Exception as exc:
            return render_template("index.html", error=str(exc))

        detailed_df = result["detailed_df"]

        # Prepare time-series data (if time column exists)
        time_series_records = []
        if "event_time" in detailed_df.columns:
            time_df = detailed_df.sort_values("event_time")

            # Optional smoothing (rolling mean)
            if "toxicity" in time_df.columns:
                time_df["toxicity_smoothed"] = time_df["toxicity"].rolling(5, min_periods=1).mean()

            time_series_records = time_df.to_dict(orient="records")

        return render_template(
            "results.html",
            aggregated_records=result["aggregated_df"].to_dict(orient="records"),
            detailed_records=detailed_df.to_dict(orient="records"),
            time_series_records=time_series_records,
            score_columns=result["score_columns"],
            total_comments=result["total_comments"],
            uploaded_filename=filename,
            text_column=text_column,
            entity_column=entity_column,
            aggregated_filename=output_path.name,
            detailed_filename=Path(result["detailed_path"]).name,
        )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)