from pathlib import Path

from flask import Flask, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from src.detoxify_pipeline.service import run_toxicity_pipeline

app = Flask(__name__)

UPLOAD_FOLDER = Path("data/uploads")
OUTPUT_FOLDER = Path("output")

ALLOWED_EXTENSIONS = {"csv", "parquet"}

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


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
            return render_template("index.html", error="Please upload a CSV or Parquet file.")

        if not allowed_file(file.filename):
            return render_template("index.html", error="Unsupported file type. Please upload a .csv or .parquet file.")

        if not text_column or not entity_column:
            return render_template("index.html", error="Please provide both text column and entity column names.")

        filename = secure_filename(file.filename)
        input_path = UPLOAD_FOLDER / filename
        file.save(input_path)

        output_path = OUTPUT_FOLDER / f"{Path(filename).stem}_result.csv"

        try:
            result = run_toxicity_pipeline(
                input_file=str(input_path),
                text_column=text_column,
                entity_column=entity_column,
                output_file=str(output_path),
            )
        except Exception as exc:
            return render_template("index.html", error=str(exc))

        return render_template(
            "results.html",
            aggregated_records=result["aggregated_df"].to_dict(orient="records"),
            detailed_records=result["detailed_df"].to_dict(orient="records"),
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