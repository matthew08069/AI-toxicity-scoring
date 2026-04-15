import json
import pandas as pd

JSON_FILE = "post_comments_1.json"
OUTPUT_FILE = "data/instagram_comments.csv"
USER_ID = "matthew_chan"


def fix_text(text: str) -> str:
    """Fix encoding issues in text."""
    try:
        return text.encode("latin1").decode("utf-8")
    except Exception:
        return text



def load_json(json_file: str) -> list:
    """Load JSON data from file."""
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data



def extract_comments(data: list) -> list[dict]:
    """Extract comments into structured rows."""
    rows = []

    for item in data:
        string_map = item.get("string_map_data", {})
        comment = string_map.get("Comment", {}).get("value", "")

        if not comment:
            continue

        rows.append({
            "user_id": USER_ID,
            "comment": fix_text(comment)
        })

    return rows



def save_to_csv(rows: list[dict], output_file: str) -> pd.DataFrame:
    """Convert rows to DataFrame and save to CSV."""
    df = pd.DataFrame(rows)
    df.to_csv(output_file, index=False)
    return df



def main() -> None:
    data = load_json(JSON_FILE)
    rows = extract_comments(data)
    df = save_to_csv(rows, OUTPUT_FILE)

    print(f"Done. Extracted {len(df)} comments.")
    print(df.head())


if __name__ == "__main__":
    main()