import json
import pandas as pd

# 👇 set your user id (since all comments are yours)
USER_ID = "matthew_chan"

def fix_text(text: str) -> str:
    """
    Fix encoding issues like:
    Iâd → I’d
    """
    try:
        return text.encode("latin1").decode("utf-8")
    except Exception:
        return text

# Load JSON file
with open("post_comments_1.json", "r", encoding="utf-8") as f:
    data = json.load(f)

rows = []

for item in data:
    string_map = item.get("string_map_data", {})

    comment = string_map.get("Comment", {}).get("value", "")

    # skip empty comments
    if not comment:
        continue

    rows.append({
        "user_id": USER_ID,
        "comment": fix_text(comment)
    })

# Convert to DataFrame
df = pd.DataFrame(rows)

# Save to CSV
df.to_csv("instagram_comments.csv", index=False)

print(f"✅ Done. Extracted {len(df)} comments.")
print(df.head())