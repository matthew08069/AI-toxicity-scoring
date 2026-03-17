import pandas as pd
from detoxify import Detoxify

# Load CSV
df = pd.read_csv("data/user-comment.csv")

# Make sure columns exist
print(df.head())

# Load Detoxify model
model = Detoxify("original")

# Score all comments
scores = model.predict(df["comment"].tolist())

# Add toxicity scores to dataframe
df["toxicity"] = scores["toxicity"]

# Aggregate by user
user_scores = df.groupby("user_id").agg(
    avg_toxicity=("toxicity", "mean"),
    max_toxicity=("toxicity", "max"),
    num_comments=("toxicity", "count"),
    toxic_rate=("toxicity", lambda x: (x > 0.7).mean())
).reset_index()

# Save results
user_scores.to_csv("output/user_toxicity_scores.csv", index=False)

print(user_scores)