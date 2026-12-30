import json
import pandas as pd

INPUT = "multiday_calibration_run1/scored_flows.csv"
OUTPUT = "alerts.jsonl"

df = pd.read_csv(INPUT)
flagged = df[df["random_forest_alert"].astype(str).str.lower() == "true"]

with open(OUTPUT, "w") as file:
    for row_number, row in flagged.iterrows():
        alert = {
            "source": "network-guard",
            "detector": "random_forest",
            "source_file": INPUT,
            "row_number": int(row_number),
            "score": round(float(row["random_forest_score"]), 6),
            "message": "Network flow flagged for review",
        }
        file.write(json.dumps(alert) + "\n")

print(f"Wrote {len(flagged)} alerts to {OUTPUT}")