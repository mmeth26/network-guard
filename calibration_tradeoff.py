import pandas as pd

df = pd.read_csv("multiday_calibration_run1/development_calibration_scores.csv")
attack = df["Label"].str.strip().str.upper() != "BENIGN"
scores = df["random_forest_score"]

print(f"Benign: {(~attack).sum()}  Attacks: {attack.sum()}")

for threshold in [0.3, 0.5, 0.7, 0.8, 0.9, 0.914]:
    alert = scores > threshold
    print(
        f"{threshold}: recall {alert[attack].mean():.1%}, "
        f"false-positive rate {alert[~attack].mean():.2%}, "
        f"false alerts {(alert & ~attack).sum()}"
    )

LIMIT = 0.005  # 0.5% false-positive rate

for threshold in sorted(scores.unique()):
    alert = scores > threshold
    if alert[~attack].mean() <= LIMIT:
        print(f"\nLowest threshold within limit: {threshold:.4f}")
        print(f"Recall: {alert[attack].mean():.1%}")
        print(f"False alerts: {(alert & ~attack).sum()}")
        break

LIMIT_THRESHOLD = threshold

print("\nBy traffic label at the current threshold:")
alert = scores > LIMIT_THRESHOLD
summary = df.assign(flagged=alert).groupby("Label")["flagged"].agg(["sum", "count", "mean"])
print(summary)