
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs" / "feature_importance.csv"
OUTPUT = ROOT / "outputs" / "feature_importance.png"

df = pd.read_csv(INPUT)
df = df.sort_values("importance", ascending=True)

plt.figure(figsize=(10, 7))
plt.barh(df["feature"], df["importance"])
plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.title("Decision Tree - Feature Importance")
plt.tight_layout()

plt.savefig(OUTPUT, dpi=300)
plt.show()

print("Graph saved:", OUTPUT)
