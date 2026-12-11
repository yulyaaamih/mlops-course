import pandas as pd

ref = pd.read_csv("data/processed/train.csv")
cur = pd.read_csv("data/raw/fresh.csv")

for col in ["monthly_charges", "num_support_calls"]:
    print(f"{col}: было {ref[col].mean():.2f}, стало {cur[col].mean():.2f}")

print("оптика:", (ref.internet_service == "fiber").mean(), "->", (cur.internet_service == "fiber").mean())
print("отток:", ref.churn.mean(), "->", cur.churn.mean())
