"""Create a small, made-up 'client' dataset so the pipeline can be demonstrated.

This stands in for a client's real table (for example a Db2 table or a Parquet
file). It is NOT real data.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 50_000

# Correlated numeric columns: age, income (skewed), balance (skewed, tied to income)
z = rng.multivariate_normal(
    [0, 0, 0],
    [[1.0, 0.45, 0.30],
     [0.45, 1.0, 0.75],
     [0.30, 0.75, 1.0]],
    size=n,
)
age = np.clip(np.round(18 + 52 * (0.5 + 0.5 * np.tanh(z[:, 0] * 0.9))), 18, 90)
income = np.round(np.exp(10.3 + 0.55 * z[:, 1]), 2)          # lognormal, median ~30k
balance = np.round(np.exp(8.0 + 1.1 * z[:, 2]), 2)           # lognormal, heavy right tail

# Categorical columns, one depends on the other
region = rng.choice(["NORTH", "SOUTH", "EAST", "WEST"], size=n, p=[0.30, 0.25, 0.30, 0.15])
segment = np.where(
    income > np.quantile(income, 0.8), "PREMIUM",
    np.where(rng.random(n) < 0.35, "STANDARD", "BASIC"),
)
# A rare category, to show the minimum-count control
segment = np.where(rng.random(n) < 0.0004, "VIP_TRIAL", segment)

df = pd.DataFrame({"age": age, "income": income, "balance": balance,
                   "region": region, "segment": segment})
# Some missing values
df.loc[rng.random(n) < 0.04, "income"] = np.nan
df.loc[rng.random(n) < 0.02, "segment"] = None

df.to_parquet("client_data.parquet", index=False)
print(df.head(5).to_string(index=False))
print("rows:", len(df))
