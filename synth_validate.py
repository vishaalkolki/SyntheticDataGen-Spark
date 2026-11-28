"""Step 5: re-profile the synthetic data and compare it with the approved profile."""
import json
import sys

import numpy as np
from pyspark.sql import SparkSession

from synth_profiler import build_profile

# Positions in the profile's percentile list (PROBS[i] == i / 100 for i in 1..99)
SHOW = [("p5", 5), ("p50", 50), ("p95", 95)]

if __name__ == "__main__":
    profile_path, synth_path = sys.argv[1], sys.argv[2]
    spark = SparkSession.builder.appName("validator").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    with open(profile_path) as f:
        ref = json.load(f)
    num_cols = ref["numeric_order"]
    cat_cols = [c for c, v in ref["columns"].items() if v["type"] == "categorical"]

    # The same profiling code that ran on the client data, now run on the synthetic data
    new = build_profile(spark.read.parquet(synth_path), num_cols, cat_cols, min_count=1)

    print("Numeric columns: approved profile -> synthetic")
    for c in num_cols:
        a = np.array(ref["columns"][c]["quantiles"])
        b = np.array(new["columns"][c]["quantiles"])
        shown = "  ".join(f"{name} {a[i]:>9,.0f} -> {b[i]:>9,.0f}" for name, i in SHOW)
        worst = 100 * np.max(np.abs(a[1:100] - b[1:100])) / (a[-1] - a[0])
        print(f"  {c:8s} {shown}   worst gap p1-p99: {worst:.2f}% of range")
        print(f"  {'':8s} null rate {ref['columns'][c]['null_rate']:.3f} -> {new['columns'][c]['null_rate']:.3f}")

    print("\nSpearman correlation: approved profile -> synthetic")
    ra, rb = np.array(ref["spearman"]), np.array(new["spearman"])
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            print(f"  {num_cols[i]:8s} / {num_cols[j]:8s} {ra[i, j]:6.3f} -> {rb[i, j]:6.3f}")
    print(f"  largest absolute difference: {np.max(np.abs(ra - rb)):.3f}")

    print("\nCategory frequencies: approved profile -> synthetic")
    for c in cat_cols:
        for k, v in ref["columns"][c]["frequencies"].items():
            print(f"  {c:8s} {k:10s} {v:6.3f} -> {new['columns'][c]['frequencies'].get(k, 0):6.3f}")
    spark.stop()
