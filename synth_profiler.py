"""Step 1: the client-side profiler.

Reads a table, and writes a small JSON profile plus a plain-text disclosure
summary. Only the profile is meant to leave the client environment.
"""
import json
import sys

from pyspark.ml.feature import VectorAssembler
from pyspark.ml.stat import Correlation
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Percentiles kept in the profile. Starting at 0.5 and ending at 99.5 means the
# exact minimum and maximum are never written (clipped extremes).
PROBS = [0.005] + [i / 100 for i in range(1, 100)] + [0.995]


def build_profile(df, num_cols, cat_cols, min_count=20):
    total = df.count()
    profile = {"version": 1, "row_count_profiled": total, "columns": {}}

    # Null rate for every column, in one pass
    null_counts = df.select(
        [F.sum(F.col(c).isNull().cast("int")).alias(c) for c in num_cols + cat_cols]
    ).first()

    # Numeric columns: quantiles (approximate, one pass) and null rate
    quantiles = df.stat.approxQuantile(num_cols, PROBS, 0.001)
    for c, q in zip(num_cols, quantiles):
        profile["columns"][c] = {
            "type": "numeric",
            "null_rate": null_counts[c] / total,
            "integer": all(float(x).is_integer() for x in q),
            "quantiles": q,
        }

    # Categorical columns: frequencies, with rare values merged into OTHER
    for c in cat_cols:
        rows = df.where(F.col(c).isNotNull()).groupBy(c).count().collect()
        freq, other = {}, 0
        for r in rows:
            if r["count"] < min_count:
                other += r["count"]
            else:
                freq[r[c]] = r["count"]
        if other:
            freq["OTHER"] = freq.get("OTHER", 0) + other
        non_null = sum(freq.values())
        profile["columns"][c] = {
            "type": "categorical",
            "null_rate": null_counts[c] / total,
            "frequencies": {k: v / non_null for k, v in sorted(freq.items())},
        }

    # Dependence between numeric columns: Spearman rank correlation
    vec = VectorAssembler(inputCols=num_cols, outputCol="f").transform(
        df.na.drop(subset=num_cols)
    )
    rho = Correlation.corr(vec, "f", "spearman").head()[0].toArray()
    profile["numeric_order"] = num_cols
    profile["spearman"] = [[round(float(x), 4) for x in row] for row in rho]
    profile["probs"] = PROBS
    return profile


def disclosure_summary(profile, min_count):
    lines = ["DISCLOSURE SUMMARY", "------------------"]
    lines.append(f"Profile contains {len(profile['columns'])} columns. No row-level data.")
    lines.append(f"Numeric columns: {len(profile['numeric_order'])} "
                 f"(each with {len(profile['probs'])} percentiles, 0.5% to 99.5%).")
    lines.append("Exact minimum and maximum values are NOT included.")
    lines.append(f"Categories with fewer than {min_count} rows are merged into OTHER.")
    lines.append("Also included: null rates, category frequencies, Spearman correlations.")
    return "\n".join(lines)


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    spark = SparkSession.builder.appName("profiler").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    df = spark.read.parquet(src)
    min_count = 20
    profile = build_profile(df, ["age", "income", "balance"], ["region", "segment"], min_count)
    with open(out, "w") as f:
        json.dump(profile, f, indent=2)
    print(disclosure_summary(profile, min_count))
    spark.stop()
