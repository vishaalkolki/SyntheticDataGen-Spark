"""Step 2 and 3: turn an approved profile into synthetic rows, in parallel."""
import json
import sys

import numpy as np
import pandas as pd
from pyspark import TaskContext
from pyspark.sql import SparkSession
from scipy.stats import norm

SEED = 2025


def nearest_valid_cholesky(pearson):
    """Cholesky factor, adding a small ridge if the matrix is not positive definite."""
    ridge = 0.0
    while True:
        try:
            return np.linalg.cholesky(pearson + ridge * np.eye(len(pearson)))
        except np.linalg.LinAlgError:
            ridge = ridge * 10 if ridge else 1e-6


def generate(spark, profile, n_rows, partitions, target_path):
    num_cols = profile["numeric_order"]
    cat_cols = [c for c, v in profile["columns"].items() if v["type"] == "categorical"]
    probs = np.array(profile["probs"])

    # Spearman -> Pearson for a Gaussian copula, then the Cholesky factor
    rho_s = np.array(profile["spearman"])
    pearson = 2 * np.sin(np.pi * rho_s / 6)
    np.fill_diagonal(pearson, 1.0)
    L = nearest_valid_cholesky(pearson)

    # The profile is tiny, so it is sent once to every executor
    bc = spark.sparkContext.broadcast({"L": L, "profile": profile, "probs": probs})
    d = len(num_cols)

    def make_batches(batches):
        shared = bc.value
        pid = TaskContext.get().partitionId()
        rng = np.random.default_rng([SEED, pid])        # reproducible per partition
        for pdf in batches:
            n = len(pdf)
            z = rng.standard_normal((n, d)) @ shared["L"].T   # correlated normals
            u = norm.cdf(z)                                   # uniform in (0, 1)
            out = {}
            for j, c in enumerate(num_cols):
                spec = shared["profile"]["columns"][c]
                vals = np.interp(u[:, j], shared["probs"], spec["quantiles"])
                if spec.get("integer"):
                    vals = np.round(vals)
                vals[rng.random(n) < spec["null_rate"]] = np.nan
                out[c] = vals
            for c in cat_cols:
                spec = shared["profile"]["columns"][c]
                names = list(spec["frequencies"].keys())
                p = np.array(list(spec["frequencies"].values()))
                vals = rng.choice(names, size=n, p=p / p.sum()).astype(object)
                vals[rng.random(n) < spec["null_rate"]] = None
                out[c] = vals
            yield pd.DataFrame(out)

    schema = ", ".join([f"{c} double" for c in num_cols] + [f"{c} string" for c in cat_cols])
    synthetic = spark.range(n_rows, numPartitions=partitions).mapInPandas(make_batches, schema=schema)
    synthetic.write.mode("overwrite").parquet(target_path)


if __name__ == "__main__":
    profile_path, n_rows, partitions, target = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    spark = SparkSession.builder.appName("generator").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    with open(profile_path) as f:
        profile = json.load(f)
    generate(spark, profile, n_rows, partitions, target)
    out = spark.read.parquet(target)
    print(f"wrote {out.count()} rows to {target}")
    out.show(5)
    spark.stop()
