# Synthetic data with Apache Spark: share a profile, not your data

A small demo that goes with the article *Synthetic data with Apache Spark: share a profile, not your data*.

The data owner runs a Spark **profiler** on the real table and, after review, shares only a small statistical profile (`profile.json`). A second Spark job, the **generator**, creates synthetic data of any size from that profile alone. A **validator** compares the synthetic data with the approved profile.

All data in this demo is made up. The output is illustrative, not a benchmark.

## Files

| File | Role | Runs in |
|---|---|---|
| `make_client_data.py` | Writes 50,000 made-up customers to `client_data.parquet` (stands in for the real client table) | Client environment |
| `synth_profiler.py` | Reads the table, writes `profile.json` and prints a disclosure summary | Client environment |
| `synth_generator.py` | Reads `profile.json` only, writes synthetic data as Parquet | Generation environment |
| `synth_validate.py` | Re-profiles the synthetic data and compares it with `profile.json` | Generation environment |

## Requirements

- Java 17 or later (tested with Java 26)
- Python 3 (tested with 3.14)
- The libraries in `requirements.txt` (tested with pyspark 4.3.0, numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, pyarrow 26.0.1)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run it

Run the commands from this folder, in this order.

```bash
# 1. Make the made-up client table
python make_client_data.py

# 2. Profile it (client environment). Writes profile.json and prints the disclosure summary
spark-submit --master "local[4]" synth_profiler.py client_data.parquet profile.json

# 3. Generate 200,000 synthetic rows in 4 partitions (generation environment)
spark-submit --master "local[4]" synth_generator.py profile.json 200000 4 synth_out

# 4. Compare the synthetic data with the approved profile
spark-submit --master "local[4]" synth_validate.py profile.json synth_out
```

`spark-submit` is installed with the `pyspark` package, so activate the virtual environment first. If the command is not found, check that the environment is active.

The generator takes a row count, a number of partitions and an output folder. The same seed with the same partition count gives identical data.

## What you should see

- **Step 2:** a `DISCLOSURE SUMMARY` and a `profile.json` of about 7 KB.
- **Step 3:** `wrote 200000 rows to synth_out` and five sample rows.
- **Step 4:** a report with the approved profile on the left and the synthetic data on the right. Percentiles, null rates, category shares and Spearman correlations should be very close.

## Limits

- Only pairwise dependence between numeric columns is kept. Categories are generated independently of them.
- Rare categories are merged into `OTHER` and the extreme tails are clipped, so rare cases are not reproduced.
- The profile is not anonymous and has no formal privacy guarantee. Review it before sharing.
