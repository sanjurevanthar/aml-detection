# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - Time-based split (same as `src/split.py`)
# MAGIC Add `day`, `split` (train / val / test) and `is_tail` to the transactions.
# MAGIC This is done ONCE and saved. Rules and ML models both read this table, so they
# MAGIC are always tested on exactly the same rows.
# MAGIC
# MAGIC The split is **by whole days**, and it must stay identical to the Python
# MAGIC `SPLIT_DAYS` in `src/split.py`:
# MAGIC
# MAGIC | split | days | rows (HI-Small) |
# MAGIC |---|---|---|
# MAGIC | train | 0-5 | 3,248,921 |
# MAGIC | val | 6-7 | 965,524 |
# MAGIC | test | 8-17 | 863,900 |
# MAGIC
# MAGIC Days 10-17 are a sparse tail (~1,100 rows, ~58% laundering) that looks like a
# MAGIC data artifact. They stay in test so rules and ML are scored on the same rows;
# MAGIC `is_tail` lets us also report days 8-9 on their own.
# MAGIC
# MAGIC **Why by time, not random?** In real life we predict the future from the past.
# MAGIC A random split would let the model see future behavior during training.

# COMMAND ----------

from pyspark.sql import functions as F

SRC_TABLE = "workspace.aml.transactions"
OUT_TABLE = "workspace.aml.transactions_split"

# Keep in sync with SPLIT_DAYS / TAIL_START_DAY in src/split.py
SPLIT_DAYS = {"train": (0, 5), "val": (6, 7), "test": (8, 17)}
TAIL_START_DAY = 10

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Day index
# MAGIC `day` = calendar days since the first transaction date (day 0 = 2022-09-01),
# MAGIC the same definition as `clean()` in `src/data.py`. Every row of a given day lands
# MAGIC in the same split, so no minute is ever cut in half.

# COMMAND ----------

df = spark.table(SRC_TABLE).withColumn("txn_date", F.to_date("timestamp"))
first_date = df.agg(F.min("txn_date")).first()[0]
df = df.withColumn("day", F.datediff("txn_date", F.lit(first_date))).drop("txn_date")
print("first date:", first_date)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Assign the split and the tail flag

# COMMAND ----------

split_col = F.lit(None).cast("string")
for name, (first, last) in SPLIT_DAYS.items():
    split_col = F.when(F.col("day").between(first, last), name).otherwise(split_col)

df = df.withColumn("split", split_col).withColumn("is_tail", F.col("day") >= TAIL_START_DAY)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Save (one source of truth)

# COMMAND ----------

# This table is derived (rebuilt from SRC_TABLE every run), so drop it first. An old
# version has a different schema, and with table ACLs on, Delta refuses to change the
# schema of an existing table on overwrite.
spark.sql(f"DROP TABLE IF EXISTS {OUT_TABLE}")
df.write.mode("overwrite").format("delta").saveAsTable(OUT_TABLE)
print(f"Saved {OUT_TABLE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Sanity checks
# MAGIC - Time ranges must NOT overlap, and must go train < val < test.
# MAGIC - Every split needs enough laundering cases to measure anything.
# MAGIC - Row counts must match the Python split in `src/split.py`.

# COMMAND ----------

t = spark.table(OUT_TABLE)
total = t.count()

summary = (
    t.groupBy("split")
    .agg(
        F.count("*").alias("rows"),
        F.sum("is_laundering").alias("laundering"),
        F.min("day").alias("first_day"),
        F.max("day").alias("last_day"),
        F.min("timestamp").alias("first_ts"),
        F.max("timestamp").alias("last_ts"),
    )
    .withColumn("pct_of_rows", F.round(F.col("rows") / total * 100, 1))
    .withColumn("laundering_rate_pct", F.round(F.col("laundering") / F.col("rows") * 100, 4))
    .orderBy("first_ts")
)
display(summary)

# COMMAND ----------

# Test split: main period (days 8-9) vs sparse tail (days 10-17)
display(
    t.filter("split = 'test'")
    .groupBy("is_tail")
    .agg(F.count("*").alias("rows"), F.sum("is_laundering").alias("laundering"))
)

# COMMAND ----------

# No row lost, no txn_id duplicated, no row without a split
assert total == spark.table(SRC_TABLE).count(), "row count changed!"
assert t.select("txn_id").distinct().count() == total, "duplicate txn_id!"
assert t.filter("split IS NULL").count() == 0, "some rows have no split!"

# Same rows per split as src/split.py on HI-Small_Trans.csv
EXPECTED_ROWS = {"train": 3_248_921, "val": 965_524, "test": 863_900}
got = {r["split"]: r["rows"] for r in summary.collect()}
assert got == EXPECTED_ROWS, f"split differs from src/split.py: {got} vs {EXPECTED_ROWS}"
print("OK: all checks passed")
