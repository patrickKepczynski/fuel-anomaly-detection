# =============================================================================
# Fuel Transaction Anomaly Detection — extracted Python/PySpark source
#
# Source notebook : notebooks/E_tx_reference_table.ipynb
# Code cells      : 13 (preserved in original notebook order)
# Notes           : Code and Swedish comments are preserved verbatim.
#                   Execution outputs and Markdown narrative are not included.
#
# NOT INDEPENDENTLY EXECUTABLE — PORTFOLIO SOURCE EXPORT
# This file is not a standalone script or runnable reproduction. It depends on
# the original Microsoft Fabric notebook environment.
#
# Fabric-specific dependencies:
# - Microsoft Fabric Synapse PySpark runtime with a pre-created `spark`
#   SparkSession and Delta Lake support.
# - Fabric table inputs/outputs referenced as `core.t_fl_transactions` (source)
#   and `dbo.f_transactions_reporting` (target).
#
# Notebook-only instructions / behavior:
# - Relies on the notebook Spark session and cell order.
# - `display(...)` calls and original Markdown instructions remain in the source
#   notebook.
#
# Python dependencies: pyspark
# =============================================================================

# -----------------------------------------------------------------------------
# Notebook cell 1 (code cell 1 of 13)
# -----------------------------------------------------------------------------
from pyspark.sql import functions as F
from datetime import datetime, timedelta

# -----------------------------------------------------------------------------
# Notebook cell 3 (code cell 2 of 13)
# -----------------------------------------------------------------------------
SOURCE_TABLE = "core.t_fl_transactions"

TARGET_TABLE = "dbo.f_transactions_reporting"

FUTURE_BUFFER_DAYS = 30

# -----------------------------------------------------------------------------
# Notebook cell 5 (code cell 3 of 13)
# -----------------------------------------------------------------------------
today = datetime.now().date()

last_year = today.year - 1

min_dim_date = datetime(
    last_year,
    1,
    1
).date()

max_dim_date = (
    today
    + timedelta(
        days=FUTURE_BUFFER_DAYS
    )
)

print(
    f"Rapportintervall: "
    f"{min_dim_date} -> {max_dim_date}"
)

# -----------------------------------------------------------------------------
# Notebook cell 7 (code cell 4 of 13)
# -----------------------------------------------------------------------------
df_tx = (

    spark.read.table(
        SOURCE_TABLE
    )

    .select(
        "TransactionID",
        "StartDate",
        "FuelID"
    )

    .filter(
        (
            F.col("StartDate")
            >= F.lit(min_dim_date)
        )
        &
        (
            F.col("StartDate")
            <= F.lit(max_dim_date)
        )
    )

)

df_fuels = (

    spark.read.table(
        "core.t_fd_fuels"
    )

    .select(
        "FuelID",
        "FuelTypeID"
    )

    .dropDuplicates(
        ["FuelID"]
    )

)

df_reporting = (

    df_tx.alias("t")

    .join(
        df_fuels.alias("f"),
        F.col("t.FuelID")
        ==
        F.col("f.FuelID"),
        "left"
    )

    .select(
        "t.TransactionID",
        "t.StartDate",
        "f.FuelTypeID"
    )

)

print(
    f"Antal transaktioner efter filtrering: "
    f"{df_reporting.count():,}"
)

# -----------------------------------------------------------------------------
# Notebook cell 9 (code cell 5 of 13)
# -----------------------------------------------------------------------------
df_reporting = (

    df_reporting

    .withColumn(
        "DateKey",
        F.date_format(
            F.to_date("StartDate"),
            "yyyyMMdd"
        ).cast("int")
    )

    .select(
        "TransactionID",
        "DateKey",
        "FuelTypeID"
    )

)

# -----------------------------------------------------------------------------
# Notebook cell 11 (code cell 6 of 13)
# -----------------------------------------------------------------------------
# Verifierar om samma TransactionID förekommer flera gånger
# innan deduplicering genomförs.

duplicate_tx = (

    df_reporting

    .groupBy(
        "TransactionID"
    )

    .count()

    .filter(
        F.col("count") > 1
    )

)

duplicate_count = duplicate_tx.count()

print(
    f"Dubbletter före deduplicering: "
    f"{duplicate_count:,}"
)

# -----------------------------------------------------------------------------
# Notebook cell 13 (code cell 7 of 13)
# -----------------------------------------------------------------------------
df_reporting = (

    df_reporting

    .dropDuplicates(
        ["TransactionID"]
    )

)

# -----------------------------------------------------------------------------
# Notebook cell 15 (code cell 8 of 13)
# -----------------------------------------------------------------------------
row_count = df_reporting.count()

print(
    f"Antal transaktioner: {row_count:,}"
)

# -----------------------------------------------------------------------------
# Notebook cell 17 (code cell 9 of 13)
# -----------------------------------------------------------------------------
date_check = (
    df_reporting
    .agg(
        F.min("DateKey").alias("MinDate"),
        F.max("DateKey").alias("MaxDate")
    )
)

display(date_check)

# -----------------------------------------------------------------------------
# Notebook cell 19 (code cell 10 of 13)
# -----------------------------------------------------------------------------
max_tx_date = (
    df_reporting
    .agg(F.max("DateKey").alias("MaxDateKey"))
    .first()["MaxDateKey"]
)

max_tx_date = datetime.strptime(
    str(max_tx_date),
    "%Y%m%d"
).date()

print(
    f"Sista datum i transaktionsunderlaget: "
    f"{max_tx_date}"
)

print(
    f"Sista tillåtna datum enligt rapportlogiken: "
    f"{max_dim_date}"
)

# -----------------------------------------------------------------------------
# Notebook cell 21 (code cell 11 of 13)
# -----------------------------------------------------------------------------
date_range = (

    spark.range(1)

    .select(
        F.explode(
            F.sequence(
                F.lit(min_dim_date),
                F.lit(max_dim_date)
            )
        ).alias("CalendarDate")
    )

    .withColumn(
        "DateKey",
        F.date_format(
            "CalendarDate",
            "yyyyMMdd"
        ).cast("int")
    )

)

missing_datekeys = (

    df_reporting

    .select(
        "DateKey"
    )

    .distinct()

    .join(
        date_range.select(
            "DateKey"
        ),
        "DateKey",
        "left_anti"
    )

)

missing_count = missing_datekeys.count()

if missing_count > 0:

    raise ValueError(
        f"{missing_count} DateKeys saknas "
        f"i rapportkalendern."
    )

print(
    "VALIDERING GODKÄND | "
    "Alla DateKeys finns i rapportkalendern."
)

# -----------------------------------------------------------------------------
# Notebook cell 23 (code cell 12 of 13)
# -----------------------------------------------------------------------------
(
    df_reporting

    .write

    .format("delta")

    .mode("overwrite")

    .option(
        "overwriteSchema",
        "true"
    )

    .saveAsTable(
        TARGET_TABLE
    )
)

# -----------------------------------------------------------------------------
# Notebook cell 25 (code cell 13 of 13)
# -----------------------------------------------------------------------------
df_verify = spark.read.table(
    TARGET_TABLE
)

print(
    f"Slutligt antal rader: "
    f"{df_verify.count():,}"
)

display(
    df_verify.limit(10)
)
