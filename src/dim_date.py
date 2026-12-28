# =============================================================================
# Fuel Transaction Anomaly Detection — extracted Python/PySpark source
#
# Source notebook : notebooks/D_dim_date.ipynb
# Code cells      : 2 (preserved in original notebook order)
# Notes           : Code and Swedish comments are preserved verbatim.
#                   Execution outputs and Markdown narrative are not included.
#
# NOT INDEPENDENTLY EXECUTABLE — PORTFOLIO SOURCE EXPORT
# This file is not a standalone script or runnable reproduction. It depends on
# the original Microsoft Fabric notebook environment.
#
# Fabric-specific dependencies:
# - Microsoft Fabric Synapse PySpark runtime with a pre-created `spark`
#   SparkSession, Spark SQL and Delta Lake support.
# - Reads Spark catalog table `t_anomaly_results_pbi_v2` when it exists and
#   writes Delta table `t_dim_date` via `saveAsTable`.
#
# Notebook-only instructions / behavior:
# - Relies on the notebook Spark session and cell order.
# - Original Markdown instructions remain in the source notebook.
#
# Python dependencies: pyspark
# =============================================================================

# -----------------------------------------------------------------------------
# Notebook cell 0 (code cell 1 of 2)
# -----------------------------------------------------------------------------
# =================================================================
# IMPORTER
# =================================================================

from datetime import datetime, timedelta

from pyspark.sql import functions as F

from pyspark.sql.functions import (
    col,
    explode,
    year,
    month,
    quarter,
    weekofyear,
    when,
    dayofweek,
    concat,
    lit,
    date_format
)

# -----------------------------------------------------------------------------
# Notebook cell 2 (code cell 2 of 2)
# -----------------------------------------------------------------------------
# =================================================================
# GENERERING AV INTERNATIONELL TIDSDIMENSION (t_dim_date)
# =================================================================

FUTURE_BUFFER_DAYS = 30
ANOMALY_TABLE = "t_anomaly_results_pbi_v2"
DATE_TABLE = "t_dim_date"


# =================================================================
# 1. BERÄKNA KALENDERNS STARTDATUM
# =================================================================

today = datetime.now().date()

last_year = today.year - 1

start_date_str = f"{last_year}-01-01"


# =================================================================
# 2. HÄMTA SENASTE DATUM FRÅN AVVIKELSETABELLEN
# =================================================================

if spark.catalog.tableExists(ANOMALY_TABLE):

    latest_anomaly_date = (
        spark.read
        .table(ANOMALY_TABLE)
        .select(
            F.max(
                F.to_date("StartDate")
            ).alias("LatestAnomalyDate")
        )
        .first()["LatestAnomalyDate"]
    )

else:
    print(
        f"⚠️ Tabellen '{ANOMALY_TABLE}' finns inte. "
        "Dagens datum används som utgångspunkt."
    )

    latest_anomaly_date = None


# Om tabellen finns men är tom
if latest_anomaly_date is None:
    latest_anomaly_date = today


# =================================================================
# 3. BERÄKNA KALENDERNS SLUTDATUM
# =================================================================

# Välj det senaste av:
# 1. dagens datum
# 2. senaste StartDate i avvikelsetabellen
last_relevant_date = max(
    today,
    latest_anomaly_date
)

# Lägg på 30 dagar från det senaste relevanta datumet
end_date = (
    last_relevant_date
    + timedelta(days=FUTURE_BUFFER_DAYS)
)

end_date_str = end_date.strftime("%Y-%m-%d")


print(
    f"📅 Genererar datumdimension från "
    f"{start_date_str} till {end_date_str}"
)

print(
    f"📌 Dagens datum: "
    f"{today}"
)

print(
    f"🔄 Senaste anomalidatum: "
    f"{latest_anomaly_date}"
)

print(
    f"🛟 Kalendern förlängs "
    f"{FUTURE_BUFFER_DAYS} dagar efter "
    f"{last_relevant_date}"
)


# =================================================================
# 4. GENERERA DATUMRADER
# =================================================================

df_date = (
    spark.sql(
        f"""
        SELECT sequence(
            to_date('{start_date_str}'),
            to_date('{end_date_str}'),
            interval 1 day
        ) AS date_array
        """
    )
    .withColumn(
        "Datum",
        explode("date_array")
    )
    .drop("date_array")
)


# =================================================================
# 5. BERÄKNING AV TIDSENHETER
# ISO-standardiserad veckologik: måndag = 1
# =================================================================

df_base = df_date.select(
    col("Datum"),

    date_format(
        col("Datum"),
        "yyyyMMdd"
    ).cast("int").alias("DateKey"),

    year("Datum").alias("År"),

    month("Datum").alias("Månad_Nr"),

    quarter("Datum").alias("Kvartal"),

    weekofyear("Datum").alias("Vecka_Nr"),

    when(
        dayofweek(col("Datum")) == 1,
        7
    )
    .otherwise(
        dayofweek(col("Datum")) - 1
    )
    .alias("Dag_Nr"),

    date_format(
        "Datum",
        "yyyy-MM"
    ).alias("ÅrMånad")
)


# =================================================================
# 6. SVENSKA OCH ENGELSKA NAMN
# Kolumnnamnen är oförändrade
# =================================================================

df_final = (
    df_base

    .withColumn(
        "Månad_SV",

        when(col("Månad_Nr") == 1, "Januari")
        .when(col("Månad_Nr") == 2, "Februari")
        .when(col("Månad_Nr") == 3, "Mars")
        .when(col("Månad_Nr") == 4, "April")
        .when(col("Månad_Nr") == 5, "Maj")
        .when(col("Månad_Nr") == 6, "Juni")
        .when(col("Månad_Nr") == 7, "Juli")
        .when(col("Månad_Nr") == 8, "Augusti")
        .when(col("Månad_Nr") == 9, "September")
        .when(col("Månad_Nr") == 10, "Oktober")
        .when(col("Månad_Nr") == 11, "November")
        .when(col("Månad_Nr") == 12, "December")
    )

    .withColumn(
        "Month_EN",

        when(col("Månad_Nr") == 1, "January")
        .when(col("Månad_Nr") == 2, "February")
        .when(col("Månad_Nr") == 3, "March")
        .when(col("Månad_Nr") == 4, "April")
        .when(col("Månad_Nr") == 5, "May")
        .when(col("Månad_Nr") == 6, "June")
        .when(col("Månad_Nr") == 7, "July")
        .when(col("Månad_Nr") == 8, "August")
        .when(col("Månad_Nr") == 9, "September")
        .when(col("Månad_Nr") == 10, "October")
        .when(col("Månad_Nr") == 11, "November")
        .when(col("Månad_Nr") == 12, "December")
    )

    .withColumn(
        "Veckodag_SV",

        when(col("Dag_Nr") == 1, "Måndag")
        .when(col("Dag_Nr") == 2, "Tisdag")
        .when(col("Dag_Nr") == 3, "Onsdag")
        .when(col("Dag_Nr") == 4, "Torsdag")
        .when(col("Dag_Nr") == 5, "Fredag")
        .when(col("Dag_Nr") == 6, "Lördag")
        .when(col("Dag_Nr") == 7, "Söndag")
    )

    .withColumn(
        "Weekday_EN",

        when(col("Dag_Nr") == 1, "Monday")
        .when(col("Dag_Nr") == 2, "Tuesday")
        .when(col("Dag_Nr") == 3, "Wednesday")
        .when(col("Dag_Nr") == 4, "Thursday")
        .when(col("Dag_Nr") == 5, "Friday")
        .when(col("Dag_Nr") == 6, "Saturday")
        .when(col("Dag_Nr") == 7, "Sunday")
    )

    .withColumn(
        "Vecka_SV",

        concat(
            lit("v. "),
            col("Vecka_Nr").cast("string")
        )
    )

    .withColumn(
        "Week_EN",

        concat(
            lit("w. "),
            col("Vecka_Nr").cast("string")
        )
    )
)


# =================================================================
# 7. KONTROLL FÖRE SKRIVNING
# =================================================================

date_control = (
    df_final
    .select(
        F.min("Datum").alias("MinDate"),
        F.max("Datum").alias("MaxDate"),
        F.count("*").alias("RowCount")
    )
    .first()
)

print(
    f"🔍 Kontrollerat datumintervall: "
    f"{date_control['MinDate']} till "
    f"{date_control['MaxDate']}"
)

print(
    f"🔢 Antal datumrader: "
    f"{date_control['RowCount']}"
)

if date_control["MaxDate"] != end_date:
    raise RuntimeError(
        "Datumdimensionens slutdatum matchar inte "
        "det beräknade slutdatumet."
    )


# =================================================================
# 8. LAGRING OCH ÖVERSKRIVNING AV DIMENSIONSTABELLEN
# =================================================================

(
    df_final
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(DATE_TABLE)
)


# =================================================================
# 9. LÄS TILLBAKA OCH VERIFIERA TABELLEN
# =================================================================

written_control = (
    spark.read
    .table(DATE_TABLE)
    .select(
        F.min("Datum").alias("MinDate"),
        F.max("Datum").alias("MaxDate"),
        F.count("*").alias("RowCount")
    )
    .first()
)

print(
    f"✅ Tidsdimensionstabellen '{DATE_TABLE}' "
    "har uppdaterats och är tillgänglig för rapportvyn."
)

print(
    f"📅 Sparat datumintervall: "
    f"{written_control['MinDate']} till "
    f"{written_control['MaxDate']}"
)

print(
    f"📊 Sparat antal datumrader: "
    f"{written_control['RowCount']}"
)
