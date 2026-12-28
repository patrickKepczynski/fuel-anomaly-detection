# =============================================================================
# Fuel Transaction Anomaly Detection — extracted Python/PySpark source
#
# Source notebook : notebooks/C_fuel_risk_scoring_LOF.ipynb
# Code cells      : 26 (preserved in original notebook order)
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
# - Lakehouse relative Delta input paths `Tables/core/t_fl_transactions` and
#   `Tables/core/t_fd_fuels`.
# - Lakehouse baseline tables `fuel_baseline_metrics_VARIED`,
#   `fuel_baseline_metrics_HEAVY`, `fuel_dest_baseline_VARIED` and
#   `fuel_dest_baseline_HEAVY`.
# - Fabric/workspace MLflow Model Registry: loads the registered Production
#   models `Fuel_Anomaly_LOF_VARIED` and `Fuel_Anomaly_LOF_HEAVY` via
#   `mlflow.sklearn.load_model("models:/...")`.
# - Writes the target Delta table `t_anomaly_results_pbi_v2` in PROD (the TEST
#   target is configured in code).
#
# Notebook-only instructions / behavior:
# - Cells must run top-to-bottom in the Fabric notebook with variables and
#   objects kept in the notebook kernel.
# - `display(...)` calls and inline validation checkpoints rely on the notebook
#   runtime.
# - Trailing diagnostic cells and original Markdown instructions remain in the
#   source notebook.
#
# Python dependencies: pyspark, pandas, numpy, scikit-learn, shap, mlflow
# =============================================================================

# -----------------------------------------------------------------------------
# Notebook cell 2 (code cell 1 of 26)
# -----------------------------------------------------------------------------
# 1.1 Läser in bibliotek och definierar verksamhetsregler

# Bibliotek för Spark, pandas, numeriska beräkningar, LOF, SHAP, hashning och MLflow importeras.
# Regelgränserna samlas i samma block så att hårdregler och triggerklassificering använder identiska värden.


import mlflow, pandas as pd, numpy as np, shap, hashlib
from datetime import datetime
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline
from pyspark.sql import functions as F
from pyspark.sql.window import Window

RULE_NANO_AMOUNT_LIMIT       = 0.005  # Mängd kritiskt nära noll
RULE_WEIGHT_DIFF_LIMIT       = 0.01   # 1% gräns för vågavvikelse
RULE_VARIED_MICRO_LIMIT      = 0.05   # Mikromängd för maskiner/bilar
RULE_HEAVY_MICRO_LIMIT       = 5.0    # Mikromängd för tåg/båt
RULE_MIN_VOLUME_DEVIATION_PCT = 0.50
RULE_MIN_GROUP_COUNT         = 2
RULE_TRUCK_MIN_EMPTY_WEIGHT  = 9.0
RULE_RARE_ROUTE_MAX_COUNT_3Y = 20
RULE_RARE_ROUTE_MAX_COUNT_PREV_YEAR = 2

RULE_DEST_683_MICRO_LIMIT = 0.02;  RULE_DEST_683_MAX_LIMIT = 5.0
RULE_DEST_684_MICRO_LIMIT = 0.05;  RULE_DEST_684_MAX_LIMIT = 1.0
RULE_FUEL_1264_MICRO_LIMIT = 0.01; RULE_FUEL_1264_MAX_LIMIT = 2.0

# -----------------------------------------------------------------------------
# Notebook cell 4 (code cell 2 of 26)
# -----------------------------------------------------------------------------
# 1.2 Anger miljö, resultattabell och triggeråteranvändning

# Miljövalet kopplas till rätt resultattabell och styr om befintliga triggers får återanvändas.
# En okänd miljö stoppas innan notebooken kan nå den skrivande exportcellen.

ENVIRONMENT = "PROD"

# True = räkna om samtliga aktuella triggers
# False = återanvänd triggers när hash och modell är oförändrade
FORCE_TRIGGER_RECLASSIFICATION = False

TARGET_TABLES = {
    "TEST": "t_anomaly_results_pbi_test",
    "PROD": "t_anomaly_results_pbi_v2",
}

try:
    TARGET_TABLE = TARGET_TABLES[ENVIRONMENT]
except KeyError:
    raise ValueError(
        f"Okänd miljö: {ENVIRONMENT}. "
        f"Tillåtna värden är {list(TARGET_TABLES)}."
    )

print(f"STEG 1.2 | Miljö: {ENVIRONMENT}")
print(f"STEG 1.2 | Resultattabell: {TARGET_TABLE}")

# -----------------------------------------------------------------------------
# Notebook cell 6 (code cell 3 of 26)
# -----------------------------------------------------------------------------
# 2.1 Definierar modellnamn och funktion för modellinläsning  

# Modellnamnen och hjälpfunktionen för inläsning från MLflow Model Registry definieras.
# Funktionen kräver exakt en Production-version och returnerar både modellobjekt och versionsnummer.

client = MlflowClient()

VARIED_MODEL_NAME = (
    "Fuel_Anomaly_LOF_VARIED"
)

HEAVY_MODEL_NAME = (
    "Fuel_Anomaly_LOF_HEAVY"
)


def load_production_model(
    model_name
):
    production_versions = (
        client.get_latest_versions(
            model_name,
            stages=[
                "Production"
            ]
        )
    )

    if len(
        production_versions
    ) != 1:
        raise RuntimeError(
            "Förväntade exakt en Production-version för "
            f"{model_name}, men hittade "
            f"{len(production_versions)}."
        )

    model_version = (
        production_versions[0]
    )

    version = str(
        model_version.version
    )

    model = mlflow.sklearn.load_model(
        f"models:/{model_name}/{version}"
    )

    print(
        "STEG 2.2 | Produktionsmodell laddad:",
        model_name,
        "| version:",
        version
    )

    return (
        model,
        version
    )


# 2.2 Läser produktionsmodellerna för VARIED och HEAVY  

# De registrerade Production-modellerna för VARIED och HEAVY läses in var för sig.
# Scoringboken använder färdigtränade pipelines och genomför ingen ny modellträning.

model_varied, version_varied = (
    load_production_model(
        VARIED_MODEL_NAME
    )
)


model_heavy, version_heavy = (
    load_production_model(
        HEAVY_MODEL_NAME
    )
)

# 2.3 Kontrollerar modellversionerna  

# Inlästa modellnamn och versionsnummer skrivs ut som körningens modellspårbarhet.
# Kontrollen gör det möjligt att i efterhand se vilken version som producerade resultatet.

print(
    "STEG 2 KLART | Produktionsmodellerna är laddade."
)

print(
    "VARIED:",
    VARIED_MODEL_NAME,
    "| version:",
    version_varied
)

print(
    "HEAVY:",
    HEAVY_MODEL_NAME,
    "| version:",
    version_heavy
)

# -----------------------------------------------------------------------------
# Notebook cell 8 (code cell 4 of 26)
# -----------------------------------------------------------------------------
# 3.1 Definierar tidsfönster för modellreferens och Power BI  

# Modellreferensen omfattar tre år fram till körningstidpunkten, medan rapportperioden omfattar föregående och innevarande kalenderår.
# Rader efter körningstidpunkten kan ingå i rapportperioden och scoras, men utesluts från den historiska referensen.

scoring_run_time = pd.Timestamp.now()

model_reference_start = (
    scoring_run_time
    - pd.DateOffset(years=3)
).normalize()

model_reference_end = scoring_run_time

pbi_start_date = pd.Timestamp(
    year=scoring_run_time.year - 1,
    month=1,
    day=1
)

pbi_end_date = pd.Timestamp(
    year=scoring_run_time.year,
    month=12,
    day=31,
    hour=23,
    minute=59,
    second=59
)

model_reference_start_str = (
    model_reference_start.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
)

model_reference_end_str = (
    model_reference_end.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
)

pbi_start_date_str = (
    pbi_start_date.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
)

pbi_end_date_str = (
    pbi_end_date.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
)

print("STEG 3.1 | Scoringens tidsfönster är konfigurerade.")

print(
    "STEG 3.1 | Modellreferens:",
    model_reference_start_str,
    "till",
    model_reference_end_str
)

print(
    "STEG 3.1 | Rapportperiod:",
    pbi_start_date_str,
    "till",
    pbi_end_date_str
)

# 3.2 Läser transaktioner och bränsledata  

# Transaktioner och bränsledata läses från Delta Lake och kopplas samman via FuelID.
# En left join bevarar transaktioner även när motsvarande bränslepost saknas.

df_tx = (
    spark.read
    .format("delta")
    .load("Tables/core/t_fl_transactions")
    .where(
        F.col("StartDate")
        >= F.lit(model_reference_start_str)
    )
)

df_fuels = (
    spark.read
    .format("delta")
    .load("Tables/core/t_fd_fuels")
)

df_joined = (
    df_tx.alias("t")
    .join(df_fuels.alias("f"), F.col("t.FuelID") == F.col("f.FuelID"), "left")
    .select("t.*", "f.FuelTypeID")
)

# 3.3 Skapar grundtvättat scoringunderlag i Spark  

# Datum, mängd, vikter och nyckelkolumner konverteras till de datatyper som senare beräkningar kräver.
# Saknad-flaggor skapas före imputering så att ursprungliga nullvärden kan återställas efter scoring.

df_base = (
    df_joined
    .withColumn("StartDate",       F.to_timestamp("StartDate"))
    .withColumn("Amount",          F.regexp_replace(F.col("Amount").cast("string"), ",", ".").cast("double"))
    .withColumn("WeightIn",        F.regexp_replace(F.col("WeightIn").cast("string"), ",", ".").cast("double"))
    .withColumn("WeightOut",       F.regexp_replace(F.col("WeightOut").cast("string"), ",", ".").cast("double"))
    .withColumn("FuelID",          F.col("FuelID").cast("int"))
    .withColumn("FuelTypeID",      F.col("FuelTypeID").cast("int"))
    .withColumn("TransportTypeID", F.col("TransportTypeID").cast("int"))
    .withColumn("SourcePlaceID",   F.col("SourcePlaceID").cast("int"))
    .withColumn("DestPlaceID",     F.col("DestPlaceID").cast("int"))
    .withColumn("TransactionID",   F.col("TransactionID").cast("long"))
    .withColumn("WeightIn_Missing",  F.when(F.col("WeightIn").isNull(), 1).otherwise(0))
    .withColumn("WeightOut_Missing", F.when(F.col("WeightOut").isNull(), 1).otherwise(0))
)

print("STEG 3 KLART | Källdata är inläst, sammanfogad och grundtvättad i Spark.")

# -----------------------------------------------------------------------------
# Notebook cell 10 (code cell 5 of 26)
# -----------------------------------------------------------------------------
# 4.1 Tilldelar modellpopulation och skapar logaritmerade grundfeatures

# TransportTypeID delar underlaget i VARIED och HEAVY, och mängd samt vikter logtransformeras.
# Log1p dämpar stora numeriska skillnader samtidigt som nollvärden kan behållas.

df_feat_source = (
    df_base
    .withColumn(
        "_Model_Population",
        F.when(
            F.col("TransportTypeID").isin(2, 3),
            F.lit("HEAVY")
        )
        .otherwise(
            F.lit("VARIED")
        )
    )
    .withColumn(
        "Log_Amount",
        F.log1p(
            F.col("Amount")
        )
    )
    .withColumn(
        "Log_WeightIn",
        F.log1p(
            F.col("WeightIn")
        )
    )
    .withColumn(
        "Log_WeightOut",
        F.log1p(
            F.col("WeightOut")
        )
    )
)


# 4.2 Separerar historisk referens från scoringpopulation  

# Historik till och med körningstidpunkten används som referens, medan rapportperiodens rader bildar scoringpopulationen.
# Uppdelningen hindrar framtidsdaterade transaktioner från att påverka historiska antal och fördelningar.

df_reference = (
    df_feat_source
    .filter(
        (
            F.col("StartDate")
            >= F.lit(model_reference_start_str)
        )
        &
        (
            F.col("StartDate")
            <= F.lit(model_reference_end_str)
        )
    )
)

df_scoring_population = (
    df_feat_source
    .filter(
        (
            F.col("StartDate")
            >= F.lit(pbi_start_date_str)
        )
        &
        (
            F.col("StartDate")
            <= F.lit(pbi_end_date_str)
        )
    )
)


# 4.3 Definierar grupperingsnycklar och historiska fönster  

# Destinationsnyckeln och ruttnyckeln definierar vilka transaktioner som ska jämföras historiskt.
# Ruttgruppen kompletterar artikel, transporttyp och destination med SourcePlaceID.

dest_group_cols = [
    "FuelID",
    "TransportTypeID",
    "DestPlaceID"
]

route_group_cols = [
    "FuelID",
    "TransportTypeID",
    "SourcePlaceID",
    "DestPlaceID"
]


# 4.4 Beräknar historiska förekomster och frekvensranker  

# Historiska gruppantal och frekvensranker beräknas separat inom VARIED och HEAVY.
# Percent rank uttrycker hur vanlig destinationen eller rutten är relativt den egna modellpopulationen.

dest_reference_w = (
    Window
    .partitionBy(
        *dest_group_cols
    )
)

route_reference_w = (
    Window
    .partitionBy(
        *route_group_cols
    )
)

dest_frequency_rank_w = (
    Window
    .partitionBy(
        "_Model_Population"
    )
    .orderBy(
        F.col("Dest_Occurrence_Count")
    )
)

route_frequency_rank_w = (
    Window
    .partitionBy(
        "_Model_Population"
    )
    .orderBy(
        F.col("Route_Occurrence_Count")
    )
)


df_reference_ranked = (
    df_reference
    .withColumn(
        "Dest_Occurrence_Count",
        F.count("*").over(
            dest_reference_w
        )
    )
    .withColumn(
        "Route_Occurrence_Count",
        F.count("*").over(
            route_reference_w
        )
    )
    .withColumn(
        "Relative_Dest_Frequency",
        F.percent_rank().over(
            dest_frequency_rank_w
        )
    )
    .withColumn(
        "Relative_Route_Frequency",
        F.percent_rank().over(
            route_frequency_rank_w
        )
    )
)


# 4.5 Skapar destinationsreferens och ruttreferens  

# En unik destinationsreferens och en unik ruttreferens sammanställer antal, frekvens och sorterad mängdhistorik.
# Referenstabellerna får en rad per gruppnyckel för att ge entydiga anslutningar.

dest_reference = (
    df_reference_ranked
    .groupBy(
        *dest_group_cols
    )
    .agg(
        F.first(
            "Dest_Occurrence_Count",
            ignorenulls=True
        ).alias(
            "Ref_Dest_Occurrence_Count"
        ),

        F.first(
            "Relative_Dest_Frequency",
            ignorenulls=True
        ).alias(
            "Ref_Relative_Dest_Frequency"
        ),

        F.array_sort(
            F.collect_list(
                "Log_Amount"
            )
        ).alias(
            "Dest_Log_Amount_Reference"
        )
    )
)


route_reference = (
    df_reference_ranked
    .groupBy(
        *route_group_cols
    )
    .agg(
        F.first(
            "Route_Occurrence_Count",
            ignorenulls=True
        ).alias(
            "Ref_Route_Occurrence_Count"
        ),

        F.first(
            "Relative_Route_Frequency",
            ignorenulls=True
        ).alias(
            "Ref_Relative_Route_Frequency"
        ),

        F.array_sort(
            F.collect_list(
                "Log_Amount"
            )
        ).alias(
            "Route_Log_Amount_Reference"
        )
    )
)


# 4.6 Ansluter historiska referenser till scoringpopulationen  

# Destinations- och ruttreferenserna ansluts till varje rad som ska scoras.
# Left joins låter nya destinationer och rutter finnas kvar så att fallbacklogiken kan hantera dem.

df_feat = (
    df_scoring_population
    .join(
        dest_reference,
        on=dest_group_cols,
        how="left"
    )
    .join(
        route_reference,
        on=route_group_cols,
        how="left"
    )
)

# 4.7 Anger referensstatus och historiska frekvensfeatures  

# Referensstatus skiljer exakt ruttmatchning, destinationsfallback och helt ny destination.
# Historiska frekvensfeatures sätts till noll när motsvarande grupp saknas i referensperioden.

df_feat = (
    df_feat
    .withColumn(
        "Rank_Reference_Status",
        F.when(
            F.col(
                "Ref_Route_Occurrence_Count"
            ).isNotNull(),
            F.lit(
                "EXACT_ROUTE_REFERENCE"
            )
        )
        .when(
            F.col(
                "Ref_Dest_Occurrence_Count"
            ).isNotNull(),
            F.lit(
                "DESTINATION_FALLBACK"
            )
        )
        .otherwise(
            F.lit(
                "NEW_DESTINATION"
            )
        )
    )
)


df_feat = (
    df_feat
    .withColumn(
        "Dest_Occurrence_Count",
        F.coalesce(
            F.col(
                "Ref_Dest_Occurrence_Count"
            ),
            F.lit(0)
        )
    )
    .withColumn(
        "Route_Occurrence_Count",
        F.coalesce(
            F.col(
                "Ref_Route_Occurrence_Count"
            ),
            F.lit(0)
        )
    )
    .withColumn(
        "Relative_Dest_Frequency",
        F.coalesce(
            F.col(
                "Ref_Relative_Dest_Frequency"
            ),
            F.lit(0.0)
        )
    )
    .withColumn(
        "Relative_Route_Frequency",
        F.coalesce(
            F.col(
                "Ref_Relative_Route_Frequency"
            ),
            F.lit(0.0)
        )
    )
)


# Rangvärdet jämför scoringvärdet med den sorterade historiken i samma grupp.
# Antalet historiska värden under scoringvärdet divideras med antal historiska värden minus ett, vilket skalar positionen till intervallet 0 till 1.

# -----------------------------------------------------------------------------
# Notebook cell 12 (code cell 6 of 26)
# -----------------------------------------------------------------------------
# 4.8 Beräknar mängdrank mot destination och rutt  

# Mängdens position beräknas mot de historiska fördelningarna för destination och rutt.
# En ny rutt kan använda destinationsrank, medan en ny destination får det neutrala fallbackvärdet 0,5.

df_feat = (
    df_feat
    .withColumn(
        "_Dest_Amount_Lower_Count",
        F.when(
            F.col(
                "Dest_Log_Amount_Reference"
            ).isNotNull(),
            F.size(
                F.filter(
                    F.col(
                        "Dest_Log_Amount_Reference"
                    ),
                    lambda value: (
                        value
                        < F.col("Log_Amount")
                    )
                )
            )
        )
    )
    .withColumn(
        "_Dest_Amount_Reference_Count",
        F.when(
            F.col(
                "Dest_Log_Amount_Reference"
            ).isNotNull(),
            F.size(
                F.col(
                    "Dest_Log_Amount_Reference"
                )
            )
        )
    )
    .withColumn(
        "Relative_Amount_Dest_Segment",
        F.when(
            F.col(
                "_Dest_Amount_Reference_Count"
            ) > 1,
            (
                F.col(
                    "_Dest_Amount_Lower_Count"
                ).cast("double")
                /
                (
                    F.col(
                        "_Dest_Amount_Reference_Count"
                    )
                    - F.lit(1)
                ).cast("double")
            )
        )
        .when(
            F.col(
                "_Dest_Amount_Reference_Count"
            ) == 1,
            F.lit(0.0)
        )
        .otherwise(
            F.lit(0.5)
        )
    )
)


df_feat = (
    df_feat
    .withColumn(
        "_Route_Amount_Lower_Count",
        F.when(
            F.col(
                "Route_Log_Amount_Reference"
            ).isNotNull(),
            F.size(
                F.filter(
                    F.col(
                        "Route_Log_Amount_Reference"
                    ),
                    lambda value: (
                        value
                        < F.col("Log_Amount")
                    )
                )
            )
        )
    )
    .withColumn(
        "_Route_Amount_Reference_Count",
        F.when(
            F.col(
                "Route_Log_Amount_Reference"
            ).isNotNull(),
            F.size(
                F.col(
                    "Route_Log_Amount_Reference"
                )
            )
        )
    )
    .withColumn(
        "Relative_Amount_Route_Segment",
        F.when(
            F.col(
                "_Route_Amount_Reference_Count"
            ) > 1,
            (
                F.col(
                    "_Route_Amount_Lower_Count"
                ).cast("double")
                /
                (
                    F.col(
                        "_Route_Amount_Reference_Count"
                    )
                    - F.lit(1)
                ).cast("double")
            )
        )
        .when(
            F.col(
                "_Route_Amount_Reference_Count"
            ) == 1,
            F.lit(0.0)
        )
        .when(
            F.col(
                "Ref_Dest_Occurrence_Count"
            ).isNotNull(),
            F.col(
                "Relative_Amount_Dest_Segment"
            )
        )
        .otherwise(
            F.lit(0.5)
        )
    )
)


# 4.9 Begränsar rankfeatures och tar bort interna referenskolumner

# Relativa rankfeatures begränsas till intervallet 0 till 1 och interna hjälpkolumner tas bort.
# Rank_Reference_Status behålls tillfälligt för kvalitetskontroll men ingår inte i modellens featurekontrakt.

for rank_column in [
    "Relative_Dest_Frequency",
    "Relative_Route_Frequency",
    "Relative_Amount_Dest_Segment",
    "Relative_Amount_Route_Segment"
]:

    df_feat = (
        df_feat
        .withColumn(
            rank_column,
            F.greatest(
                F.lit(0.0),
                F.least(
                    F.lit(1.0),
                    F.col(rank_column)
                )
            )
        )
    )


df_feat = (
    df_feat
    .drop(
        "Ref_Dest_Occurrence_Count",
        "Ref_Route_Occurrence_Count",
        "Ref_Relative_Dest_Frequency",
        "Ref_Relative_Route_Frequency",
        "Dest_Log_Amount_Reference",
        "Route_Log_Amount_Reference",
        "_Dest_Amount_Lower_Count",
        "_Dest_Amount_Reference_Count",
        "_Route_Amount_Lower_Count",
        "_Route_Amount_Reference_Count"
    )
)


df_feat = (
    df_feat
    .withColumn(
        "Is_Same_Source_Dest",
        F.when(F.col("SourcePlaceID") == F.col("DestPlaceID"), 1).otherwise(0)
    )
)

# weight_delta = skillnaden mellan in- och utvikt
# diff = hur mycket detta avviker från registrerad Amount
df_feat = (
    df_feat
    .withColumn("weight_delta", F.abs(F.col("WeightIn") - F.col("WeightOut")))
    .withColumn("diff_varied", F.abs(F.col("weight_delta") - F.col("Amount")))
    .withColumn(
        "vag_anvand_varied",
        (
            (F.col("TransportTypeID") == 1) &
            F.col("WeightIn").isNotNull() & (F.col("WeightIn") > 0) &
            F.col("WeightOut").isNotNull() & (F.col("WeightOut") > 0) &
            (F.coalesce(F.col("FuelTypeID"), F.lit(-1)) != 0)
        )
    )
)

# abs betyder absolutbelopp och gör skillnaden positiv oavsett vilket värde som är störst.
# För tågrader summerar train_diff den absoluta skillnaden mellan WeightIn och Amount med WeightOut för att beskriva avvikelsen mellan registrerad mängd och viktflöde.
df_feat = (
    df_feat
    .withColumn(
        "heavy_has_weight",
        (
            (F.col("TransportTypeID") == 3) &
            (F.coalesce(F.col("FuelTypeID"), F.lit(-1)) != 0) &
            F.col("WeightIn").isNotNull() & (F.col("WeightIn") > 0)
        )
    )
    .withColumn(
        "train_diff",
        F.abs(F.col("WeightIn") - F.col("Amount")) + F.coalesce(F.col("WeightOut"), F.lit(0.0))
    )
)

df_feat = (
    df_feat
    .withColumn(
        "Payload_Mismatch_Score",
        F.when(
            F.col("heavy_has_weight"),
            F.col("train_diff") / (F.coalesce(F.col("Amount"), F.lit(0.0)) + F.lit(0.01))
        ).when(
            F.col("vag_anvand_varied"),
            F.col("diff_varied") / (F.coalesce(F.col("Amount"), F.lit(0.0)) + F.lit(0.01))
        ).otherwise(F.lit(0.0))
    )
)

# -----------------------------------------------------------------------------
# Notebook cell 14 (code cell 7 of 26)
# -----------------------------------------------------------------------------
# 4.10 Skapar payloadfeatures och hjälpkolumner för hårdregler  

# Payloadavvikelse beräknas med olika viktlogik för VARIED och HEAVY och skalas till modellfeaturen Relative_Payload_Match_Segment.
# Samma block skapar explicita hjälpkolumner för mikromängd, övervikt och ovanlig utvikt.

df_feat = (
    df_feat
    .withColumn(
        "Relative_Payload_Match_Segment",
        F.when(F.col("Payload_Mismatch_Score") < 0, 0.0)
         .when(F.col("Payload_Mismatch_Score") > 1, 1.0)
         .otherwise(F.col("Payload_Mismatch_Score"))
    )
)

df_feat = (
    df_feat
    .withColumn(
        "Rule_MicroAmount_Varied",
        F.when(
            (F.col("TransportTypeID").isin(0, 1)) &
            (F.col("Amount") > 0) &
            (F.col("Amount") <= F.lit(RULE_VARIED_MICRO_LIMIT)),  # Gränsvärdet ingår i mikromängdsregeln.
            1
        ).otherwise(0)
    )
    .withColumn(
        "Rule_MicroAmount_Heavy",
        F.when(
            (F.col("TransportTypeID").isin(2, 3)) &
            (F.col("Amount") > 0) &
            (F.col("Amount") <= F.lit(RULE_HEAVY_MICRO_LIMIT)),  # Gränsvärdet ingår i mikromängdsregeln.
            1
        ).otherwise(0)
    )
    .withColumn(
        "Rule_Illegal_Truck_Weight",
        F.when(
            (F.col("TransportTypeID") == 1) &
            (F.col("WeightIn") > 74.0),
            1
        ).otherwise(0)
    )
    .withColumn(
        "Rule_Unusual_WeightOut",
        F.when(
            (F.col("TransportTypeID") == 1) &
            (F.col("WeightOut") > 0) &
            (F.col("WeightOut") < F.lit(RULE_TRUCK_MIN_EMPTY_WEIGHT)),
            1
        ).otherwise(0)
    )
)

# 4.11 Imputerar modellfeatures  

# Saknade relativa modellfeatures ersätts med 0,5 innan underlaget lämnar Spark.
# Fallbacken gör modellmatrisen komplett och motsvarar den behandling som används i träningsflödena.

df_feat = (
    df_feat
    .fillna({
        "Relative_Payload_Match_Segment": 0.5,
        "Relative_Dest_Frequency": 0.5,
        "Relative_Amount_Dest_Segment": 0.5,
        "Relative_Route_Frequency": 0.5,
        "Relative_Amount_Route_Segment": 0.5
    })
)

# 4.12 Validerar modellpopulation, referenstäckning och framtidsrader  

# Populationer, frekvensintervall, referenstäckning och framtidsrader kontrolleras före pandas-konverteringen.
# Valideringen stoppar oväntade modellpopulationer och synliggör hur historiken täcker scoringraderna.

feature_population_check = (
    df_feat
    .groupBy(
        "_Model_Population"
    )
    .agg(
        F.count(
            "*"
        ).alias(
            "Rows"
        ),
        F.min(
            "Relative_Dest_Frequency"
        ).alias(
            "Dest_Frequency_Min"
        ),
        F.max(
            "Relative_Dest_Frequency"
        ).alias(
            "Dest_Frequency_Max"
        ),
        F.min(
            "Relative_Route_Frequency"
        ).alias(
            "Route_Frequency_Min"
        ),
        F.max(
            "Relative_Route_Frequency"
        ).alias(
            "Route_Frequency_Max"
        )
    )
)

population_names = {
    row[
        "_Model_Population"
    ]
    for row in feature_population_check.collect()
}

if population_names != {
    "VARIED",
    "HEAVY"
}:
    raise ValueError(
        "Featureunderlaget innehåller oväntade "
        "modellpopulationer: "
        f"{sorted(population_names)}"
    )

print(
    "STEG 4.12 | Frekvensrankning per modellpopulation:"
)

display(
    feature_population_check
)

reference_status_check = (
    df_feat
    .groupBy(
        "_Model_Population",
        "Rank_Reference_Status"
    )
    .agg(
        F.count("*").alias(
            "Rows"
        )
    )
    .orderBy(
        "_Model_Population",
        "Rank_Reference_Status"
    )
)

print(
    "STEG 4.12 | Historisk referenstäckning:"
)

display(
    reference_status_check
)

future_row_check = (
    df_feat
    .filter(
        F.col("StartDate")
        > F.lit(
            model_reference_end_str
        )
    )
    .groupBy(
        "_Model_Population",
        "Rank_Reference_Status"
    )
    .agg(
        F.count("*").alias(
            "Future_Rows"
        )
    )
    .orderBy(
        "_Model_Population",
        "Rank_Reference_Status"
    )
)

print(
    "STEG 4.12 | Framtidsdaterade rader i scoringpopulationen:"
)

display(
    future_row_check
)

df_feat = (
    df_feat
    .drop(
        "_Model_Population"
    )
)

# 4.13 Visar färdigt featureunderlag  

# Ett begränsat urval av färdiga features visas för teknisk granskning.
# Visningen bekräftar kolumninnehållet utan att ändra featuretabellen.

print("STEG 4 KLART | Modellfeatures är skapade och validerade i Spark.")
print("NÄSTA | STEG 5 materialiserar underlaget i Pandas och genomför modellscoring.")
display(
    df_feat.select(
        "TransactionID", "StartDate", "TransportTypeID",
        "FuelID", "SourcePlaceID", "DestPlaceID",
        "Amount", "WeightIn", "WeightOut",
        "Log_Amount", "Log_WeightIn", "Log_WeightOut",
        "Dest_Occurrence_Count", "Route_Occurrence_Count",
        "Relative_Dest_Frequency", "Relative_Amount_Dest_Segment",
        "Relative_Route_Frequency", "Relative_Amount_Route_Segment",
        "Payload_Mismatch_Score", "Relative_Payload_Match_Segment",
        "Is_Same_Source_Dest",
        "Rule_MicroAmount_Varied", "Rule_MicroAmount_Heavy",
        "Rule_Illegal_Truck_Weight", "Rule_Unusual_WeightOut"
    ).limit(20)
)

# -----------------------------------------------------------------------------
# Notebook cell 16 (code cell 8 of 26)
# -----------------------------------------------------------------------------
# 5.1 Definierar modellens featurekontrakt och scoringtröskel  

# De nio modellfeatures och deras fasta ordning definieras tillsammans med contamination och percentil.
# Samma ordning måste användas av båda inlästa pipelines för att värdena ska kopplas till rätt feature.

features = [
    'Log_WeightIn', 'Log_WeightOut', 'Log_Amount',
    'Relative_Payload_Match_Segment',
    'Relative_Dest_Frequency',
    'Relative_Amount_Dest_Segment',
    'Relative_Route_Frequency',
    'Relative_Amount_Route_Segment',
    'Is_Same_Source_Dest'
]

TARGET_CONTAMINATION = 0.005
ANOMALY_PERCENTILE = 100 * (1 - TARGET_CONTAMINATION)   # 99.5

# 5.2 Konverterar scoringunderlaget till Pandas och delar modellpopulationen

# Det färdiga Spark-underlaget materialiseras i pandas och delas efter TransportTypeID.
# VARIED omfattar övriga transporttyper, medan HEAVY avgränsas till transporttyp 2 och 3.

pdf_new = df_feat.toPandas()
pdf_new['StartDate'] = pd.to_datetime(pdf_new['StartDate'], errors='coerce')


is_heavy_traffic = pdf_new['TransportTypeID'].isin([2, 3])
df_varied = pdf_new[~is_heavy_traffic].copy()
df_heavy = pdf_new[is_heavy_traffic].copy()

print(f"STEG 5.2 | VARIED-rader: {len(df_varied)}")
print(f"STEG 5.2 | HEAVY-rader: {len(df_heavy)}")

# 5.3 Validerar modellens featurekontrakt  

# Samtliga obligatoriska modellfeatures kontrolleras innan någon modell får ta emot data.
# Saknade kolumner stoppar scoringen i stället för att ge ett svårtolkat modellfel senare.

missing_features = [
    column
    for column in features
    if column not in pdf_new.columns
]

if missing_features:
    raise ValueError(
        f"Scoringen stoppas eftersom följande "
        f"modellfeatures saknas: {missing_features}"
    )

print(
    f"STEG 5.3 GODKÄND | "
    f"samtliga {len(features)} modellfeatures finns."
)


# 5.4 Definierar hårdregler för VARIED och HEAVY  

# VARIED och HEAVY får separata hårdregelmasker som motsvarar deras verksamhetslogik.
# Reglerna sparas separat från LOF-träffen så att modell- och regelpåverkan kan följas.

def varied_hard_rules(dataframe):
    """
    Hårda regler för VARIED-trafik.
    Returnerar en boolesk mask med en rad per transaktion.

    Reglerna är synkroniserade med den hierarkiska
    triggerklassificeringen i STEG 6B.
    """


    payload_difference_rule = (
        dataframe['Payload_Mismatch_Score']
        .gt(RULE_WEIGHT_DIFF_LIMIT)
        .fillna(False)
    )


    same_source_destination_rule = (
        dataframe['Is_Same_Source_Dest']
        .eq(1)
        .fillna(False)
    )


    general_micro_amount_rule = (
        dataframe['Rule_MicroAmount_Varied']
        .eq(1)
        .fillna(False)

        & dataframe['FuelID']
        .ne(1264)
        .fillna(True)

        & ~dataframe['DestPlaceID']
        .isin([
            683,
            684
        ])
    )


    special_micro_amount_rule = (
        (
            dataframe['DestPlaceID']
            .eq(683)

            & dataframe['Amount']
            .gt(0)

            & dataframe['Amount']
            .le(
                RULE_DEST_683_MICRO_LIMIT
            )
        )

        | (
            dataframe['DestPlaceID']
            .eq(684)

            & dataframe['Amount']
            .gt(0)

            & dataframe['Amount']
            .le(
                RULE_DEST_684_MICRO_LIMIT
            )
        )

        | (
            dataframe['FuelID']
            .eq(1264)

            & dataframe['Amount']
            .gt(0)

            & dataframe['Amount']
            .le(
                RULE_FUEL_1264_MICRO_LIMIT
            )
        )
    ).fillna(False)


    illegal_truck_weight_rule = (
        dataframe['Rule_Illegal_Truck_Weight']
        .eq(1)
        .fillna(False)
    )


    unusual_weight_out_rule = (
        dataframe['Rule_Unusual_WeightOut']
        .eq(1)
        .fillna(False)
    )


    return (
        payload_difference_rule
        | same_source_destination_rule
        | general_micro_amount_rule
        | special_micro_amount_rule
        | illegal_truck_weight_rule
        | unusual_weight_out_rule
    )


def heavy_hard_rules(dataframe):
    """
    Hårda regler för HEAVY-trafik.
    Returnerar en boolesk mask med en rad per transaktion.

    Reglerna är synkroniserade med den hierarkiska
    triggerklassificeringen i STEG 6B.
    """


    payload_difference_rule = (
        dataframe['Payload_Mismatch_Score']
        .gt(RULE_WEIGHT_DIFF_LIMIT)
        .fillna(False)
    )


    same_source_destination_rule = (
        dataframe['Is_Same_Source_Dest']
        .eq(1)
        .fillna(False)
    )


    micro_amount_rule = (
        dataframe['Rule_MicroAmount_Heavy']
        .eq(1)
        .fillna(False)
    )


    return (
        payload_difference_rule
        | same_source_destination_rule
        | micro_amount_rule
    )

# -----------------------------------------------------------------------------
# Notebook cell 18 (code cell 9 of 26)
# -----------------------------------------------------------------------------
# 5.5 Definierar gemensam scoringfunktion  

# Den gemensamma funktionen beräknar Risk Score, dynamisk tröskel, LOF-flagga och hårdregelträff för en modellvariant.
# Högre Risk Score betyder mer lokal avvikelse eftersom decision_function inverteras.

def score_variant(
    dataframe,
    model,
    variant_name,
    model_name,
    model_version,
    hard_rule_function
):
    """
    Scorar en modellvariant med LOF och hårda regler.

    Funktionen:
    1. kontrollerar om delmängden innehåller rader
    2. väljer modellfeatures i rätt ordning
    3. beräknar Risk_Score
    4. beräknar dynamisk 99,5-percentil
    5. markerar LOF-avvikelser
    6. applicerar variantens hårda regler
    7. lägger till modellmetadata
    """

    if dataframe.empty:
        print(
            f"{variant_name}: inga rader att scora."
        )

        return dataframe.copy()

    result = dataframe.copy()

    model_input = result[
        features
    ].copy()

    result['Risk_Score'] = (
        -model.decision_function(
            model_input
        )
    )

    threshold = np.percentile(
        result['Risk_Score'],
        ANOMALY_PERCENTILE
    )

    lof_hit = (
        result['Risk_Score']
        >= threshold
    )

    result['Potential_Anomaly'] = (
        lof_hit.astype(int)
    )

    result['Hard_Rule_Triggered'] = (
        hard_rule_function(result)
    )

    result.loc[
        result['Hard_Rule_Triggered'],
        'Potential_Anomaly'
    ] = 1

    result['Model_Variant'] = variant_name
    result['Model_Name'] = model_name
    result['Model_Version'] = str(
        model_version
    )

    print(
        f"STEG 5.6 | {variant_name} | Percentiltröskel: "
        f"{threshold:.6f}"
    )

    print(
        f"STEG 5.6 | {variant_name} | Rena LOF-träffar "
        f"före hårda regler: "
        f"{int(lof_hit.sum())}"
    )

    print(
        f"STEG 5.6 | {variant_name} | Hårdregelträffar: "
        f"{int(result['Hard_Rule_Triggered'].sum())}"
    )

    return result


# 5.6 Beräknar Risk Score för VARIED och HEAVY  

# VARIED- och HEAVY-populationerna scoras med respektive Production-modell och regeluppsättning.
# Varje resultat får modellvariant, modellnamn och versionsnummer.

df_varied = score_variant(
    dataframe=df_varied,
    model=model_varied,
    variant_name='VARIED_V2_LOF',
    model_name=VARIED_MODEL_NAME,
    model_version=version_varied,
    hard_rule_function=varied_hard_rules
)


df_heavy = score_variant(
    dataframe=df_heavy,
    model=model_heavy,
    variant_name='HEAVY_V2_LOF',
    model_name=HEAVY_MODEL_NAME,
    model_version=version_heavy,
    hard_rule_function=heavy_hard_rules
)


# 5.7 Sammanfogar modellvarianterna och lägger till körningsmetadata

# Resultaten från båda modellvarianterna sammanfogas till ett gemensamt scoringunderlag.
# Körningstid och miljö läggs till för spårbarhet i den senare exporten.

scored_datasets = [
    dataframe
    for dataframe in [
        df_varied,
        df_heavy
    ]
    if not dataframe.empty
]

if not scored_datasets:
    raise RuntimeError(
        "Scoringen gav inga rader för vare sig "
        "VARIED eller HEAVY."
    )

pdf_new = pd.concat(
    scored_datasets,
    ignore_index=True
)

scoring_timestamp_utc = pd.Timestamp.utcnow().tz_localize(None)

pdf_new['Scoring_Timestamp_UTC'] = scoring_timestamp_utc
pdf_new['Scoring_Environment'] = ENVIRONMENT


# 5.8 Skapar hash för återanvändning av triggerklassificering  

# En stabil hash skapas av transaktionens centrala källvärden.
# Hashen används endast för att avgöra om tidigare triggerklassificering är återanvändbar och påverkar inte Risk Score.

HASH_COLUMNS = [
    'StartDate',
    'Amount',
    'WeightIn',
    'WeightOut',
    'TransportTypeID',
    'FuelID',
    'FuelTypeID',
    'SourcePlaceID',
    'DestPlaceID'
]


def normalize_hash_value(value):
    """
    Normaliserar ett källvärde så att oförändrad data ger
    samma hash mellan olika notebookkörningar.
    """

    if pd.isna(value):
        return '<NULL>'

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, (float, np.floating)):
        return format(float(value), '.10g')

    if isinstance(value, (int, np.integer)):
        return str(int(value))

    return str(value).strip()


def create_source_row_hash(row):
    hash_input = '||'.join(
        normalize_hash_value(row.get(column))
        for column in HASH_COLUMNS
    )

    return hashlib.sha256(
        hash_input.encode('utf-8')
    ).hexdigest()


pdf_new['Source_Row_Hash'] = pdf_new.apply(
    create_source_row_hash,
    axis=1
)

print(
    f"STEG 5.8 KLART | Source_Row_Hash skapad för "
    f"{len(pdf_new)} transaktioner."
)


# 5.9 Visar fördelningen efter modellscoring och hårdregler  

# Antal rena LOF-träffar och hårdregelträffar sammanställs efter modellscoringen.
# Fördelningen ger en första kontroll av hur kandidatpoolen har skapats.

lof_only = (pdf_new['Potential_Anomaly'] == 1) & (~pdf_new['Hard_Rule_Triggered'])
hard_only = (pdf_new['Potential_Anomaly'] == 1) & (pdf_new['Hard_Rule_Triggered'])

print(f"STEG 5.9 | Rena LOF-anomalier: {lof_only.sum()}")
print(f"STEG 5.9 | Hårdregelträffar: {hard_only.sum()}")

report_start = pd.Timestamp(f"{datetime.now().year - 1}-01-01")
pdf_print_c4 = pdf_new[pdf_new['StartDate'] >= report_start].copy()

print(f"STEG 5 KLART | Hybridscoringen identifierade totalt {int(pdf_print_c4['Potential_Anomaly'].sum())} potentiella anomalier i rapportperioden.")

print(
    pdf_new[
        [
            'Model_Variant',
            'Model_Name',
            'Model_Version',
            'Scoring_Timestamp_UTC',
            'Scoring_Environment'
        ]
    ]
    .drop_duplicates()
)

# -----------------------------------------------------------------------------
# Notebook cell 20 (code cell 10 of 26)
# -----------------------------------------------------------------------------
# 6.1 Identifierar scoringträffar och läser baselinetabeller

# Potentiella anomalier identifieras och de fyra populationsspecifika baselinetabellerna läses från Lakehouse.
# Baselineinläsningen görs endast när det finns kandidater som behöver historisk rutt- eller destinationskontext.

pdf_new['Trigger'] = ''
pdf_new['Trigger_Classification_Timestamp_UTC'] = pd.NaT
anomaly_indices    = pdf_new[pdf_new['Potential_Anomaly'] == 1].index
X_scored           = pdf_new[features]

if len(anomaly_indices) > 0:
    print("STEG 6.1 | Läser historiska baselines från Lakehouse.")

    BASELINE_TABLES = {
    "route_varied": "fuel_baseline_metrics_VARIED",
    "route_heavy": "fuel_baseline_metrics_HEAVY",
    "dest_varied": "fuel_dest_baseline_VARIED",
    "dest_heavy": "fuel_dest_baseline_HEAVY"
}

    baselines = {
        key: spark.read.table(table_name).toPandas()
        for key, table_name in BASELINE_TABLES.items()
    }

    reftable_varied = baselines["route_varied"]
    reftable_heavy = baselines["route_heavy"]
    reftable_dest_varied = baselines["dest_varied"]
    reftable_dest_heavy = baselines["dest_heavy"]

    # 6.2 Normaliserar baselinekolumner och joinnycklar

    # Alternativa namn för rutt-, mängd- och destinationskolumner översätts till scoringens gemensamma kolumnkontrakt.
    # Joinnycklarna konverteras till jämförbara heltalstyper för att undvika uteblivna matchningar på grund av typvariationer.

    route_rename_map = {
        'Total_Occurrence_Count': 'Route_Occurrence_Count3Y',
        'Historical_Count_Prev_Year': 'Route_Occurrence_CountPrevYear',
        'Route OccurrenceCount3Y': 'Route_Occurrence_Count3Y',
        'route_occurrence_count3y': 'Route_Occurrence_Count3Y',
        'Route OccurrenceCountPrevYear': 'Route_Occurrence_CountPrevYear',
        'route_occurrence count prev year': 'Route_Occurrence_CountPrevYear'
    }

    amount_rename_map = {
        'AmountMedian': 'Amount_Median',
        'amount median': 'Amount_Median',
        'MedianAmount': 'Amount_Median'
    }

    dest_rename_map = {
        'FuelDestHistorical_Count': (
            'Fuel_Dest_Historical_Count'
        ),
        'fuel_dest_historical_count': (
            'Fuel_Dest_Historical_Count'
        ),
        'FuelDestAmountMedian': (
            'Fuel_Dest_Amount_Median'
        ),
        'fuel_dest_amount_median': (
            'Fuel_Dest_Amount_Median'
        )
    }

    full_rename_map = {**route_rename_map, **amount_rename_map, **dest_rename_map}

    for df_ in [reftable_varied, reftable_heavy, reftable_dest_varied, reftable_dest_heavy]:
        df_.rename(columns=full_rename_map, inplace=True)

    def normalize_cols(df):
        df.rename(columns=lambda x:
            'FuelID'          if x.lower() == 'fuelid'          else
            'DestPlaceID'     if x.lower() == 'destplaceid'     else
            'SourcePlaceID'   if x.lower() == 'sourceplaceid'   else
            'TransportTypeID' if x.lower() == 'transporttypeid' else x,
            inplace=True)

    for df_ in [reftable_varied, reftable_heavy, reftable_dest_varied, reftable_dest_heavy]:
        normalize_cols(df_)

    route_group_cols = ['FuelID', 'TransportTypeID', 'SourcePlaceID', 'DestPlaceID']
    dest_join_cols   = ['FuelID', 'DestPlaceID']

    old_baseline_cols = [
        'Amount_Median',
        'Amount_Bottom_2_Pct',
        'Amount_Top_2_Pct',
        'WeightIn_Bottom_2_Pct',
        'WeightIn_Median',
        'WeightIn_Top_2_Pct',
        'Occurrences_Per_Year',
        'FuelDestHistorical_Count',
        'FuelDestHistoricalCount',
        'Fuel_Dest_Historical_Count',
        'Fuel_Dest_Amount_Median',
        'Fuel_Route_Count',
        'Fuel_Dest_Count_Runtime',
        'Route_Occurrence_Count3Y',
        'Route_Occurrence_CountPrevYear'
    ]
    cols_to_drop = [c for c in pdf_new.columns if c in old_baseline_cols or c.endswith('_x') or c.endswith('_y')]
    pdf_new.drop(columns=cols_to_drop, inplace=True, errors='ignore')

    for c in route_group_cols:
        pdf_new[c] = pd.to_numeric(pdf_new[c], errors='coerce').fillna(-1).astype(int)
        for df_ in [reftable_varied, reftable_heavy]:
            if c in df_.columns: df_[c] = pd.to_numeric(df_[c], errors='coerce').fillna(-1).astype(int)

    for c in dest_join_cols:
        pdf_new[c] = pd.to_numeric(pdf_new[c], errors='coerce').fillna(-1).astype(int)
        for df_ in [reftable_dest_varied, reftable_dest_heavy]:
            if c in df_.columns: df_[c] = pd.to_numeric(df_[c], errors='coerce').fillna(-1).astype(int)

    # 6.3 Ansluter ruttbaseline

    # Ruttbaselines dedupliceras och ansluts separat till VARIED och HEAVY med den fullständiga ruttnyckeln.
    # Populationerna sammanfogas först efter anslutningen så att varje modellvariant använder rätt referenstabell.

    reftable_varied.drop_duplicates(subset=route_group_cols, inplace=True)
    reftable_heavy.drop_duplicates(subset=route_group_cols, inplace=True)
    df_v = pdf_new[pdf_new['Model_Variant'] == 'VARIED_V2_LOF'].merge(reftable_varied, on=route_group_cols, how='left')
    df_h = pdf_new[pdf_new['Model_Variant'] == 'HEAVY_V2_LOF'].merge(reftable_heavy, on=route_group_cols, how='left')
    pdf_new = pd.concat([df_v, df_h], ignore_index=True)

    # 6.4 Återställer saknade viktvärden

    # Ursprungligt saknade WeightIn och WeightOut återställs med flaggorna som skapades före imputeringen.
    # Återställningen förhindrar att imputerade modellvärden används som faktiska viktuppgifter i regler och granskning.

    if 'WeightIn_Missing' in pdf_new.columns: pdf_new.loc[pdf_new['WeightIn_Missing'] == 1, 'WeightIn'] = np.nan
    if 'WeightOut_Missing' in pdf_new.columns: pdf_new.loc[pdf_new['WeightOut_Missing'] == 1, 'WeightOut'] = np.nan

    # 6.5 Ansluter destinationsbaseline

    # Destinationsbaselines dedupliceras och ansluts via FuelID och DestPlaceID.
    # Historisk destinationsförekomst och medianmängd blir därmed tillgängliga för triggerklassificeringen.

    reftable_dest_varied.drop_duplicates(subset=dest_join_cols, inplace=True)
    reftable_dest_heavy.drop_duplicates(subset=dest_join_cols, inplace=True)
    df_v = pdf_new[pdf_new['Model_Variant'] == 'VARIED_V2_LOF'].merge(reftable_dest_varied, on=dest_join_cols, how='left')
    df_h = pdf_new[pdf_new['Model_Variant'] == 'HEAVY_V2_LOF'].merge(reftable_dest_heavy, on=dest_join_cols, how='left')
    pdf_new = pd.concat([df_v, df_h], ignore_index=True)

    # 6.6 Hanterar baselinesaknad och beräknar runtimeförekomster

    # Saknade förekomstmått fylls med noll, medan destinationsmedianen behåller NaN när historik saknas.
    # Runtimeantal för artikel och destination samt fullständig rutt beräknas som kompletterande reservmått.

    destination_baseline_numeric_columns = [
    'Fuel_Dest_Historical_Count',
    'Fuel_Dest_Amount_Median'
    ]

    for column in destination_baseline_numeric_columns:
        if column not in pdf_new.columns:
            raise ValueError(
                "Scoringunderlaget saknar destinationskolumnen: "
                f"{column}"
            )

        pdf_new[column] = pd.to_numeric(
            pdf_new[column],
            errors='coerce'
        )


    pdf_new[
        'Route_Occurrence_Count3Y'
    ] = (
        pd.to_numeric(
            pdf_new[
                'Route_Occurrence_Count3Y'
            ],
            errors='coerce'
        )
        .fillna(0)
    )

    pdf_new[
        'Route_Occurrence_CountPrevYear'
    ] = (
        pd.to_numeric(
            pdf_new[
                'Route_Occurrence_CountPrevYear'
            ],
            errors='coerce'
        )
        .fillna(0)
    )

    pdf_new[
        'Fuel_Dest_Historical_Count'
    ] = (
        pd.to_numeric(
            pdf_new[
                'Fuel_Dest_Historical_Count'
            ],
            errors='coerce'
        )
        .fillna(0)
    )

    pdf_new[
        'Fuel_Dest_Amount_Median'
    ] = pd.to_numeric(
        pdf_new[
            'Fuel_Dest_Amount_Median'
        ],
        errors='coerce'
    )

    pdf_new['Fuel_Dest_Count_Runtime'] = pdf_new.groupby(dest_join_cols)['TransactionID'].transform('count')
    pdf_new['Fuel_Route_Count']       = pdf_new.groupby(route_group_cols)['TransactionID'].transform('count')
    pdf_new['Is_Same_Source_Dest']    = (pdf_new['SourcePlaceID'] == pdf_new['DestPlaceID']).astype(int)

    anomaly_indices = pdf_new[pdf_new['Potential_Anomaly'] == 1].index
    X_scored        = pdf_new[features]

    # 6.7 Kontrollerar anslutna baselinekolumner

    # Obligatoriska baselinekolumner och tillgången till destinationsmedian kontrolleras efter samtliga anslutningar.
    # Kontrollen fångar schema- och täckningsproblem innan den beräkningstunga SHAP-delen startar.

    print("\nSTEG 6.7 | KONTROLL AV BASELINEKOLUMNER")

    check_cols = [
    "Route_Occurrence_Count3Y",
    "Route_Occurrence_CountPrevYear",
    "Amount_Median",
    "Fuel_Dest_Historical_Count",
    "Fuel_Dest_Amount_Median"
    ]

    for c in check_cols:
        print(f"STEG 6.7 | {c}: {'FINNS' if c in pdf_new.columns else 'SAKNAS'}")
        
    print(f"\nSTEG 6 KLART | Kandidater som går vidare till STEG 7: {len(anomaly_indices)}")

    missing_fuel_dest_median_count = int(
    pdf_new[
        'Fuel_Dest_Amount_Median'
    ]
    .isna()
    .sum()
)

available_fuel_dest_median_count = int(
    pdf_new[
        'Fuel_Dest_Amount_Median'
    ]
    .notna()
    .sum()
)

print(
    "STEG 6.7 | Rader med destinationsmedian:",
    available_fuel_dest_median_count
)

print(
    "STEG 6.7 | Rader utan destinationsmedian:",
    missing_fuel_dest_median_count
)

# -----------------------------------------------------------------------------
# Notebook cell 22 (code cell 11 of 26)
# -----------------------------------------------------------------------------
# 7.1 Läser tidigare resultat och förbereder triggeråteranvändning

# Tidigare exporterade resultat läses med de kolumner som krävs för säker triggeråteranvändning.
# Om tabellen eller kolumnerna saknas fortsätter flödet med ny klassificering i stället för att återanvända osäkra värden.

if len(anomaly_indices) > 0:
    print(
        f"STEG 7.1 | Söker efter tidigare resultat i "
        f"'{TARGET_TABLE}' för att spara tid..."
    )

    required_existing_columns = [
        'TransactionID',
        'Trigger',
        'Trigger_Classification_Timestamp_UTC',
        'Source_Row_Hash',
        'Model_Name',
        'Model_Version'
    ]

    try:
        existing_spark_df = spark.read.table(TARGET_TABLE)

        missing_columns = [
            column
            for column in required_existing_columns
            if column not in existing_spark_df.columns
        ]

        if missing_columns:
            print(
                f"STEG 7.1 VARNING | Tabellen '{TARGET_TABLE}' saknar följande "
                f"kolumner: {missing_columns}"
            )

            print(
                "ÅTGÄRD | Tidigare triggers återanvänds inte i denna körning. "
                "Alla aktuella avvikelser klassificeras på nytt."
            )

            df_existing = pd.DataFrame()

        else:
            df_existing = (
                existing_spark_df
                .select(*required_existing_columns)
                .toPandas()
            )

            print(
                f"STEG 7.1 KLART | Läste {len(df_existing)} tidigare resultat "
                f"från '{TARGET_TABLE}'."
            )

    except Exception as e:
        print(
            f"STEG 7.1 VARNING | Tabellen '{TARGET_TABLE}' fanns inte "
            "eller kunde inte läsas."
        )

        print(
            "ÅTGÄRD | Detta kan vara förväntat vid den första körningen. "
            "Alla aktuella avvikelser klassificeras på nytt."
        )

        print(f"TEKNISK INFORMATION | {e}")

        df_existing = pd.DataFrame()

    pdf_new['Trigger'] = ''

    if (
        not df_existing.empty
        and not FORCE_TRIGGER_RECLASSIFICATION

):
        # 7.2 Återanvänder trigger för oförändrade transaktioner

        # En tidigare trigger återanvänds endast när källhash, modellnamn och modellversion fortfarande matchar.
        # many_to_one-valideringen skyddar sammanslagningen mot flera historiska träffar per TransactionID.

        existing_lookup = (
            df_existing[
                [
                    'TransactionID',
                    'Trigger',
                    'Trigger_Classification_Timestamp_UTC',
                    'Source_Row_Hash',
                    'Model_Name',
                    'Model_Version'
                ]
            ]
            .drop_duplicates(
                subset=['TransactionID'],
                keep='last'
            )
            .rename(
                columns={
                    'Trigger': 'Previous_Trigger',
                    'Trigger_Classification_Timestamp_UTC':
            'Previous_Trigger_Classification_Timestamp_UTC',
                    'Source_Row_Hash': 'Previous_Source_Row_Hash',
                    'Model_Name': 'Previous_Model_Name',
                    'Model_Version': 'Previous_Model_Version'
                }
            )
        )

        pdf_new = pdf_new.merge(
            existing_lookup,
            on='TransactionID',
            how='left',
            validate='many_to_one'
        )

        same_source_data = (
            pdf_new['Source_Row_Hash']
            == pdf_new['Previous_Source_Row_Hash']
        )

        same_model_name = (
            pdf_new['Model_Name'].astype(str)
            == pdf_new['Previous_Model_Name'].astype(str)
        )

        same_model_version = (
            pdf_new['Model_Version'].astype(str)
            == pdf_new['Previous_Model_Version'].astype(str)
        )

        previous_trigger_exists = (
            pdf_new['Previous_Trigger'].notna()
            & pdf_new['Previous_Trigger'].ne('')
        )

        can_reuse_trigger = (
            same_source_data
            & same_model_name
            & same_model_version
            & previous_trigger_exists
        )

        pdf_new.loc[
            can_reuse_trigger,
            'Trigger'
        ] = pdf_new.loc[
            can_reuse_trigger,
            'Previous_Trigger'
        ]

        pdf_new.loc[
            can_reuse_trigger,
            'Trigger_Classification_Timestamp_UTC'
        ] = pdf_new.loc[
            can_reuse_trigger,
            'Previous_Trigger_Classification_Timestamp_UTC'
        ]

        reused_trigger_count = int(
            can_reuse_trigger.sum()
        )

        changed_source_count = int(
            (
                pdf_new['Previous_Source_Row_Hash'].notna()
                & ~same_source_data
            ).sum()
        )

        changed_model_count = int(
            (
                pdf_new['Previous_Model_Version'].notna()
                & ~(same_model_name & same_model_version)
            ).sum()
        )

        print(
            f"STEG 7.2 KLART | Återanvänder trigger för "
            f"{reused_trigger_count} oförändrade transaktioner."
        )

        print(
            f"STEG 7.2 | Ändrade källtransaktioner: "
            f"{changed_source_count}."
        )

        print(
            f"STEG 7.2 | Transaktioner bedömda med annan modell: "
            f"{changed_model_count}."
        )

    else:
        if FORCE_TRIGGER_RECLASSIFICATION:
            print(
                "STEG 7.2 | Tvingad triggeromklassificering är aktiverad. "
                "Tidigare triggers återanvänds inte."
            )

            print(
                "Alla aktuella avvikelser klassificeras på nytt."
            )

        else:
            print(
                "STEG 7.2 | Ingen kompatibel tidigare hashhistorik hittades. "
                "Alla aktuella avvikelser klassificeras på nytt."
            )

    # 7.3 Identifierar nya eller ändrade anomalier

    # Aktuella anomalier utan återanvändbar trigger avgränsas som nya eller ändrade kandidater.
    # Endast dessa rader går vidare till den mer resurskrävande SHAP-klassificeringen.

    new_anomaly_indices = pdf_new[
        (pdf_new['Potential_Anomaly'] == 1)
        & (pdf_new['Trigger'] == '')
    ].index

    print(
        f"STEG 7.3 | {len(new_anomaly_indices)} nya eller ändrade "
        "avvikelser behöver triggerklassificeras."
    )

    # 7.4 Beräknar SHAP per modellvariant

    # SHAP beräknas separat för VARIED och HEAVY med respektive pipelines transformerade featureordning.
    # Bakgrundsurvalet hämtas från hela den aktuella modellpopulationen och blandas inte mellan modellvarianterna.

    shap_values_dict = {}

    shap_feature_names_dict = {}

    report_start = pd.Timestamp(
        f"{datetime.now().year - 1}-01-01"
    )

    if len(new_anomaly_indices) > 0:
        print(
            f"STEG 7.4 | Startar SHAP för "
            f"STEG 7.3 | {len(new_anomaly_indices)} nya eller ändrade anomalier..."
        )

        for variant in [
            'VARIED_V2_LOF',
            'HEAVY_V2_LOF'
        ]:
            variant_indices = pdf_new.loc[
                new_anomaly_indices
            ][
                pdf_new.loc[
                    new_anomaly_indices,
                    'Model_Variant'
                ] == variant
            ].index

            print(
                f"STEG 7.4 | {variant}: {len(variant_indices)} "
                "nya eller ändrade avvikelser kommer att "
                "SHAP-klassificeras."
            )

            if len(variant_indices) > 0:
                current_model = (
                    model_varied
                    if variant == 'VARIED_V2_LOF'
                    else model_heavy
                )

                fitted_preprocessor = (
                    current_model
                    .named_steps[
                        'preprocessor'
                    ]
                )

                transformed_feature_names = (
                    fitted_preprocessor
                    .get_feature_names_out()
                    .tolist()
                )

                clean_feature_names = [
                    feature_name.split(
                        '__',
                        1
                    )[-1]
                    for feature_name in transformed_feature_names
                ]

                if len(
                    clean_feature_names
                ) != len(
                    features
                ):
                    raise ValueError(
                        "Antalet transformerade featurenamn matchar "
                        "inte modellens featurekontrakt för "
                        f"{variant}. "
                        f"Transformerade featurenamn: "
                        f"{len(clean_feature_names)}. "
                        f"Förväntat antal: {len(features)}."
                    )

                preprocessor_pipe = Pipeline(
                    current_model.steps[
                        :-1
                    ]
                )


                variant_population_indices = (
                    pdf_new[
                        pdf_new[
                            "Model_Variant"
                        ]
                        .eq(
                            variant
                        )
                    ]
                    .index
                )

                if len(
                    variant_population_indices
                ) == 0:
                    raise ValueError(
                        "SHAP-bakgrunden kan inte skapas eftersom "
                        f"modellpopulationen saknar rader: {variant}."
                    )

                X_variant_population = (
                    X_scored.loc[
                        variant_population_indices
                    ]
                )

                X_trans_variant_population = (
                    preprocessor_pipe.transform(
                        X_variant_population
                    )
                )

                if (
                    X_trans_variant_population.shape[1]
                    != len(
                        clean_feature_names
                    )
                ):
                    raise ValueError(
                        "Antalet transformerade modellkolumner "
                        "matchar inte antalet transformerade "
                        "featurenamn för "
                        f"{variant}. "
                        "Transformerade kolumner: "
                        f"{X_trans_variant_population.shape[1]}. "
                        "Featurenamn: "
                        f"{len(clean_feature_names)}."
                    )

                print(
                    f"STEG 7.4 | {variant} | Antal rader i "
                    "SHAP-bakgrundens population:",
                    len(
                        variant_population_indices
                    )
                )

                print(
                    f"STEG 7.4 | {variant} | Transformerad featureordning:"
                )

                for position, feature_name in enumerate(
                    clean_feature_names
                ):
                    print(
                        f"  {position}: {feature_name}"
                    )

                background_sample_size = min(
                    15,
                    len(
                        X_trans_variant_population
                    )
                )

                X_sample_bg = shap.sample(
                    X_trans_variant_population,
                    background_sample_size,
                    random_state=42
                )

                explainer = shap.KernelExplainer(
                    current_model
                    .named_steps[
                        "clf"
                    ]
                    .decision_function,
                    X_sample_bg
                )


                X_variant_anomalies = (
                    X_scored.loc[
                        variant_indices
                    ]
                )

                X_trans_variant_anomalies = (
                    preprocessor_pipe.transform(
                        X_variant_anomalies
                    )
                )

                if (
                    X_trans_variant_anomalies.shape[1]
                    != len(
                        clean_feature_names
                    )
                ):
                    raise ValueError(
                        "Det transformerade anomaliunderlaget "
                        "matchar inte featurekontraktet för "
                        f"{variant}. "
                        "Transformerade kolumner: "
                        f"{X_trans_variant_anomalies.shape[1]}. "
                        "Featurenamn: "
                        f"{len(clean_feature_names)}."
                    )

                sv = explainer.shap_values(
                    X_trans_variant_anomalies,
                    nsamples=400
                )

                sv = np.asarray(
                    sv
                )

                if sv.ndim == 3:
                    sv = sv[
                        0
                    ]

                if sv.ndim == 1:
                    sv = sv.reshape(
                        1,
                        -1
                    )

                if sv.ndim != 2:
                    raise ValueError(
                        "SHAP-resultatet har oväntat antal "
                        "dimensioner för "
                        f"{variant}: {sv.ndim}."
                    )

                if sv.shape[0] != len(
                    variant_indices
                ):
                    raise ValueError(
                        "Antalet SHAP-rader matchar inte antalet "
                        "avvikelser för "
                        f"{variant}. "
                        f"SHAP-rader: {sv.shape[0]}. "
                        f"Avvikelser: {len(variant_indices)}."
                    )

                if sv.shape[1] != len(
                    clean_feature_names
                ):
                    raise ValueError(
                        "Antalet SHAP-kolumner matchar inte den "
                        "transformerade featureordningen för "
                        f"{variant}. "
                        f"SHAP-kolumner: {sv.shape[1]}. "
                        "Featurenamn: "
                        f"{len(clean_feature_names)}."
                    )

                for local_idx, actual_idx in enumerate(
                    variant_indices
                ):
                    shap_values_dict[
                        actual_idx
                    ] = (
                        np.asarray(
                            sv[
                                local_idx
                            ]
                        )
                        .reshape(
                            -1
                        )
                    )

                    shap_feature_names_dict[
                        actual_idx
                    ] = (
                        clean_feature_names.copy()
                    )

    # 7.5 Validerar SHAP-resultat och featureordning

    # Antal SHAP-rader, SHAP-kolumner och featurenamn valideras mot kandidaterna.
    # Klassificeringen stoppas om en förklaring saknas eller inte följer modellens transformerade featureordning.

    missing_shap_value_indices = [
    actual_idx
        for actual_idx in new_anomaly_indices
        if actual_idx not in shap_values_dict
    ]

    missing_shap_feature_name_indices = [
        actual_idx
        for actual_idx in new_anomaly_indices
        if actual_idx not in shap_feature_names_dict
    ]

    if missing_shap_value_indices:
        raise ValueError(
            "SHAP-värden saknas för "
            f"{len(missing_shap_value_indices)} "
            "nya eller ändrade anomalier."
        )

    if missing_shap_feature_name_indices:
        raise ValueError(
            "Transformerade featurenamn saknas för "
            f"{len(missing_shap_feature_name_indices)} "
            "nya eller ändrade anomalier."
        )

    print(
        "STEG 7.5 GODKÄND | Validerade SHAP-resultat för:",
        len(
            new_anomaly_indices
        ),
        "nya eller ändrade anomalier."
    )

# -----------------------------------------------------------------------------
# Notebook cell 24 (code cell 12 of 26)
# -----------------------------------------------------------------------------
if len(anomaly_indices) > 0:
    # 7.6 Definierar den hierarkiska triggerfunktionen

    # Triggerfunktionen hämtar transaktionsvärden, historiska baselines och SHAP-bidrag och prövar dem i fast prioritet.
    # Tydliga verksamhetsregler och verifierade historiska avvikelser får företräde framför generell SHAP-fallback.

    def get_final_trigger(
        actual_idx
    ):
        row = pdf_new.loc[
            actual_idx
        ]

        sv = shap_values_dict.get(
            actual_idx
        )

        feature_names_for_row = (
            shap_feature_names_dict.get(
                actual_idx
            )
        )

        if (
            sv is None
            or feature_names_for_row is None
        ):
            return "Ovanlig profil"

        sv = np.asarray(
            sv
        ).reshape(-1)

        if (
            len(sv)
            != len(
                feature_names_for_row
            )
        ):
            raise ValueError(
                "Antalet SHAP-värden matchar inte "
                "antalet transformerade featurenamn för "
                f"index {actual_idx}. "
                f"SHAP-värden: {len(sv)}. "
                f"Featurenamn: {len(feature_names_for_row)}."
            )

        shap_dict = {
            feature_names_for_row[i]: sv[i]
            for i in range(
                len(
                    feature_names_for_row
                )
            )
        }

 
        amt = float(row["Amount"]) if pd.notna(row.get("Amount")) else np.nan
        pscore = float(row["Payload_Mismatch_Score"]) if pd.notna(row.get("Payload_Mismatch_Score")) else 0.0
        win = float(row["WeightIn"]) if pd.notna(row.get("WeightIn")) else np.nan
        wout = float(row["WeightOut"]) if pd.notna(row.get("WeightOut")) else np.nan

        fuelid = int(row["FuelID"]) if pd.notna(row.get("FuelID")) else -1
        destid = int(row["DestPlaceID"]) if pd.notna(row.get("DestPlaceID")) else -1
        ttype = int(row["TransportTypeID"]) if pd.notna(row.get("TransportTypeID")) else -1

        samesrcdest = int(row["Is_Same_Source_Dest"]) if pd.notna(row.get("Is_Same_Source_Dest")) else 0

        median_raw = row.get(
            "Amount_Median",
            np.nan
        )

        median_val = (
            float(
                median_raw
            )
            if pd.notna(
                median_raw
            )
            else np.nan
        )

        fuel_dest_hist = (
            int(
                row[
                    "Fuel_Dest_Historical_Count"
                ]
            )
            if pd.notna(
                row.get(
                    "Fuel_Dest_Historical_Count"
                )
            )
            else 0
        )

        fuel_dest_amount_median_raw = row.get(
            "Fuel_Dest_Amount_Median",
            np.nan
        )

        fuel_dest_amount_median = (
            float(
                fuel_dest_amount_median_raw
            )
            if pd.notna(
                fuel_dest_amount_median_raw
            )
            else np.nan
        )

        amount_is_normal_for_fuel_destination = False

        if (
            pd.notna(
                amt
            )
            and pd.notna(
                fuel_dest_amount_median
            )
            and fuel_dest_amount_median > 0
            and fuel_dest_hist > 3
        ):
            amount_is_normal_for_fuel_destination = (
                fuel_dest_amount_median / 4
                <= amt
                <= fuel_dest_amount_median * 4
            )

        fuel_route_runtime = int(row["Fuel_Route_Count"]) if pd.notna(row.get("Fuel_Route_Count")) else 0

        is_heavy_mode = row.get("Model_Variant", row.get("ModelVariant", "")) == "HEAVY_V2_LOF"
        micro_limit = RULE_HEAVY_MICRO_LIMIT if is_heavy_mode else RULE_VARIED_MICRO_LIMIT
        is_special = (fuelid == 1264) or (destid in [683, 684])

        route_count_3y = int(row["Route_Occurrence_Count3Y"]) if pd.notna(row.get("Route_Occurrence_Count3Y")) else fuel_route_runtime
        route_count_prev_year = int(row["Route_Occurrence_CountPrevYear"]) if pd.notna(row.get("Route_Occurrence_CountPrevYear")) else 999999

        features_to_ignore = ['Amount', 'WeightIn', 'WeightOut', 'Payload_Mismatch_Score']
        top_feature = ""
        min_shap_val = 0
        for feat, shap_val in shap_dict.items():
            if feat not in features_to_ignore and shap_val < min_shap_val:
                min_shap_val = shap_val
                top_feature = feat

        if samesrcdest == 1: return "Samma LevPlats som MotPlats"
        if ttype == 1 and pd.notna(win) and win > 74.0: return "Övervikt"
        if pd.notna(amt) and amt <= RULE_NANO_AMOUNT_LIMIT and pscore > 0.05: return "Mängd lika med 0"

        if destid == 683 and pd.notna(amt) and amt <= RULE_DEST_683_MICRO_LIMIT: return "Mikromängd"
        if destid == 684 and pd.notna(amt) and amt <= RULE_DEST_684_MICRO_LIMIT: return "Mikromängd"
        if fuelid == 1264 and pd.notna(amt) and amt <= RULE_FUEL_1264_MICRO_LIMIT: return "Mikromängd"
        if pd.notna(amt) and amt > 0 and amt <= micro_limit and not is_special: return "Mikromängd"

        if destid == 683 and pd.notna(amt) and amt > RULE_DEST_683_MAX_LIMIT: return "Ovanlig Mängd på MotPlats"
        if destid == 684 and pd.notna(amt) and amt > RULE_DEST_684_MAX_LIMIT: return "Ovanlig Mängd på MotPlats"
        if fuelid == 1264 and pd.notna(amt) and amt > RULE_FUEL_1264_MAX_LIMIT: return "Ovanlig Mängd på MotPlats"
        
        if not is_special and pd.notna(median_val) and median_val > 0:
            if amt > median_val * 4 or amt < median_val / 4:
                return "Ovanlig Mängd på MotPlats"

        if pscore > RULE_WEIGHT_DIFF_LIMIT: return "Diff. i Vikt och Mängd"
        if ttype == 1 and pd.notna(wout) and wout > 0 and wout < RULE_TRUCK_MIN_EMPTY_WEIGHT: return "Ovanlig ViktUt"

        if fuel_dest_hist <= 3:
            return "Ovanlig Artikel på MotPlats"

        if (
            route_count_3y < RULE_RARE_ROUTE_MAX_COUNT_3Y
            and route_count_prev_year
            <= RULE_RARE_ROUTE_MAX_COUNT_PREV_YEAR
        ):
            return "Sällsynt rutt för Artikel"

        if top_feature in [
            "Relative_Amount_Dest_Segment",
            "Relative_Amount_Route_Segment",
            "Log_Amount"
        ]:
            if ttype == 5:
                return "RADERAS: Avskriven Traktormängd"

            if amount_is_normal_for_fuel_destination:
                return (
                    "RADERAS: AI-Brus "
                    "(Normal mängd för Artikel på MotPlats)"
                )

            if is_special:
                return "RADERAS: Normal Specialmängd"

            if (
                pd.notna(
                    median_val
                )
                and median_val > 0
                and pd.notna(
                    amt
                )
            ):
                if (
                    median_val / 4
                    <= amt
                    <= median_val * 4
                ):
                    return "RADERAS: AI-Brus (Inom 4x)"

            return "Ovanlig Mängd på MotPlats"
            
        elif top_feature in ["Relative_Payload_Match_Segment", "Log_WeightIn", "Log_WeightOut"]:
            if ttype == 1 and pscore > 0.05:
                return "Diff. i Vikt och Mängd"
            return "RADERAS: AI-Vikt Brus"

        elif top_feature == "Relative_Dest_Frequency":
            if fuel_dest_hist <= 3:
                return "Ovanlig Artikel på MotPlats"

            return "RADERAS: AI-Frekvens Brus"

        elif top_feature == "Relative_Route_Frequency":
            if fuel_dest_hist <= 3:
                return "Ovanlig Artikel på MotPlats"

            if (
                route_count_3y
                < RULE_RARE_ROUTE_MAX_COUNT_3Y
                and route_count_prev_year
                <= RULE_RARE_ROUTE_MAX_COUNT_PREV_YEAR
            ):
                return "Sällsynt rutt för Artikel"

            return "RADERAS: AI-Frekvens Brus"

        return "Ovanlig profil"

    # 7.7 Applicerar triggerklassificeringen

    # Triggerfunktionen appliceras endast på kandidater som ännu saknar klassificering.
    # Återanvända triggers lämnas orörda och nya klassificeringar skrivs tillbaka till motsvarande index.

    if len(new_anomaly_indices) > 0:
        pdf_new.loc[
            new_anomaly_indices,
            'Trigger'
        ] = [
            get_final_trigger(idx)
            for idx in new_anomaly_indices
        ]

        pdf_new.loc[
            new_anomaly_indices,
            'Trigger_Classification_Timestamp_UTC'
        ] = pd.Timestamp.utcnow().tz_localize(None)

    else:
        print("STEG 7.7 | Ingen ny triggerklassificering behövs. Samtliga aktuella triggers återanvänds.")

    # 7.8 Definierar interna brustriggers och skyddade triggers

    # Interna brustriggers och skyddade verksamhetstriggers definieras i separata listor.
    # Bruslistan innehåller förklaringar som ska avaktiveras före slutlig rapportering.

    noise_triggers = [
        "Avskriven Traktormängd (Naturlig Variation)",
        "RADERAS: Avskriven Traktormängd",
        "RADERAS: AI-Vikt (Brus)",
        "RADERAS: AI-Vikt Brus",
        "RADERAS: AI-Frekvens Brus",
        "RADERAS: Normal Specialmängd",
        "RADERAS: AI-Brus (Inom 4x)",
        (
        "RADERAS: AI-Brus "
        "(Normal mängd för Artikel på MotPlats)"
        )
    ]
    
    protected_triggers = [
        "Övervikt",
        "Mikromängd",
        "Mängd lika med 0",
        "Diff. i Vikt och Mängd",
        "Samma LevPlats som MotPlats",
        "Ovanlig Artikel på MotPlats",
        "Sällsynt rutt för Artikel",
        "Ovanlig Mängd på MotPlats",
        "Ovanlig ViktUt",
        "Ovanlig profil"
    ]

    # 7.9 Validerar triggerdefinitionerna

    # Triggerlistorna kontrolleras så att samma text inte samtidigt är skyddad och klassificerad som brus.
    # En överlappning stoppar flödet eftersom utfallet annars skulle bli motsägelsefullt.

    overlapping_trigger_definitions = (
        set(noise_triggers)
        & set(protected_triggers)
    )

    if overlapping_trigger_definitions:
        raise ValueError(
            "Följande triggertexter är både skyddade och "
            "klassificerade som brus: "
            f"{sorted(overlapping_trigger_definitions)}"
        )

    # 7.10 Avaktiverar interna brusträffar

    # Rader med intern brustrigger får Potential_Anomaly noll och tom triggertext.
    # Risk Score och övriga scoringvärden behålls, men raden går inte vidare som aktivt larm.

    mask = (
        pdf_new['Trigger']
        .isin(noise_triggers)
    )

    pdf_new.loc[
        mask,
        [
            'Potential_Anomaly',
            'Trigger'
        ]
    ] = [
        0,
        ""
    ]
    
    # 7.11 Validerar triggerfördelningen efter brusreducering

    # Triggerfördelningen inom rapportperioden sammanställs efter brusreduceringen.
    # Resultatet visar vilka verksamhetsförklaringar som återstår bland aktiva kandidater.

    pdf_print_c5 = pdf_new[(pdf_new['Potential_Anomaly'] == 1) & (pdf_new['StartDate'] >= report_start)]
    
    print("\nSTEG 7.11 | TRIGGERFÖRDELNING EFTER BRUSREDUCERING")
    if not pdf_print_c5.empty:
        print(pdf_print_c5['Trigger'].value_counts())
    else:
        print("STEG 7.11 | Inga aktiva larm återstår efter brusreduceringen.")


    # 7.12 Tar bort tillfälliga lookupkolumner

    # Tillfälliga kolumner från uppslagningen mot tidigare resultat tas bort.
    # Det slutliga scoringunderlaget behåller därmed inte interna jämförelsefält.

    pdf_new.drop(
    columns=[
        "Previous_Trigger",
        "Previous_Trigger_Classification_Timestamp_UTC",
        "Previous_Source_Row_Hash",
        "Previous_Model_Name",
        "Previous_Model_Version"
    ],
    inplace=True,
    errors="ignore"
)

# -----------------------------------------------------------------------------
# Notebook cell 26 (code cell 13 of 26)
# -----------------------------------------------------------------------------
if "pbi_start_date" not in globals():
    raise RuntimeError(
        "pbi_start_date saknas. "
        "STEG 3 måste köras före slutkontrollen."
    )

if "pbi_end_date" not in globals():
    raise RuntimeError(
        "pbi_end_date saknas. "
        "STEG 3 måste köras före slutkontrollen."
    )

# 8.1 Avgränsar aktiva anomalier till rapportperioden

# Aktiva anomalier avgränsas med samma start- och slutdatum som Power BI-perioden.
# Datumgränserna återanvänds från steg 3 för att undvika olika rapporturval i validering och export.

active_anomalies = pdf_new[
    (pdf_new["Potential_Anomaly"] == 1)
    & (
        pd.to_datetime(
            pdf_new["StartDate"],
            errors="coerce"
        )
        >= pbi_start_date
    )
    & (
        pd.to_datetime(
            pdf_new["StartDate"],
            errors="coerce"
        )
        <= pbi_end_date
    )
].copy()

# 8.2 Kontrollerar modellvarianter, triggers och dubbletter

# Modellvarianter, tomma triggers, RADERAS-triggers och dubbla TransactionID kontrolleras.
# Endast VARIED_V2_LOF och HEAVY_V2_LOF accepteras i det slutliga resultatet.

expected_variants = {
    "VARIED_V2_LOF",
    "HEAVY_V2_LOF"
}

actual_variants = set(
    active_anomalies["Model_Variant"]
    .dropna()
    .astype(str)
    .unique()
)

unexpected_variants = (
    actual_variants
    - expected_variants
)

empty_trigger_mask = (
    active_anomalies["Trigger"]
    .fillna("")
    .astype(str)
    .str.strip()
    .eq("")
)

raderas_trigger_mask = (
    active_anomalies["Trigger"]
    .fillna("")
    .astype(str)
    .str.strip()
    .str.startswith("RADERAS:")
)

duplicate_transaction_mask = (
    active_anomalies["TransactionID"]
    .duplicated(keep=False)
)

# 8.3 Sammanställer slutligt resultat per modellvariant och trigger

# Aktiva larm sammanställs per modellvariant och trigger.
# Summeringarna jämför unika transaktioner med radantal och gör resultatets sammansättning granskningsbar.

active_by_variant = (
    active_anomalies
    .groupby("Model_Variant", dropna=False)
    .agg(
        Active_Anomalies=("TransactionID", "count"),
        Unique_Transactions=("TransactionID", "nunique"),
        Empty_Triggers=(
            "Trigger",
            lambda series: (
                series.fillna("")
                .astype(str)
                .str.strip()
                .eq("")
                .sum()
            )
        ),
        RADERAS_Triggers=(
            "Trigger",
            lambda series: (
                series.fillna("")
                .astype(str)
                .str.strip()
                .str.startswith("RADERAS:")
                .sum()
            )
        )
    )
    .sort_index()
)

active_trigger_distribution = (
    active_anomalies
    .groupby(
        [
            "Model_Variant",
            "Trigger"
        ],
        dropna=False
    )
    .size()
    .rename("Count")
    .reset_index()
    .sort_values(
        by=[
            "Model_Variant",
            "Count",
            "Trigger"
        ],
        ascending=[
            True,
            False,
            True
        ]
    )
)

print(
    "=================================================="
)

print(
    "STEG 8 | SLUTKONTROLL FÖRE EXPORT"
)

print(
    "=================================================="
)

print(
    "STEG 8.3 | Aktiva anomalier totalt:",
    len(active_anomalies)
)

print(
    "STEG 8.3 | Unika aktiva TransactionID:",
    active_anomalies["TransactionID"].nunique()
)

print(
    "STEG 8.2 | Tomma triggertexter:",
    int(empty_trigger_mask.sum())
)

print(
    "STEG 8.2 | Kvarvarande RADERAS-triggers:",
    int(raderas_trigger_mask.sum())
)

print(
    "STEG 8.2 | Dubbletter av TransactionID:",
    int(duplicate_transaction_mask.sum())
)

print(
    "STEG 8.2 | Oväntade modellvarianter:",
    sorted(unexpected_variants)
)

print(
    "\nSTEG 8.3 | Aktiva anomalier per modellvariant:"
)

print(
    active_by_variant
)

print(
    "\nSTEG 8.3 | Triggerfördelning per modellvariant:"
)

print(
    active_trigger_distribution.to_string(
        index=False
    )
)


# 8.4 Jämför med tidigare referenskörning

# Antalet aktiva anomalier jämförs informativt med en tidigare referenskörning på 742 larm.
# Skillnaden används inte som godkännandekrav eftersom feature engineering och referensperiod kan förändra utfallet.

previous_reference_count = 742

difference_from_previous = (
    len(active_anomalies)
    - previous_reference_count
)

print(
    "\nSTEG 8.4 | Tidigare referenskörning:",
    previous_reference_count
)

print(
    "STEG 8.4 | Aktuell körning:",
    len(active_anomalies)
)

print(
    "STEG 8.4 | Skillnad mot tidigare referenskörning:",
    difference_from_previous
)

if difference_from_previous > 0:
    print(
        "STEG 8.4 | Aktuell körning innehåller "
        f"{difference_from_previous} fler aktiva anomalier "
        "än den tidigare referenskörningen."
    )

elif difference_from_previous < 0:
    print(
        "STEG 8.4 | Aktuell körning innehåller "
        f"{abs(difference_from_previous)} färre aktiva anomalier "
        "än den tidigare referenskörningen."
    )

else:
    print(
        "STEG 8.4 | Aktuell körning har samma antal aktiva anomalier "
        "som den tidigare referenskörningen."
    )

# 8.5 Stoppar flödet om slutkontrollen inte godkänns

# Flödet stoppas om dubbletter, tomma triggers, RADERAS-triggers eller oväntade modellvarianter finns kvar.
# Även summeringen per modellvariant måste stämma med det totala antalet aktiva anomalier.

if active_anomalies["TransactionID"].nunique() != len(
    active_anomalies
):
    raise ValueError(
        "Aktiva anomalier innehåller duplicerade "
        "TransactionID."
    )

if empty_trigger_mask.any():
    raise ValueError(
        "Det finns aktiva anomalier med tom Trigger."
    )

if raderas_trigger_mask.any():
    raise ValueError(
        "Det finns aktiva anomalier med kvarvarande "
        "RADERAS-trigger."
    )

if unexpected_variants:
    raise ValueError(
        "Det finns oväntade modellvarianter bland "
        f"aktiva anomalier: {sorted(unexpected_variants)}"
    )

if int(
    active_by_variant["Active_Anomalies"].sum()
) != len(active_anomalies):
    raise ValueError(
        "Summeringen per modellvariant matchar inte "
        "det totala antalet aktiva anomalier."
    )

print(
    "\nSTEG 8 GODKÄNT | "
    "Resultatet är validerat och kan exporteras i STEG 9."
)

# -----------------------------------------------------------------------------
# Notebook cell 28 (code cell 14 of 26)
# -----------------------------------------------------------------------------
# 8.6 Visar verksamhetsnära stickprov av rutt- och mängdavvikelser

# Stickprov för ruttfel och mängdavvikelser skapas för manuell verksamhetsgranskning.
# Urvalen sorteras efter Risk Score men ändrar inte scoringresultatet.

pbi_start_date = pd.Timestamp(f"{datetime.now().year - 1}-01-01")

df_pbi_anomalier = pdf_new[
    (pdf_new['Potential_Anomaly'] == 1) &
    (pdf_new['StartDate'] >= pbi_start_date)
].copy()

print("STEG 8.6 | STICKPROV: SAMMA KÄLLA OCH DESTINATION")
kolumner_ruttfel = [
    'TransactionID', 'StartDate', 'SourcePlaceID', 'DestPlaceID',
    'Amount', 'Fuel_Route_Count',
    'Risk_Score'    # Kolumnnamnet följer scoringkontraktet
]

df_pbi_ruttfel = df_pbi_anomalier[df_pbi_anomalier['Trigger'] == "Samma LevPlats som MotPlats"]
print(f"STEG 8.6 | Antal träffar i urvalet: {len(df_pbi_ruttfel)}")
display(df_pbi_ruttfel[kolumner_ruttfel].sort_values(by='Risk_Score', ascending=False).head(50))

print("\n" + "="*80 + "\n")

print("STEG 8.6 | STICKPROV: MÄNGDAVVIKELSER")
df_pbi_ovanlig_mangd = df_pbi_anomalier[
    df_pbi_anomalier['Trigger'].isin(["Ovanlig Mängd på MotPlats", "Mikromängd"])
].copy()

kolumner_mangd = [
    'TransactionID', 'StartDate', 'Trigger', 'FuelID', 'DestPlaceID',
    'TransportTypeID', 'Amount', 'Dest_Occurrence_Count',
    'Route_Occurrence_Count', 'Risk_Score'   # Kolumnnamnet följer scoringkontraktet
]
print(f"STEG 8.6 | Antal mängdavvikelser i urvalet: {len(df_pbi_ovanlig_mangd)}")
display(df_pbi_ovanlig_mangd[kolumner_mangd].sort_values(by='Risk_Score', ascending=False).head(100))

# -----------------------------------------------------------------------------
# Notebook cell 30 (code cell 15 of 26)
# -----------------------------------------------------------------------------
# 9.1 Skapar och avgränsar slutligt larmunderlag

# Aktiva anomalier avgränsas till rapportperioden och exportkontraktets kolumner definieras.
# Underlaget innehåller transaktionsdata, trigger, modellmetadata, källhash och körningsmetadata.

report_cols = [
'TransactionID',
'StartDate',
'Risk_Score',
'Trigger',
'Amount',
'WeightIn',
'WeightOut',
'TransportTypeID',
'SourcePlaceID',
'DestPlaceID',
'FuelID',
'FuelTypeID',
'Model_Variant',
'Model_Name',
'Model_Version',
'Source_Row_Hash',
'Scoring_Timestamp_UTC',
'Trigger_Classification_Timestamp_UTC',
'Scoring_Environment',
"DateKey",
"Priority"
]

anomalies_df = pdf_new[pdf_new['Potential_Anomaly'] == 1].copy()

powerbi_start_date = pd.Timestamp(f"{datetime.now().year - 1}-01-01")
anomalies_df = anomalies_df[anomalies_df['StartDate'] >= powerbi_start_date]

# 9.2 Prioriterar larm och skapar DateKey

# Verksamhetskritiska triggers får prioritet 1 och larmen sorteras därefter på Risk Score.
# DateKey skapas från StartDate för användning i Power BI:s datumdimension.

anomalies_df['Priority'] = 0
anomalies_df.loc[
    anomalies_df['Trigger'].isin([
        "Samma LevPlats som MotPlats",
        "Diff. i Vikt och Mängd",
        "Mängd lika med 0",
        "Övervikt"
    ]),
    'Priority'
] = 1

anomalies_df = anomalies_df.sort_values(by=['Priority', 'Risk_Score'], ascending=[False, False])

anomalies_df['DateKey'] = anomalies_df['StartDate'].dt.strftime('%Y%m%d').astype(int)

# 9.3 Validerar exportkolumner och målmiljö

# Samtliga exportkolumner och kombinationen av miljö och måltabell valideras.
# Säkerhetsstoppet förhindrar att TEST-miljö skriver till produktionstabellen.

missing_export_columns = [
    column
    for column in report_cols
    if column not in anomalies_df.columns
]

if missing_export_columns:
    raise ValueError(
        "Exporten stoppas eftersom följande kolumner saknas: "
        f"{missing_export_columns}"
)

final_export = anomalies_df[
report_cols
].copy()

if ENVIRONMENT == "TEST" and TARGET_TABLE == "t_anomaly_results_pbi_v2":
    raise RuntimeError(
        "Säkerhetsstopp: TEST får inte skriva till produktionstabellen."
    )

# 9.4 Skriver slutligt larmunderlag till resultattabellen

# Det validerade exportunderlaget konverteras till Spark och skriver över den aktuella Delta-tabellen.
# overwriteSchema används för att hålla måltabellens schema synkroniserat med exportkontraktet.

(
    spark.createDataFrame(final_export)
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(TARGET_TABLE)
)

print(
f"STEG 9 KLART | Slutlig export genomförd till "
f"'{TARGET_TABLE}'. "
f"{len(final_export)} larm har persisterats. "
f"Miljö: {ENVIRONMENT}."
)

# -----------------------------------------------------------------------------
# Notebook cell 32 (code cell 16 of 26)
# -----------------------------------------------------------------------------
# 10.1 Kontrollerar senaste transaktion och senaste exporterade larm

# Senaste scannade transaktion jämförs med senaste exporterade anomali.
# Skillnaden visar avståndet mellan datans senaste datum och det senaste larmdatumet utan att ändra sparade data.

senaste_raden = pdf_new['StartDate'].max()
senaste_anomalin = final_export['StartDate'].max() if len(final_export) > 0 else pd.NaT

print(f"STEG 10.1 | Senaste transaktionen i scoringunderlaget: {senaste_raden}")
print(f"STEG 10.1 | Senaste exporterade larmdatum: {senaste_anomalin}")
print("-" * 50)

if pd.notna(senaste_anomalin):
    dagar_sedan_anomali = (senaste_raden - senaste_anomalin).days

    if dagar_sedan_anomali >= 10:
        print(f"STEG 10.1 | Scoringunderlaget sträcker sig till {senaste_raden.strftime('%Y-%m-%d')}. Det senaste exporterade larmet ligger {dagar_sedan_anomali} dagar tidigare.")
    else:
        print(f"STEG 10.1 | Det senaste exporterade larmet ligger {dagar_sedan_anomali} dagar före datans senaste datum.")
else:
    print("STEG 10.1 | Inga larm exporterades i denna körning.")

# -----------------------------------------------------------------------------
# Notebook cell 34 (code cell 17 of 26)
# -----------------------------------------------------------------------------
# 10.2 Visar de 20 senaste larmen

# En granskningsvy kopieras från exportunderlaget, avrundas och sorteras med senaste StartDate först.
# De 20 senaste larmen visas som en läsbar efterkontroll av den sparade exporten.

granskningsvy = final_export.copy()

if 'Risk_Score' in granskningsvy.columns:
    granskningsvy['Risk_Score'] = (
        granskningsvy['Risk_Score']
        .round(2)
    )

if 'Amount' in granskningsvy.columns:
    granskningsvy['Amount'] = (
        granskningsvy['Amount']
        .round(3)
    )

granskningsvy = granskningsvy.sort_values(
    by='StartDate',
    ascending=False
)

print(
    f"STEG 10.2 | Visar de 20 senaste larmen av totalt "
    f"{len(final_export)} flaggade larm:"
)

display(
    granskningsvy.head(20)
)

# -----------------------------------------------------------------------------
# Notebook cell 36 (code cell 18 of 26)
# -----------------------------------------------------------------------------
# =====================================================================
# READ-ONLY-SIMULERING AV VILLKORET FÖR "OVANLIG PROFIL"
# Syfte:
# - analysera kandidater som klassificerades som brus
# - identifiera multivariata SHAP-mönster
# - kontrollera om någon kandidat saknar verifierad normalförklaring
# Säkerhet:
# - ändrar inte pdf_new
# - kör inte SHAP eller modellen igen
# - skriver inte till någon tabell
# =====================================================================

import numpy as np
import pandas as pd


print("=" * 76)
print('DEBUG D.1 | READ-ONLY-SIMULERING AV "OVANLIG PROFIL"')
print("=" * 76)


# =====================================================================
# 1. KONTROLLERA NÖDVÄNDIGA OBJEKT
# =====================================================================

required_objects = [
    "pdf_new",
    "shap_values_dict",
    "shap_feature_names_dict",
    "get_final_trigger",
    "noise_triggers"
]

missing_objects = [
    object_name
    for object_name in required_objects
    if object_name not in globals()
]

if missing_objects:
    raise RuntimeError(
        "Simuleringen stoppas. Följande objekt saknas: "
        f"{missing_objects}. "
        "STEG 6B måste finnas kvar i samma notebooksession."
    )

required_columns = [
    "TransactionID",
    "StartDate",
    "FuelID",
    "TransportTypeID",
    "SourcePlaceID",
    "DestPlaceID",
    "Amount",
    "WeightIn",
    "WeightOut",
    "Payload_Mismatch_Score",
    "Hard_Rule_Triggered",
    "Risk_Score",
    "Amount_Median",
    "Fuel_Dest_Historical_Count",
    "Fuel_Dest_Amount_Median",
    "Route_Occurrence_Count3Y",
    "Route_Occurrence_CountPrevYear",
    "Model_Variant"
]

missing_columns = [
    column
    for column in required_columns
    if column not in pdf_new.columns
]

if missing_columns:
    raise ValueError(
        "Simuleringen stoppas eftersom pdf_new saknar: "
        f"{missing_columns}"
    )


# =====================================================================
# 2. DEFINIERA FEATUREGRUPPER
# =====================================================================

feature_group_map = {
    "Log_WeightIn": "WEIGHT",
    "Log_WeightOut": "WEIGHT",
    "Relative_Payload_Match_Segment": "PAYLOAD",
    "Relative_Amount_Dest_Segment": "AMOUNT",
    "Relative_Amount_Route_Segment": "AMOUNT",
    "Log_Amount": "AMOUNT",
    "Relative_Dest_Frequency": "FREQUENCY",
    "Relative_Route_Frequency": "FREQUENCY",
    "Is_Same_Source_Dest": "ROUTING"
}

# -----------------------------------------------------------------------------
# Notebook cell 38 (code cell 19 of 26)
# -----------------------------------------------------------------------------
# =====================================================================
# 3. ÅTERSKAPA TRIGGERRESULTAT READ-ONLY
# get_final_trigger returnerar endast en text.
# Resultatet tilldelas inte tillbaka till pdf_new.
# =====================================================================

classified_indices = sorted(
    set(shap_values_dict.keys())
    & set(shap_feature_names_dict.keys())
)

if not classified_indices:
    raise RuntimeError(
        "Inga sparade SHAP-klassificeringar finns i sessionen."
    )

simulation_rows = []


for actual_idx in classified_indices:

    if actual_idx not in pdf_new.index:
        continue

    row = pdf_new.loc[actual_idx]

    simulated_trigger = get_final_trigger(
        actual_idx
    )

    shap_values = np.asarray(
        shap_values_dict[actual_idx]
    ).reshape(-1)

    shap_names = list(
        shap_feature_names_dict[actual_idx]
    )

    if len(shap_values) != len(shap_names):
        raise ValueError(
            "SHAP-längden matchar inte featurenamnen för "
            f"index {actual_idx}."
        )

    shap_pairs = sorted(
        zip(
            shap_names,
            shap_values
        ),
        key=lambda item: item[1]
    )

    negative_pairs = [
        (
            feature_name,
            float(shap_value)
        )
        for feature_name, shap_value in shap_pairs
        if shap_value < 0
    ]

    negative_groups = sorted(
        {
            feature_group_map.get(
                feature_name,
                "UNMAPPED"
            )
            for feature_name, _ in negative_pairs
        }
    )

    most_negative_feature = (
        negative_pairs[0][0]
        if negative_pairs
        else ""
    )

    most_negative_value = (
        negative_pairs[0][1]
        if negative_pairs
        else np.nan
    )

    second_negative_feature = (
        negative_pairs[1][0]
        if len(negative_pairs) >= 2
        else ""
    )

    second_negative_value = (
        negative_pairs[1][1]
        if len(negative_pairs) >= 2
        else np.nan
    )

    total_negative_shap = float(
        sum(
            shap_value
            for _, shap_value in negative_pairs
        )
    )

    amount = pd.to_numeric(
        pd.Series(
            [row.get("Amount")]
        ),
        errors="coerce"
    ).iloc[0]

    payload_score = pd.to_numeric(
        pd.Series(
            [row.get("Payload_Mismatch_Score")]
        ),
        errors="coerce"
    ).fillna(0.0).iloc[0]

    route_median = pd.to_numeric(
        pd.Series(
            [row.get("Amount_Median")]
        ),
        errors="coerce"
    ).iloc[0]

    destination_median = pd.to_numeric(
        pd.Series(
            [row.get("Fuel_Dest_Amount_Median")]
        ),
        errors="coerce"
    ).iloc[0]

    destination_history = pd.to_numeric(
        pd.Series(
            [row.get("Fuel_Dest_Historical_Count")]
        ),
        errors="coerce"
    ).fillna(0).iloc[0]

    route_count_3y = pd.to_numeric(
        pd.Series(
            [row.get("Route_Occurrence_Count3Y")]
        ),
        errors="coerce"
    ).fillna(0).iloc[0]

    route_count_previous_year = pd.to_numeric(
        pd.Series(
            [row.get("Route_Occurrence_CountPrevYear")]
        ),
        errors="coerce"
    ).fillna(0).iloc[0]

    weight_in_missing = pd.isna(
        row.get("WeightIn")
    )

    weight_out_missing = pd.isna(
        row.get("WeightOut")
    )

    established_destination = bool(
        destination_history > 3
    )

    established_route = bool(
        route_count_3y
        >= RULE_RARE_ROUTE_MAX_COUNT_3Y
        or route_count_previous_year
        > RULE_RARE_ROUTE_MAX_COUNT_PREV_YEAR
    )

    amount_normal_destination = False

    if (
        pd.notna(amount)
        and pd.notna(destination_median)
        and destination_median > 0
        and established_destination
    ):
        amount_normal_destination = bool(
            destination_median / 4
            <= amount
            <= destination_median * 4
        )

    amount_normal_route = False

    if (
        pd.notna(amount)
        and pd.notna(route_median)
        and route_median > 0
    ):
        amount_normal_route = bool(
            route_median / 4
            <= amount
            <= route_median * 4
        )

    payload_normal = bool(
        payload_score
        <= RULE_WEIGHT_DIFF_LIMIT
    )

    verified_normal_profile = bool(
        established_destination
        and established_route
        and amount_normal_destination
        and amount_normal_route
        and payload_normal
    )

    is_noise_trigger = bool(
        simulated_trigger in noise_triggers
    )

    is_hard_rule = bool(
        row.get(
            "Hard_Rule_Triggered",
            False
        )
    )

    multigroup_shap = bool(
        len(negative_pairs) >= 2
        and len(negative_groups) >= 2
    )

    # Detta är endast en diagnostisk kandidatflagga.
    # Den ändrar ingen trigger.
    # En rad flaggas bara när:
    # - den är en ren modellträff
    # - nuvarande triggerfunktion tar bort den som brus
    # - minst två negativa features finns
    # - minst två featuregrupper bidrar
    # - den fullständiga normalprofilen inte är verifierad
    profile_candidate = bool(
        not is_hard_rule
        and is_noise_trigger
        and multigroup_shap
        and not verified_normal_profile
    )

    simulation_rows.append(
        {
            "Source_Index": actual_idx,
            "TransactionID": row.get(
                "TransactionID"
            ),
            "StartDate": row.get(
                "StartDate"
            ),
            "Model_Variant": row.get(
                "Model_Variant"
            ),
            "FuelID": row.get(
                "FuelID"
            ),
            "TransportTypeID": row.get(
                "TransportTypeID"
            ),
            "SourcePlaceID": row.get(
                "SourcePlaceID"
            ),
            "DestPlaceID": row.get(
                "DestPlaceID"
            ),
            "Amount": amount,
            "WeightIn_Missing": (
                weight_in_missing
            ),
            "WeightOut_Missing": (
                weight_out_missing
            ),
            "Payload_Mismatch_Score": (
                payload_score
            ),
            "Risk_Score": row.get(
                "Risk_Score"
            ),
            "Simulated_Trigger": (
                simulated_trigger
            ),
            "Is_Noise_Trigger": (
                is_noise_trigger
            ),
            "Hard_Rule_Triggered": (
                is_hard_rule
            ),
            "Negative_Feature_Count": len(
                negative_pairs
            ),
            "Negative_Group_Count": len(
                negative_groups
            ),
            "Negative_Groups": ", ".join(
                negative_groups
            ),
            "Most_Negative_Feature": (
                most_negative_feature
            ),
            "Most_Negative_SHAP": (
                most_negative_value
            ),
            "Second_Negative_Feature": (
                second_negative_feature
            ),
            "Second_Negative_SHAP": (
                second_negative_value
            ),
            "Total_Negative_SHAP": (
                total_negative_shap
            ),
            "Established_Destination": (
                established_destination
            ),
            "Established_Route": (
                established_route
            ),
            "Amount_Normal_Destination": (
                amount_normal_destination
            ),
            "Amount_Normal_Route": (
                amount_normal_route
            ),
            "Payload_Normal": (
                payload_normal
            ),
            "Verified_Normal_Profile": (
                verified_normal_profile
            ),
            "Multigroup_SHAP": (
                multigroup_shap
            ),
            "Diagnostic_Profile_Candidate": (
                profile_candidate
            )
        }
    )

# -----------------------------------------------------------------------------
# Notebook cell 40 (code cell 20 of 26)
# -----------------------------------------------------------------------------
profile_simulation = pd.DataFrame(
    simulation_rows
)

profile_simulation["StartDate"] = pd.to_datetime(
    profile_simulation["StartDate"],
    errors="coerce"
)


# =====================================================================
# 4. ÖVERGRIPANDE KONTROLL
# =====================================================================

print("\nDEBUG D.1.3 | Antal SHAP-klassificerade kandidater:")

print(
    len(profile_simulation)
)

print("\nDEBUG D.1.3 | Simulerad triggerfördelning:")

simulated_trigger_distribution = (
    profile_simulation[
        "Simulated_Trigger"
    ]
    .value_counts(
        dropna=False
    )
    .rename_axis(
        "Simulated_Trigger"
    )
    .reset_index(
        name="Rows"
    )
)

display(
    simulated_trigger_distribution
)


# =====================================================================
# 5. BORTTAGNA BRUSKANDIDATER
# =====================================================================

removed_noise_candidates = (
    profile_simulation.loc[
        profile_simulation[
            "Is_Noise_Trigger"
        ]
    ]
    .copy()
)

print("\nDEBUG D.1.3 | Kandidater som klassificeras som brus:")

print(
    len(removed_noise_candidates)
)

noise_summary = (
    removed_noise_candidates
    .groupby(
        "Simulated_Trigger",
        dropna=False
    )
    .agg(
        Rows=(
            "TransactionID",
            "count"
        ),
        Verified_Normal_Rows=(
            "Verified_Normal_Profile",
            "sum"
        ),
        Multigroup_SHAP_Rows=(
            "Multigroup_SHAP",
            "sum"
        ),
        Diagnostic_Profile_Candidates=(
            "Diagnostic_Profile_Candidate",
            "sum"
        ),
        Risk_Min=(
            "Risk_Score",
            "min"
        ),
        Risk_Median=(
            "Risk_Score",
            "median"
        ),
        Risk_Max=(
            "Risk_Score",
            "max"
        )
    )
    .reset_index()
    .sort_values(
        "Rows",
        ascending=False
    )
)

print("\nDEBUG D.1.3 | Bruskandidater per intern trigger:")

display(
    noise_summary
)


# =====================================================================
# 6. NORMALFÖRKLARINGAR
# =====================================================================

normality_summary = (
    removed_noise_candidates
    .groupby(
        [
            "Established_Destination",
            "Established_Route",
            "Amount_Normal_Destination",
            "Amount_Normal_Route",
            "Payload_Normal",
            "WeightIn_Missing",
            "WeightOut_Missing"
        ],
        dropna=False
    )
    .agg(
        Rows=(
            "TransactionID",
            "count"
        ),
        Multigroup_SHAP_Rows=(
            "Multigroup_SHAP",
            "sum"
        ),
        Diagnostic_Profile_Candidates=(
            "Diagnostic_Profile_Candidate",
            "sum"
        ),
        Risk_Median=(
            "Risk_Score",
            "median"
        ),
        Risk_Max=(
            "Risk_Score",
            "max"
        )
    )
    .reset_index()
    .sort_values(
        "Rows",
        ascending=False
    )
)

print("\nDEBUG D.1.3 | Normalitetsförklaringar för borttagna kandidater:")

display(
    normality_summary
)


# =====================================================================
# 7. DIAGNOSTISKA PROFILKANDIDATER
# =====================================================================

diagnostic_profile_candidates = (
    profile_simulation.loc[
        profile_simulation[
            "Diagnostic_Profile_Candidate"
        ]
    ]
    .copy()
    .sort_values(
        [
            "Negative_Group_Count",
            "Total_Negative_SHAP",
            "Risk_Score"
        ],
        ascending=[
            False,
            True,
            False
        ]
    )
)

print("\n" + "=" * 76)
print("DEBUG D.1.3 | DIAGNOSTISKA KANDIDATER FÖR OVANLIG PROFIL")
print("=" * 76)

print(
    "DEBUG D.1.3 | Antal diagnostiska profilkandidater:",
    len(
        diagnostic_profile_candidates
    )
)

# -----------------------------------------------------------------------------
# Notebook cell 42 (code cell 21 of 26)
# -----------------------------------------------------------------------------
if diagnostic_profile_candidates.empty:

    print(
        "Ingen borttagen ren modellträff uppfyller "
        "det konservativa multivariata kandidatvillkoret."
    )

else:

    candidate_group_summary = (
        diagnostic_profile_candidates
        .groupby(
            [
                "Model_Variant",
                "FuelID",
                "TransportTypeID",
                "SourcePlaceID",
                "DestPlaceID",
                "Simulated_Trigger"
            ],
            dropna=False
        )
        .agg(
            Rows=(
                "TransactionID",
                "count"
            ),
            Negative_Features_Median=(
                "Negative_Feature_Count",
                "median"
            ),
            Negative_Groups_Median=(
                "Negative_Group_Count",
                "median"
            ),
            Risk_Min=(
                "Risk_Score",
                "min"
            ),
            Risk_Median=(
                "Risk_Score",
                "median"
            ),
            Risk_Max=(
                "Risk_Score",
                "max"
            ),
            Amount_Min=(
                "Amount",
                "min"
            ),
            Amount_Median=(
                "Amount",
                "median"
            ),
            Amount_Max=(
                "Amount",
                "max"
            )
        )
        .reset_index()
        .sort_values(
            [
                "Rows",
                "Risk_Median"
            ],
            ascending=[
                False,
                False
            ]
        )
    )

    print(
        "\nDEBUG D.1.4 | Profilkandidater per verksamhetskombination:"
    )

    display(
        candidate_group_summary
    )

    detail_columns = [
        "TransactionID",
        "StartDate",
        "Model_Variant",
        "FuelID",
        "TransportTypeID",
        "SourcePlaceID",
        "DestPlaceID",
        "Amount",
        "Risk_Score",
        "Simulated_Trigger",
        "Negative_Feature_Count",
        "Negative_Group_Count",
        "Negative_Groups",
        "Most_Negative_Feature",
        "Most_Negative_SHAP",
        "Second_Negative_Feature",
        "Second_Negative_SHAP",
        "Total_Negative_SHAP",
        "Established_Destination",
        "Established_Route",
        "Amount_Normal_Destination",
        "Amount_Normal_Route",
        "Payload_Normal",
        "WeightIn_Missing",
        "WeightOut_Missing"
    ]

    print(
        "\nDEBUG D.1.4 | De 100 högst prioriterade diagnostiska "
        "profilkandidaterna:"
    )

    display(
        diagnostic_profile_candidates[
            detail_columns
        ].head(100)
    )


# =====================================================================
# 8. KONTROLL AV MULTIGRUPP UTAN KANDIDATSTATUS
# =====================================================================

multigroup_but_normal = (
    removed_noise_candidates.loc[
        removed_noise_candidates[
            "Multigroup_SHAP"
        ]
        &
        removed_noise_candidates[
            "Verified_Normal_Profile"
        ]
    ]
    .copy()
)

print(
    "\nDEBUG D.1.4 | Multigrupp-SHAP med verifierad "
    "normalprofil:"
)

print(
    len(
        multigroup_but_normal
    )
)


# =====================================================================
# 9. SLUTLIG READ-ONLY-STATUS
# =====================================================================

print("\n" + "=" * 76)
print("DEBUG D.1 KLART | SIMULERINGEN ÄR SLUTFÖRD")
print("=" * 76)

print(
    "Säkerhetsstatus: Följande har inte genomförts:"
)

print(
    "- Ingen ändring av Trigger."
)

print(
    "- Ingen ändring av Potential_Anomaly."
)

print(
    "- Ingen SHAP-omkörning."
)

print(
    "- Ingen modellscoring."
)

print(
    "- Ingen modellträning."
)

print(
    "- Ingen tabellskrivning."
)

print(
    "- Den befintliga TEST-exporten är oförändrad."
)

# -----------------------------------------------------------------------------
# Notebook cell 44 (code cell 22 of 26)
# -----------------------------------------------------------------------------
# =================================================================
# FÖRFINAD READ-ONLY-KONTROLL AV OVANLIG PROFIL
# Återanvänder profile_simulation.
# Ändrar inga triggers eller scoringresultat.
# =================================================================

if "profile_simulation" not in globals():
    raise RuntimeError(
        "profile_simulation saknas. "
        "Den föregående read-only-simuleringen måste finnas i sessionen."
    )

refined_profile_simulation = profile_simulation.copy()

refined_profile_simulation[
    "Valid_Weight_Signal"
] = (
    ~refined_profile_simulation[
        "WeightIn_Missing"
    ]
    &
    ~refined_profile_simulation[
        "WeightOut_Missing"
    ]
)

refined_profile_simulation[
    "Amount_Not_Normal_Destination_Or_Route"
] = (
    ~refined_profile_simulation[
        "Amount_Normal_Destination"
    ]
    &
    ~refined_profile_simulation[
        "Amount_Normal_Route"
    ]
)

def remove_invalid_weight_group(row):

    groups = {
        group.strip()
        for group in str(
            row["Negative_Groups"]
        ).split(",")
        if group.strip()
    }

    if not row["Valid_Weight_Signal"]:
        groups.discard("WEIGHT")

    return sorted(groups)

refined_profile_simulation[
    "Valid_Negative_Groups"
] = (
    refined_profile_simulation.apply(
        remove_invalid_weight_group,
        axis=1
    )
)

refined_profile_simulation[
    "Valid_Negative_Group_Count"
] = (
    refined_profile_simulation[
        "Valid_Negative_Groups"
    ].apply(len)
)

refined_profile_simulation[
    "Refined_Profile_Candidate"
] = (
    ~refined_profile_simulation[
        "Hard_Rule_Triggered"
    ]
    &
    refined_profile_simulation[
        "Is_Noise_Trigger"
    ]
    &
    refined_profile_simulation[
        "Amount_Not_Normal_Destination_Or_Route"
    ]
    &
    refined_profile_simulation[
        "Payload_Normal"
    ]
    &
    refined_profile_simulation[
        "Valid_Negative_Group_Count"
    ].ge(2)
)

refined_candidates = (
    refined_profile_simulation.loc[
        refined_profile_simulation[
            "Refined_Profile_Candidate"
        ]
    ]
    .copy()
)

print(
    "DEBUG D.2 | Tidigare tekniska kandidater:",
    int(
        profile_simulation[
            "Diagnostic_Profile_Candidate"
        ].sum()
    )
)

print(
    "DEBUG D.2 | Förfinade kandidater:",
    len(refined_candidates)
)

if refined_candidates.empty:
    print(
        "DEBUG D.2 | Ingen kandidat återstår efter krav på "
        "ruttavvikelse och giltiga featuregrupper."
    )
else:
    display(
        refined_candidates[
            [
                "TransactionID",
                "StartDate",
                "Model_Variant",
                "FuelID",
                "TransportTypeID",
                "SourcePlaceID",
                "DestPlaceID",
                "Amount",
                "Risk_Score",
                "Simulated_Trigger",
                "Amount_Normal_Destination",
                "Amount_Normal_Route",
                "WeightIn_Missing",
                "WeightOut_Missing",
                "Valid_Negative_Groups",
                "Valid_Negative_Group_Count",
                "Most_Negative_Feature",
                "Second_Negative_Feature",
                "Total_Negative_SHAP"
            ]
        ]
    )

print(
    "DEBUG D.2 KLART | Read-only-kontrollen är slutförd. "
    "Inga triggers eller scoringresultat har ändrats."
)

# -----------------------------------------------------------------------------
# Notebook cell 46 (code cell 23 of 26)
# -----------------------------------------------------------------------------
# =================================================================
# DEBUG AV ENSKILD SCORINGTRÄFF
# Räknar om SHAP endast för vald transaktion.
# Ändrar inte scoringresultatet.
# =================================================================

TRANSACTION_ID_TO_DEBUG = 1419409


# =================================================================
# 1. HITTA TRANSAKTIONEN I DET FULLSTÄNDIGA SCORINGUNDERLAGET
# Använd pdf_new, inte final_export.
# final_export innehåller inte alla debug- och baselinekolumner.
# =================================================================

if "TransactionID" not in pdf_new.columns:
    raise ValueError(
        "pdf_new saknar TransactionID."
    )

debug_rows = pdf_new[
    pdf_new["TransactionID"].eq(
        TRANSACTION_ID_TO_DEBUG
    )
].copy()

if debug_rows.empty:
    raise ValueError(
        "TransactionID hittades inte i pdf_new: "
        f"{TRANSACTION_ID_TO_DEBUG}"
    )

if len(debug_rows) > 1:
    raise ValueError(
        "TransactionID förekommer flera gånger i pdf_new: "
        f"{TRANSACTION_ID_TO_DEBUG}"
    )

debug_index = debug_rows.index[0]
debug_row = debug_rows.iloc[0]

model_variant = str(
    debug_row["Model_Variant"]
)

if model_variant == "VARIED_V2_LOF":
    debug_model = model_varied
elif model_variant == "HEAVY_V2_LOF":
    debug_model = model_heavy
else:
    raise ValueError(
        "Okänd Model_Variant: "
        f"{model_variant}"
    )

print(
    "=================================================="
)

print(
    "DEBUG D.3 | ANALYS AV ENSKILD SCORINGTRÄFF"
)

print(
    "=================================================="
)

print(
    "TransactionID:",
    TRANSACTION_ID_TO_DEBUG
)

print(
    "Trigger:",
    debug_row.get(
        "Trigger",
        ""
    )
)

print(
    "Potential_Anomaly:",
    debug_row.get(
        "Potential_Anomaly",
        np.nan
    )
)

print(
    "Model_Variant:",
    model_variant
)

print(
    "Model_Name:",
    debug_row.get(
        "Model_Name",
        ""
    )
)

print(
    "Model_Version:",
    debug_row.get(
        "Model_Version",
        ""
    )
)


# =================================================================
# 2. VISA TRANSAKTION OCH HISTORISKA REFERENSVÄRDEN
# =================================================================

diagnostic_columns = [
    "TransactionID",
    "StartDate",
    "Trigger",
    "Potential_Anomaly",
    "Hard_Rule_Triggered",
    "Risk_Score",
    "Amount",
    "WeightIn",
    "WeightOut",
    "Payload_Mismatch_Score",
    "TransportTypeID",
    "FuelID",
    "FuelTypeID",
    "SourcePlaceID",
    "DestPlaceID",
    "Log_Amount",
    "Log_WeightIn",
    "Log_WeightOut",
    "Relative_Payload_Match_Segment",
    "Relative_Dest_Frequency",
    "Relative_Amount_Dest_Segment",
    "Relative_Route_Frequency",
    "Relative_Amount_Route_Segment",
    "Is_Same_Source_Dest",
    "Route_Occurrence_Count3Y",
    "Route_Occurrence_CountPrevYear",
    "Occurrences_Per_Year",
    "Fuel_Dest_Historical_Count",
    "Fuel_Dest_Amount_Median",
    "Amount_Bottom_2_Pct",
    "Amount_Median",
    "Amount_Top_2_Pct",
    "WeightIn_Bottom_2_Pct",
    "WeightIn_Median",
    "WeightIn_Top_2_Pct"
]

existing_diagnostic_columns = [
    column
    for column in diagnostic_columns
    if column in debug_rows.columns
]

display(
    debug_rows[
        existing_diagnostic_columns
    ]
)


# =================================================================
# 3. BERÄKNA MODELLTRÖSKEL FÖR RÄTT POPULATION
# =================================================================

variant_rows = pdf_new[
    pdf_new["Model_Variant"].eq(
        model_variant
    )
].copy()

variant_threshold = float(
    np.percentile(
        variant_rows["Risk_Score"],
        ANOMALY_PERCENTILE
    )
)

risk_score = float(
    debug_row["Risk_Score"]
)

distance_above_threshold = (
    risk_score
    - variant_threshold
)

print(
    "--------------------------------------------------"
)

print(
    "DEBUG D.3 | RISK SCORE OCH TRÖSKEL"
)

print(
    "--------------------------------------------------"
)

print(
    "Risk Score:",
    risk_score
)

print(
    "Percentil:",
    ANOMALY_PERCENTILE
)

print(
    "Tröskel:",
    variant_threshold
)

print(
    "Avstånd över tröskeln:",
    distance_above_threshold
)

print(
    "Andel högre än tröskeln relativt dess absolutvärde:",
    distance_above_threshold
    / (
        abs(
            variant_threshold
        )
        + 1e-12
    )
)

# -----------------------------------------------------------------------------
# Notebook cell 48 (code cell 24 of 26)
# -----------------------------------------------------------------------------
# =================================================================
# 4. DEBUG D.3.2 | MÄNGDKONTROLL MOT HISTORISK BASELINE
# =================================================================
def numeric_value(
    row,
    column
):
    return pd.to_numeric(
        pd.Series(
            [
                row.get(
                    column,
                    np.nan
                )
            ]
        ),
        errors="coerce"
    ).iloc[0]


amount = numeric_value(
    debug_row,
    "Amount"
)

amount_bottom = numeric_value(
    debug_row,
    "Amount_Bottom_2_Pct"
)

amount_median = numeric_value(
    debug_row,
    "Amount_Median"
)

amount_top = numeric_value(
    debug_row,
    "Amount_Top_2_Pct"
)

amount_inside_interval = (
    pd.notna(amount)
    and pd.notna(amount_bottom)
    and pd.notna(amount_top)
    and amount_bottom
    <= amount
    <= amount_top
)

if (
    pd.notna(amount)
    and pd.notna(amount_median)
    and amount_median > 0
):
    amount_deviation_from_median = (
        abs(
            amount
            - amount_median
        )
        / amount_median
    )
else:
    amount_deviation_from_median = np.nan

print(
    "--------------------------------------------------"
)

print(
    "DEBUG D.3.2 | MÄNGDKONTROLL"
)

print(
    "--------------------------------------------------"
)

print(
    "Mängd:",
    amount
)

print(
    "Nedre 2-percentil:",
    amount_bottom
)

print(
    "Median:",
    amount_median
)

print(
    "Övre 98-percentil:",
    amount_top
)

print(
    "Mängd inom historiskt intervall:",
    amount_inside_interval
)

print(
    "Relativ avvikelse från median:",
    amount_deviation_from_median
)


# =================================================================
# 5. VIKT OCH PAYLOAD
# =================================================================

weight_in = numeric_value(
    debug_row,
    "WeightIn"
)

weight_out = numeric_value(
    debug_row,
    "WeightOut"
)

saved_payload_score = numeric_value(
    debug_row,
    "Payload_Mismatch_Score"
)

if (
    pd.notna(weight_in)
    and pd.notna(weight_out)
    and pd.notna(amount)
):
    calculated_payload = abs(
        weight_in
        - weight_out
    )

    payload_absolute_difference = abs(
        calculated_payload
        - amount
    )

    payload_relative_difference = (
        payload_absolute_difference
        / (
            abs(amount)
            + 0.01
        )
    )
else:
    calculated_payload = np.nan
    payload_absolute_difference = np.nan
    payload_relative_difference = np.nan

print(
    "--------------------------------------------------"
)

print(
    "DEBUG D.3.2 | VIKT- OCH PAYLOADKONTROLL"
)

print(
    "--------------------------------------------------"
)

print(
    "WeightIn:",
    weight_in
)

print(
    "WeightOut:",
    weight_out
)

print(
    "Beräknad payload från vikterna:",
    calculated_payload
)

print(
    "Registrerad mängd:",
    amount
)

print(
    "Absolut skillnad:",
    payload_absolute_difference
)

print(
    "Relativ skillnad:",
    payload_relative_difference
)

print(
    "Sparad Payload_Mismatch_Score:",
    saved_payload_score
)


# =================================================================
# 6. RÄKNA OM SHAP ENBART FÖR DEN VALDA TRANSAKTIONEN
# =================================================================

debug_preprocessor = (
    debug_model
    .named_steps["preprocessor"]
)

debug_lof_model = (
    debug_model
    .named_steps["clf"]
)

debug_model_input = debug_rows[
    features
].copy()

variant_model_input = variant_rows[
    features
].copy()

debug_transformed = (
    debug_preprocessor
    .transform(
        debug_model_input
    )
)

variant_transformed = (
    debug_preprocessor
    .transform(
        variant_model_input
    )
)

background_size = min(
    15,
    len(
        variant_transformed
    )
)

debug_background = shap.sample(
    variant_transformed,
    background_size,
    random_state=42
)

debug_explainer = shap.KernelExplainer(
    debug_lof_model.decision_function,
    debug_background
)

debug_shap_values = (
    debug_explainer
    .shap_values(
        debug_transformed,
        nsamples=400
    )
)

debug_shap_values = np.asarray(
    debug_shap_values
)

if debug_shap_values.ndim == 3:
    debug_shap_values = (
        debug_shap_values[0]
    )

debug_shap_values = (
    debug_shap_values
    .reshape(
        -1
    )
)

# -----------------------------------------------------------------------------
# Notebook cell 50 (code cell 25 of 26)
# -----------------------------------------------------------------------------
# =================================================================
# 7. HÄMTA KORREKT TRANSFORMERAD FEATUREORDNING
# Detta är viktigt eftersom preprocessorordningen inte är samma
# som ordningen i features.
# =================================================================



try:
    transformed_feature_names = (
        debug_preprocessor
        .get_feature_names_out()
        .tolist()
    )

    clean_debug_feature_names = [
        feature_name.split(
            "__",
            1
        )[-1]
        for feature_name in transformed_feature_names
    ]

except Exception:
    clean_debug_feature_names = [
        "Log_WeightIn",
        "Log_WeightOut",
        "Relative_Payload_Match_Segment",
        "Relative_Amount_Dest_Segment",
        "Relative_Dest_Frequency",
        "Relative_Route_Frequency",
        "Relative_Amount_Route_Segment",
        "Is_Same_Source_Dest",
        "Log_Amount"
    ]

if (
    len(debug_shap_values)
    != len(
        clean_debug_feature_names
    )
):
    raise ValueError(
        "Antalet SHAP-värden matchar inte "
        "antalet transformerade featurenamn. "
        f"SHAP: {len(debug_shap_values)}. "
        f"Features: {len(clean_debug_feature_names)}."
    )

transformed_debug_values = (
    debug_transformed
    .reshape(
        -1
    )
)

shap_debug_df = pd.DataFrame(
    {
        "Feature": clean_debug_feature_names,
        "Transformed_Value": transformed_debug_values,
        "SHAP_Value": debug_shap_values
    }
)

shap_debug_df[
    "Absolute_SHAP_Value"
] = (
    shap_debug_df[
        "SHAP_Value"
    ]
    .abs()
)

shap_debug_df[
    "Bidrar_till_mer_avvikande"
] = (
    shap_debug_df[
        "SHAP_Value"
    ]
    .lt(0)
)

shap_debug_df = (
    shap_debug_df
    .sort_values(
        by="Absolute_SHAP_Value",
        ascending=False
    )
    .reset_index(
        drop=True
    )
)

print(
    "--------------------------------------------------"
)

print(
    "DEBUG D.3.3 | SHAP-FÖRKLARING"
)

print(
    "--------------------------------------------------"
)

print(
    "Negativa SHAP-värden bidrar till en mer "
    "avvikande LOF-bedömning."
)

display(
    shap_debug_df
)


# =================================================================
# 8. VISA VILKEN FEATURE SOM DEN BEFINTLIGA TRIGGERLOGIKEN
# SKULLE VÄLJA
# =================================================================

negative_shap_rows = (
    shap_debug_df[
        shap_debug_df[
            "SHAP_Value"
        ]
        .lt(0)
    ]
    .sort_values(
        by="SHAP_Value",
        ascending=True
    )
)

if negative_shap_rows.empty:
    selected_top_feature = ""
    selected_top_shap_value = np.nan
else:
    selected_top_feature = (
        negative_shap_rows
        .iloc[0][
            "Feature"
        ]
    )

    selected_top_shap_value = float(
        negative_shap_rows
        .iloc[0][
            "SHAP_Value"
        ]
    )

print(
    "Feature som bör driva triggern:",
    selected_top_feature
)

print(
    "SHAP-värde för denna feature:",
    selected_top_shap_value
)


# =================================================================
# 9. HISTORISKA FÖREKOMSTER
# =================================================================

route_count_3y = numeric_value(
    debug_row,
    "Route_Occurrence_Count3Y"
)

route_count_previous_year = numeric_value(
    debug_row,
    "Route_Occurrence_CountPrevYear"
)

fuel_dest_count = numeric_value(
    debug_row,
    "Fuel_Dest_Historical_Count"
)

print(
    "--------------------------------------------------"
)

print(
    "DEBUG D.3.3 | HISTORISK FREKVENS"
)

print(
    "--------------------------------------------------"
)

print(
    "Route_Occurrence_Count3Y:",
    route_count_3y
)

print(
    "Route_Occurrence_CountPrevYear:",
    route_count_previous_year
)

print(
    "Fuel_Dest_Historical_Count:",
    fuel_dest_count
)

# -----------------------------------------------------------------------------
# Notebook cell 52 (code cell 26 of 26)
# -----------------------------------------------------------------------------
# =================================================================
# Destinationsspecifik mängdkontroll
# Kontrollerar mängden mot medianen för samma:
# - FuelID
# - DestPlaceID
# Samma befintliga 4x-princip används:
# median / 4 <= Amount <= median * 4
# =================================================================

fuel_dest_amount_median = numeric_value(
    debug_row,
    "Fuel_Dest_Amount_Median"
)

if (
    pd.notna(amount)
    and pd.notna(fuel_dest_amount_median)
    and fuel_dest_amount_median > 0
):
    fuel_dest_lower_limit = (
        fuel_dest_amount_median
        / 4
    )

    fuel_dest_upper_limit = (
        fuel_dest_amount_median
        * 4
    )

    amount_inside_fuel_dest_interval = (
        fuel_dest_lower_limit
        <= amount
        <= fuel_dest_upper_limit
    )

else:
    fuel_dest_lower_limit = np.nan
    fuel_dest_upper_limit = np.nan
    amount_inside_fuel_dest_interval = False

print(
    "--------------------------------------------------"
)

print(
    "DESTINATIONSSPECIFIK DEBUG D.3.2 | MÄNGDKONTROLL"
)

print(
    "--------------------------------------------------"
)

print(
    "Fuel_Dest_Amount_Median:",
    fuel_dest_amount_median
)

print(
    "Nedre 4x-gräns:",
    fuel_dest_lower_limit
)

print(
    "Övre 4x-gräns:",
    fuel_dest_upper_limit
)

print(
    "Mängd inom destinationens 4x-intervall:",
    amount_inside_fuel_dest_interval
)


# =================================================================
# 10. PRELIMINÄR VERKSAMHETSNÄRA BEDÖMNING
# =================================================================

amount_looks_normal = (
    amount_inside_interval
    and (
        pd.isna(
            amount_deviation_from_median
        )
        or amount_deviation_from_median
        < RULE_MIN_VOLUME_DEVIATION_PCT
    )
)

payload_looks_normal = (
    pd.isna(
        payload_relative_difference
    )
    or payload_relative_difference
    < RULE_WEIGHT_DIFF_LIMIT
)

route_looks_established = (
    pd.notna(
        route_count_3y
    )
    and route_count_3y
    >= RULE_RARE_ROUTE_MAX_COUNT_3Y
)

destination_looks_established = (
    pd.notna(
        fuel_dest_count
    )
    and fuel_dest_count > 3
)

source_and_destination_differ = (
    int(
        debug_row.get(
            "Is_Same_Source_Dest",
            0
        )
    )
    == 0
)

normal_checks = pd.DataFrame(
    {
        "Kontroll": [
            "Mängden är normal",
            "Payloaden är normal",
            "Rutten är etablerad",
            "Artikeln är etablerad på mottagarplatsen",
            "Källa och destination skiljer sig"
        ],
        "Utfall": [
            amount_looks_normal,
            payload_looks_normal,
            route_looks_established,
            destination_looks_established,
            source_and_destination_differ
        ]
    }
)

print(
    "--------------------------------------------------"
)

print(
    "DEBUG D.3.4 | VERKSAMHETSNÄRA KONTROLLER"
)

print(
    "--------------------------------------------------"
)

display(
    normal_checks
)

all_checks_normal = bool(
    normal_checks[
        "Utfall"
    ]
    .all()
)

print(
    "=================================================="
)

print(
    "DEBUG D.3.4 | PRELIMINÄR BEDÖMNING"
)

print(
    "=================================================="
)

if all_checks_normal:
    print(
        "Samtliga verksamhetsnära kontroller ser normala ut."
    )

    print(
        "Om SHAP främst pekar på en normal feature är "
        "träffen sannolikt en spöktrigger."
    )

    print(
        "Om flera andra features har starka negativa "
        "SHAP-bidrag kan Ovanlig profil fortfarande "
        "vara relevant."
    )

else:
    print(
        "Minst en verksamhetsnära kontroll avviker."
    )

    print(
        "Granska kontrolltabellen och SHAP-tabellen tillsammans."
    )

print(
    "DEBUG D.3 KLART | Analysen av den valda transaktionen är slutförd."
)
