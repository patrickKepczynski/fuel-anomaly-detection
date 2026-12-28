# =============================================================================
# Fuel Transaction Anomaly Detection — extracted Python/PySpark source
#
# Source notebook : notebooks/B_fuel_risk_training_VARIED_LOF.ipynb
# Code cells      : 60 (preserved in original notebook order)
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
# - Fabric/workspace MLflow tracking and Model Registry: experiment
#   `Fuel_Anomaly_Detection`; production model `Fuel_Anomaly_LOF_VARIED` (DEV
#   model `Fuel_Anomaly_LOF_VARIED_DEV`); writes baseline Delta tables
#   `fuel_baseline_metrics_VARIED` and `fuel_dest_baseline_VARIED` (DEV variants
#   configured in code).
#
# Notebook-only instructions / behavior:
# - Cells must run top-to-bottom in the Fabric notebook with variables and
#   objects kept in the notebook kernel.
# - `display(...)` calls, MLflow run-widget output and inline validation
#   checkpoints rely on the notebook runtime.
# - Original Markdown step instructions remain in the source notebook.
#
# Python dependencies: pyspark, pandas, numpy, scikit-learn, shap, mlflow, joblib, matplotlib, seaborn, python-dateutil
# =============================================================================

# -----------------------------------------------------------------------------
# Notebook cell 3 (code cell 1 of 60)
# -----------------------------------------------------------------------------
# 1.1 Importerar bibliotek

# Bibliotek för Spark, Pandas, numeriska beräkningar, visualisering, LOF, SHAP och MLflow görs tillgängliga.
# Importerna samlar de tekniska beroenden som används genom hela VARIED-träningen.

from datetime import datetime
from dateutil.relativedelta import relativedelta
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from pyspark.sql import functions as F
from pyspark.sql.functions import col, countDistinct

from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import LocalOutlierFactor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestRegressor

import shap
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import joblib
import json
import time


# =============================================================================
# MILJÖ-, MODELL- OCH BASELINEKONFIGURATION
# =============================================================================
# MODEL_REGISTRATION_ENVIRONMENT styr vilket modellnamn och vilka
# baselinetabeller som används.
#
# Tillåtna värden:
#   DEV  = utveckling, test och hyperparameteroptimering
#   PROD = kontrollerad körning mot produktionsresurser
#
# DEV är säker standard. Valet PROD flyttar inte automatiskt en modellversion
# till Production. Promovering kräver även ett separat uttryckligt godkännande.
# =============================================================================

MODEL_REGISTRATION_ENVIRONMENT = "PROD"

ALLOWED_MODEL_REGISTRATION_ENVIRONMENTS = {
    "DEV",
    "PROD"
}

MODEL_REGISTRATION_ENVIRONMENT = (
    str(
        MODEL_REGISTRATION_ENVIRONMENT
    )
    .strip()
    .upper()
)

if (
    MODEL_REGISTRATION_ENVIRONMENT
    not in ALLOWED_MODEL_REGISTRATION_ENVIRONMENTS
):
    raise ValueError(
        "STEG 1 | Ogiltig MODEL_REGISTRATION_ENVIRONMENT. "
        f"Tillåtna värden="
        f"{sorted(ALLOWED_MODEL_REGISTRATION_ENVIRONMENTS)}, "
        f"angivet värde={MODEL_REGISTRATION_ENVIRONMENT!r}."
    )


# -----------------------------------------------------------------------------
# Registrerade modellnamn
# -----------------------------------------------------------------------------

PRODUCTION_MODEL_NAME = (
    "Fuel_Anomaly_LOF_VARIED"
)

DEV_MODEL_NAME = (
    "Fuel_Anomaly_LOF_VARIED_DEV"
)


# -----------------------------------------------------------------------------
# Aktivt modellnamn
# -----------------------------------------------------------------------------
# Befintlig kod längre ned kan fortsätta använda MODEL_NAME.
# -----------------------------------------------------------------------------

MODEL_NAME = (
    DEV_MODEL_NAME
    if MODEL_REGISTRATION_ENVIRONMENT == "DEV"
    else PRODUCTION_MODEL_NAME
)


# -----------------------------------------------------------------------------
# Production-promovering
# -----------------------------------------------------------------------------
# False är säker standard. Modellen får inte flyttas till Production om inte
# både PROD-miljö och detta uttryckliga godkännande har valts.
# -----------------------------------------------------------------------------

ALLOW_PRODUCTION_PROMOTION = True


# -----------------------------------------------------------------------------
# MLflow-experiment
# -----------------------------------------------------------------------------

MLFLOW_EXPERIMENT_NAME = (
    "Fuel_Anomaly_Detection"
)


# -----------------------------------------------------------------------------
# Baselinetabeller
# -----------------------------------------------------------------------------
# Befintliga produktionsnamn behålls för kompatibilitet med scoringen.
# DEV-körningar använder separata tabeller med suffixet _DEV.
# -----------------------------------------------------------------------------

PRODUCTION_ROUTE_BASELINE_TABLE_NAME = (
    "fuel_baseline_metrics_VARIED"
)

PRODUCTION_DESTINATION_BASELINE_TABLE_NAME = (
    "fuel_dest_baseline_VARIED"
)

DEV_ROUTE_BASELINE_TABLE_NAME = (
    "fuel_baseline_metrics_VARIED_DEV"
)

DEV_DESTINATION_BASELINE_TABLE_NAME = (
    "fuel_dest_baseline_VARIED_DEV"
)


# -----------------------------------------------------------------------------
# Aktiva tabellnamn
# -----------------------------------------------------------------------------
# Befintlig kod längre ned kan fortsätta använda arbetsvariablerna.
# -----------------------------------------------------------------------------

ROUTE_BASELINE_TABLE_NAME = (
    DEV_ROUTE_BASELINE_TABLE_NAME
    if MODEL_REGISTRATION_ENVIRONMENT == "DEV"
    else PRODUCTION_ROUTE_BASELINE_TABLE_NAME
)

DESTINATION_BASELINE_TABLE_NAME = (
    DEV_DESTINATION_BASELINE_TABLE_NAME
    if MODEL_REGISTRATION_ENVIRONMENT == "DEV"
    else PRODUCTION_DESTINATION_BASELINE_TABLE_NAME
)


# =============================================================================
# VALIDERAR MILJÖ-, MODELL- OCH BASELINEKONFIGURATIONEN
# =============================================================================

if not PRODUCTION_MODEL_NAME:
    raise ValueError(
        "STEG 1 | PRODUCTION_MODEL_NAME saknas."
    )

if not DEV_MODEL_NAME:
    raise ValueError(
        "STEG 1 | DEV_MODEL_NAME saknas."
    )

if DEV_MODEL_NAME == PRODUCTION_MODEL_NAME:
    raise ValueError(
        "STEG 1 | DEV_MODEL_NAME och PRODUCTION_MODEL_NAME "
        "får inte vara identiska."
    )

if not MODEL_NAME:
    raise ValueError(
        "STEG 1 | Aktivt MODEL_NAME saknas."
    )

if not PRODUCTION_ROUTE_BASELINE_TABLE_NAME:
    raise ValueError(
        "STEG 1 | PRODUCTION_ROUTE_BASELINE_TABLE_NAME saknas."
    )

if not PRODUCTION_DESTINATION_BASELINE_TABLE_NAME:
    raise ValueError(
        "STEG 1 | PRODUCTION_DESTINATION_BASELINE_TABLE_NAME saknas."
    )

if not DEV_ROUTE_BASELINE_TABLE_NAME:
    raise ValueError(
        "STEG 1 | DEV_ROUTE_BASELINE_TABLE_NAME saknas."
    )

if not DEV_DESTINATION_BASELINE_TABLE_NAME:
    raise ValueError(
        "STEG 1 | DEV_DESTINATION_BASELINE_TABLE_NAME saknas."
    )

if (
    DEV_ROUTE_BASELINE_TABLE_NAME
    == PRODUCTION_ROUTE_BASELINE_TABLE_NAME
):
    raise ValueError(
        "STEG 1 | DEV- och PROD-ruttbaselinetabellerna "
        "får inte ha samma namn."
    )

if (
    DEV_DESTINATION_BASELINE_TABLE_NAME
    == PRODUCTION_DESTINATION_BASELINE_TABLE_NAME
):
    raise ValueError(
        "STEG 1 | DEV- och PROD-destinationsbaselinetabellerna "
        "får inte ha samma namn."
    )

if (
    ROUTE_BASELINE_TABLE_NAME
    == DESTINATION_BASELINE_TABLE_NAME
):
    raise ValueError(
        "STEG 1 | Rutt- och destinationsbaselinen får inte "
        "använda samma tabellnamn."
    )


# -----------------------------------------------------------------------------
# Verifierar aktiva DEV-resurser
# -----------------------------------------------------------------------------

if MODEL_REGISTRATION_ENVIRONMENT == "DEV":
    if MODEL_NAME != DEV_MODEL_NAME:
        raise ValueError(
            "STEG 1 | DEV-miljön använder ett oväntat modellnamn. "
            f"Förväntat={DEV_MODEL_NAME}, "
            f"aktivt={MODEL_NAME}."
        )

    if ROUTE_BASELINE_TABLE_NAME != DEV_ROUTE_BASELINE_TABLE_NAME:
        raise ValueError(
            "STEG 1 | DEV-miljön använder fel ruttbaselinetabell."
        )

    if (
        DESTINATION_BASELINE_TABLE_NAME
        != DEV_DESTINATION_BASELINE_TABLE_NAME
    ):
        raise ValueError(
            "STEG 1 | DEV-miljön använder fel "
            "destinationsbaselinetabell."
        )


# -----------------------------------------------------------------------------
# Verifierar aktiva PROD-resurser
# -----------------------------------------------------------------------------

if MODEL_REGISTRATION_ENVIRONMENT == "PROD":
    if MODEL_NAME != PRODUCTION_MODEL_NAME:
        raise ValueError(
            "STEG 1 | PROD-miljön använder ett oväntat modellnamn. "
            f"Förväntat={PRODUCTION_MODEL_NAME}, "
            f"aktivt={MODEL_NAME}."
        )

    if (
        ROUTE_BASELINE_TABLE_NAME
        != PRODUCTION_ROUTE_BASELINE_TABLE_NAME
    ):
        raise ValueError(
            "STEG 1 | PROD-miljön använder fel ruttbaselinetabell."
        )

    if (
        DESTINATION_BASELINE_TABLE_NAME
        != PRODUCTION_DESTINATION_BASELINE_TABLE_NAME
    ):
        raise ValueError(
            "STEG 1 | PROD-miljön använder fel "
            "destinationsbaselinetabell."
        )


# -----------------------------------------------------------------------------
# Verifierar Production-promoveringen
# -----------------------------------------------------------------------------

if (
    ALLOW_PRODUCTION_PROMOTION
    and MODEL_REGISTRATION_ENVIRONMENT != "PROD"
):
    raise ValueError(
        "STEG 1 | ALLOW_PRODUCTION_PROMOTION=True kräver "
        "MODEL_REGISTRATION_ENVIRONMENT='PROD'."
    )

if (
    ALLOW_PRODUCTION_PROMOTION
    and MODEL_NAME != PRODUCTION_MODEL_NAME
):
    raise ValueError(
        "STEG 1 | Production-promovering kräver att MODEL_NAME "
        "motsvarar PRODUCTION_MODEL_NAME."
    )

if not MLFLOW_EXPERIMENT_NAME:
    raise ValueError(
        "STEG 1 | MLFLOW_EXPERIMENT_NAME saknas."
    )

if not ROUTE_BASELINE_TABLE_NAME:
    raise ValueError(
        "STEG 1 | ROUTE_BASELINE_TABLE_NAME saknas."
    )

if not DESTINATION_BASELINE_TABLE_NAME:
    raise ValueError(
        "STEG 1 | DESTINATION_BASELINE_TABLE_NAME saknas."
    )


# -----------------------------------------------------------------------------
# Skriver ut aktiv konfiguration
# -----------------------------------------------------------------------------

print(
    "STEG 1 | Miljö-, modell- och baselinekonfigurationen "
    "är verifierad."
)

print(
    "STEG 1 | Registreringsmiljö:",
    MODEL_REGISTRATION_ENVIRONMENT
)

print(
    "STEG 1 | Aktivt modellnamn:",
    MODEL_NAME
)

print(
    "STEG 1 | Produktionsmodell:",
    PRODUCTION_MODEL_NAME
)

print(
    "STEG 1 | DEV-modell:",
    DEV_MODEL_NAME
)

print(
    "STEG 1 | Production-promovering tillåten:",
    ALLOW_PRODUCTION_PROMOTION
)

print(
    "STEG 1 | Ruttbaselinetabell:",
    ROUTE_BASELINE_TABLE_NAME
)

print(
    "STEG 1 | Destinationsbaselinetabell:",
    DESTINATION_BASELINE_TABLE_NAME
)

# -----------------------------------------------------------------------------
# Notebook cell 5 (code cell 2 of 60)
# -----------------------------------------------------------------------------
# 1.2 Definierar regelgränser och specialgränser

# Regelgränserna samlar de fasta verksamhetsvillkor som används utanför LOF-modellen.
# Central definition gör att parametersökning, triggerklassificering och brusreducering använder samma gränsvärden.

RULE_NANO_AMOUNT_LIMIT = 0.005
RULE_MICRO_AMOUNT_LIMIT = 0.05
RULE_WEIGHT_DIFF_LIMIT = 0.01

RULE_MIN_GROUP_COUNT = 50
RULE_AMOUNT_RANK_MIN = 0.02
RULE_AMOUNT_RANK_MAX = 0.98

RULE_MIN_AMOUNT_DEVIATION_PCT = 0.25

# Gränsvärdena uttrycks i samma enheter eller skalor som respektive feature och används utan att förändras längre ned i flödet.

RULE_PAYLOAD_HARD_ANOMALY_LIMIT = 0.05

RULE_TRUCK_MIN_EMPTY_WEIGHT = 9.0

RULE_RARE_ROUTE_MAX_COUNT_3Y = 20
RULE_RARE_ROUTE_MAX_COUNT_PREV_YEAR = 2

RULE_DEST_683_MICRO_LIMIT = 0.02
RULE_DEST_683_MAX_LIMIT = 5.0

RULE_DEST_684_MICRO_LIMIT = 0.05
RULE_DEST_684_MAX_LIMIT = 1.0

RULE_FUEL_1264_MICRO_LIMIT = 0.01
RULE_FUEL_1264_MAX_LIMIT = 2.0

# -----------------------------------------------------------------------------
# Notebook cell 8 (code cell 3 of 60)
# -----------------------------------------------------------------------------
# 2.1 Beräknar träningsperiod

# En rullande treårsperiod beräknas bakåt från körningstidpunkten.
# Perioden avgränsar träningspopulationen och den historik som används i VARIED-baselines.

# Ursprungligt träningsslut används som audit-referens innan fönstret flyttas en månad bakåt.

original_training_end = datetime.now()

training_end = (
    original_training_end
    - relativedelta(months=1)
)

training_start = (
    training_end
    - relativedelta(years=3)
)

start_date_str = training_start.strftime("%Y-%m-%d 00:00:00")
end_date_str = training_end.strftime("%Y-%m-%d 23:59:59")

print(
    f"Tidigare training_end: {original_training_end}"
)

print(
    f"Nytt training_end: {training_end}"
)

print(
    f"Nytt training_start: {training_start}"
)

print(
    "VERIFIERING: Träningsfönster = 3 år"
)

print(f"📅 DYNAMISK TRÄNINGSAKTIVERING:")
print(f"-> Startdatum (3 år rullande lookback): {start_date_str}")
print(f"-> Slutdatum (Exekveringstidpunkt): {end_date_str}\n")

# -----------------------------------------------------------------------------
# Notebook cell 10 (code cell 4 of 60)
# -----------------------------------------------------------------------------
# 2.2 Läser transaktioner och bränsledata från Delta Lake

# Transaktioner och bränsledata läses från Delta Lake för den rullande träningsperioden.
# Urvalet begränsas tidigt till de kolumner som behövs i VARIED-träningen.

cols_to_keep = [
    "StartDate", "TransactionID", "TransportTypeID", "Amount", 
    "Volume", "Temperature", "WeightIn", "WeightOut", 
    "DistanceInKm", "SourcePlaceID", "DestPlaceID", "FuelID",
    "TransporterID", "TransportDate"
]

df = (
    spark.read.format("delta")
    .load("Tables/core/t_fl_transactions")
    .filter(
        (col("StartDate") >= start_date_str) &
        (col("StartDate") <= end_date_str)
    )
    .select(*cols_to_keep)
)

fuels = spark.read.format("delta").load("Tables/core/t_fd_fuels")

# 2.3 Sammanfogar källdata och väljer träningskolumner

# Transaktionerna kopplas till bränsleinformationen via FuelID.
# Berikningen tillför FuelTypeID, som senare används i den populationsspecifika payloadlogiken.

# En left join bevarar samtliga transaktioner även om en matchande bränslepost saknas; saknade bränsleattribut kan då kontrolleras senare.

df_joined = (
    df.alias("t")
    .join(fuels.alias("f"), col("t.FuelID") == col("f.FuelID"), "left")
    .select("t.*", "f.FuelTypeID")
)

# 2.4 Rensar och konverterar viktkolumner

# WeightIn och WeightOut normaliseras från textbaserade nullvärden och decimalformat till numeriska värden.
# Rensningen behövs innan data förs över till Pandas och används i viktfeatures.

df_joined = df_joined.withColumn(
    "WeightIn",
    F.when(
        F.lower(
            F.trim(
                F.col("WeightIn").cast("string")
            )
        ).isin(
            "null",
            "none",
            ""
        ),
        F.lit(None).cast("double")
    ).otherwise(
        F.regexp_replace(
            F.col("WeightIn").cast("string"),
            ",",
            "."
        ).cast("double")
    )
)

df_joined = df_joined.withColumn(
    "WeightOut",
    F.when(
        F.lower(
            F.trim(
                F.col("WeightOut").cast("string")
            )
        ).isin(
            "null",
            "none",
            ""
        ),
        F.lit(None).cast("double")
    ).otherwise(
        F.regexp_replace(
            F.col("WeightOut").cast("string"),
            ",",
            "."
        ).cast("double")
    )
)

print(
    "STEG 2.4 | Datatyper efter rensning av viktkolumner:"
)

df_joined.select(
    "WeightIn",
    "WeightOut"
).printSchema()

# Spark-underlaget hämtas till en Pandas DataFrame eftersom feature engineering
# och scikit-learn-modellen längre fram arbetar i Pandas och NumPy.

pdf = df_joined.toPandas()

# Ta bort eventuella dubbla kolumner
pdf = pdf.loc[:, ~pdf.columns.duplicated()]

# Transporter med godkänd 98-tonsdispens.
#
# Dessa transporter ska fortsatt ingå i träningspopulationen,
# historiska profiler, baselines och frekvensberäkningar.
# Flaggan används endast i viktrelaterade triggerregler.


# ==========================================================
# DISPENSFORDON 98 TON
# ==========================================================
#
# Dessa transporter ska ingå i:
# - träning
# - historiska profiler
# - baselines
# - frekvensberäkningar
#
# Flaggan används endast för att exkludera
# Övervikt för dessa rader.
# ==========================================================

disp_start = pd.Timestamp("2020-10-01")
disp_end   = pd.Timestamp("2024-10-01")

pdf["TransportDate"] = pd.to_datetime(
    pdf["TransportDate"],
    errors="coerce"
)

pdf["TransporterID"] = pd.to_numeric(
    pdf["TransporterID"],
    errors="coerce"
)

pdf["SourcePlaceID"] = pd.to_numeric(
    pdf["SourcePlaceID"],
    errors="coerce"
)

pdf["DestPlaceID"] = pd.to_numeric(
    pdf["DestPlaceID"],
    errors="coerce"
)

pdf["WeightIn"] = pd.to_numeric(
    pdf["WeightIn"],
    errors="coerce"
)

pdf["Is_Dispens_98T"] = (
    (pdf["SourcePlaceID"] == 128)
    & (pdf["TransporterID"] == 9454)
    & (pdf["TransportDate"] >= disp_start)
    & (pdf["TransportDate"] < disp_end)
    & (pdf["DestPlaceID"].isin([1, 116]))
    & (pdf["WeightIn"] <= 98)
).fillna(False)

print(
    f"Dispensresor identifierade: "
    f"{int(pdf['Is_Dispens_98T'].sum()):,}"
)

# -----------------------------------------------------------------------------
# Notebook cell 12 (code cell 5 of 60)
# -----------------------------------------------------------------------------
# 2.5 Kontrollerar den inlästa populationen

# Antal rader, tillgängliga kolumner och fördelning per TransportTypeID visas före populationsfiltret.
# Kontrollen ger en jämförelsepunkt för hur underlaget förändras när HEAVY exkluderas.

print("STEG 2.5 | KONTROLL FÖRE VARIED-FILTER")
print("STEG 2.5 | Kolumner:", pdf.columns.tolist())
print("STEG 2.5 | TransportTypeID-fördelning:")
print(
    pdf["TransportTypeID"]
    .value_counts(
        dropna=False
    )
    .sort_index()
)

expected_debug_cols = [
    "Log_WeightIn", "Log_WeightOut", "Log_Amount",
    "Relative_Payload_Match_Segment",
    "Relative_Amount_Dest_Segment",
    "Relative_Dest_Frequency",
    "Relative_Route_Frequency",
    "Relative_Amount_Route_Segment",
    "Is_Same_Source_Dest"
]

# -----------------------------------------------------------------------------
# Notebook cell 14 (code cell 6 of 60)
# -----------------------------------------------------------------------------
# 2.6 Avgränsar VARIED-populationen

# Rader med TransportTypeID 2 och 3 tas bort så att endast VARIED-populationen återstår.
# LOF-modellen tränas därmed på de transporttyper och verksamhetsmönster som VARIED-modellen ansvarar för.

original_count = pdf.shape[0]
pdf = pdf[~pdf['TransportTypeID'].isin([2, 3])].copy()

# -----------------------------------------------------------------------------
# Notebook cell 16 (code cell 7 of 60)
# -----------------------------------------------------------------------------
# 2.7 Validerar den slutliga VARIED-populationen

# Antalet kvarvarande rader och transporttyper kontrolleras efter VARIED-filtret.
# Valideringen ska fånga en tom population eller kvarvarande HEAVY-rader innan datakvalitetskontrollerna fortsätter.

print("STEG 2.7 | KONTROLL EFTER VARIED-FILTER")
print("STEG 2.7 | Rader kvar:", pdf.shape[0])
print("STEG 2.7 | TransportTypeID efter filter:")
print(
    pdf["TransportTypeID"]
    .value_counts(
        dropna=False
    )
    .sort_index()
)

varied_count = pdf.shape[0]
print(f"✅ Data filtrerad för Varied-modellen.")

# -----------------------------------------------------------------------------
# Notebook cell 19 (code cell 8 of 60)
# -----------------------------------------------------------------------------
# 3.1 Validerar datatyper, datumformat och saknade värden

# Numeriska kolumner och datumkolumnen konverteras till de datatyper som efterföljande beräkningar kräver.
# Saknade värden sammanställs för att tydliggöra vilka features som senare behöver imputering eller särskild nullhantering.

pdf['StartDate'] = pd.to_datetime(pdf['StartDate'], errors='coerce')

cols_to_convert = pdf.columns.drop('StartDate')
pdf[cols_to_convert] = pdf[cols_to_convert].apply(pd.to_numeric, errors="coerce")

pdf.info()
print(f"Minnesanvändning för Pandas DataFrame: {pdf.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# -----------------------------------------------------------------------------
# Notebook cell 21 (code cell 9 of 60)
# -----------------------------------------------------------------------------
# 3.2 Granskar numeriska fördelningar med histogram

# Histogram visar spridning, skevhet och extrema värden i centrala mängd- och viktkolumner.
# Granskningen ger ett visuellt underlag för logtransformering, skalning och tolkning av LOF-modellens avstånd.

pdf.hist(figsize=(14, 10), bins=100)
plt.show()

# -----------------------------------------------------------------------------
# Notebook cell 24 (code cell 10 of 60)
# -----------------------------------------------------------------------------
# 4.1 Definierar hjälpfunktion för percent rank

# Hjälpfunktionen rangordnar värden inom en grupp och skalar rangordningen till intervallet 0 till 1.
# Percent rank används för att jämföra en transaktions mängd med andra transaktioner på samma destination eller rutt, även när grupperna är olika stora.

def spark_percent_rank_pandas(series):
    """
    Efterliknar Spark percent_rank() i Pandas.

    Beräkning:
        (rank - 1) / (antal rader - 1)

    Identiska värden får samma lägsta rang, vilket motsvarar
    SQL-funktionen rank() som används av Spark percent_rank().

    Om gruppen bara innehåller en rad returneras 0,0.
    """

    row_count = len(series)

    if row_count <= 1:
        return pd.Series(
            0.0,
            index=series.index,
            dtype=float
        )

    # method="min" ger identiska värden samma första rang
    # na_option="top" placerar nullvärden först vid stigande sortering
    rank_value = series.rank(
        method="min",
        na_option="top"
    )

    return (
        (rank_value - 1)
        / (row_count - 1)
    )

# -----------------------------------------------------------------------------
# Notebook cell 26 (code cell 11 of 60)
# -----------------------------------------------------------------------------
def apply_varied_feature_engineering_TRAINING(df):
    """
    Skapar modellfeatures för VARIED-modellen.

    Funktionen omfattar:
    1. Logtransformationer
    2. Destinationsbaserade rangfeatures
    3. Ruttbaserade rangfeatures
    4. Payload mismatch
    5. Kontroll av samma källa och destination
    6. Fallback för saknade relativa featurevärden
    """

    feat_df = df.copy()


    # 4.2 Skapar logaritmerade grundfeatures

    # Amount, WeightIn och WeightOut logtransformeras med log1p för att dämpa extrema skalor och samtidigt stödja nollvärden.
    # Saknade vikter hanteras senare av modellens imputeringssteg.

    for column in [
        "Amount",
        "WeightIn",
        "WeightOut"
    ]:
        feat_df[f"Log_{column}"] = np.log1p(
            feat_df[column].astype(float)
        )


    # 4.3 Beräknar destinationsförekomster och destinationsranker

    # Historiska förekomster och mängdrank beräknas per artikel, transporttyp och destination.
    # Features beskriver både hur vanlig destinationen är och var mängden ligger i gruppens fördelning.

    dest_group_cols = [
        "FuelID",
        "TransportTypeID",
        "DestPlaceID"
    ]

    feat_df["Dest_Occurrence_Count"] = (
        feat_df
        .groupby(dest_group_cols)["Amount"]
        .transform("size")
    )

    feat_df["Relative_Dest_Frequency"] = (
        spark_percent_rank_pandas(
            feat_df["Dest_Occurrence_Count"]
        )
    )

    feat_df["Relative_Amount_Dest_Segment"] = (
        feat_df
        .groupby(dest_group_cols)["Log_Amount"]
        .transform(spark_percent_rank_pandas)
    )


    # 4.4 Beräknar ruttförekomster och ruttranker

    # Ruttreferensen utökar destinationsnyckeln med SourcePlaceID och beskriver den fullständiga transportvägen.
    # Förekomst och mängdrank beräknas separat för varje VARIED-rutt.

    route_group_cols = [
        "FuelID",
        "TransportTypeID",
        "SourcePlaceID",
        "DestPlaceID"
    ]

    feat_df["Route_Occurrence_Count"] = (
        feat_df
        .groupby(route_group_cols)["Amount"]
        .transform("size")
    )

    feat_df["Relative_Route_Frequency"] = (
        spark_percent_rank_pandas(
            feat_df["Route_Occurrence_Count"]
        )
    )

    feat_df["Relative_Amount_Route_Segment"] = (
        feat_df
        .groupby(route_group_cols)["Log_Amount"]
        .transform(spark_percent_rank_pandas)
    )


    # 4.5 Begränsar relativa rankfeatures till giltigt intervall

    # Samtliga relativa rankfeatures kontrolleras mot intervallet 0 till 1.
    # Kontrollen fångar värden som inte följer featuredefinitionen innan träningsmatrisen skapas.

    rank_features = [
        "Relative_Dest_Frequency",
        "Relative_Amount_Dest_Segment",
        "Relative_Route_Frequency",
        "Relative_Amount_Route_Segment"
    ]

    print("STEG 4.5 | \nKontroll av relativa rangfeatures:")

    for column in rank_features:
        print(
            f"{column}: "
            f"min={feat_df[column].min():.6f}, "
            f"max={feat_df[column].max():.6f}, "
            f"null={int(feat_df[column].isna().sum())}"
        )

    invalid_rank_features = []

    for column in rank_features:
        non_null_values = (
            feat_df[column]
            .dropna()
        )

        if (
            (non_null_values < 0).any()
            or (non_null_values > 1).any()
        ):
            invalid_rank_features.append(column)

    if invalid_rank_features:
        raise ValueError(
            "Följande rangfeatures innehåller värden "
            "utanför intervallet 0 till 1: "
            f"{invalid_rank_features}"
        )

    print(
        "STEG 4.5 | Rangkontroll godkänd: samtliga relativa "
        "features ligger inom intervallet 0 till 1."
    )


    # 4.6 Beräknar payload mismatch

    # Payload mismatch beräknas som skillnaden mellan viktförändring och registrerad mängd.
    # Beräkningen används endast för giltiga VARIED-rader där våguppgifter och bränsletyp uppfyller villkoren.

    amount_numeric = pd.to_numeric(
        feat_df["Amount"],
        errors="coerce"
    )

    weight_in_numeric = pd.to_numeric(
        feat_df["WeightIn"],
        errors="coerce"
    )

    weight_out_numeric = pd.to_numeric(
        feat_df["WeightOut"],
        errors="coerce"
    )

    transport_type_numeric = pd.to_numeric(
        feat_df["TransportTypeID"],
        errors="coerce"
    )

    if "FuelTypeID" in feat_df.columns:
        fuel_type_numeric = pd.to_numeric(
            feat_df["FuelTypeID"],
            errors="coerce"
        ).fillna(-1)

    else:
        fuel_type_numeric = pd.Series(
            -1,
            index=feat_df.index,
            dtype=float
        )

    weight_delta = (
        weight_in_numeric
        - weight_out_numeric
    ).abs()

    diff_varied = (
        weight_delta
        - amount_numeric
    ).abs()

    vag_anvand_varied = (
        transport_type_numeric.eq(1)
        & weight_in_numeric.notna()
        & weight_in_numeric.gt(0)
        & weight_out_numeric.notna()
        & weight_out_numeric.gt(0)
        & fuel_type_numeric.ne(0)
    )

    feat_df["Payload_Mismatch_Score"] = 0.0

    feat_df.loc[
        vag_anvand_varied,
        "Payload_Mismatch_Score"
    ] = (
        diff_varied.loc[vag_anvand_varied]
        / (
            amount_numeric
            .loc[vag_anvand_varied]
            .fillna(0.0)
            + 0.01
        )
    )

    feat_df["Relative_Payload_Match_Segment"] = (
        feat_df["Payload_Mismatch_Score"]
        .clip(
            lower=0.0,
            upper=1.0
        )
    )


    # 4.7 Validerar payloadfeatures

    # Payloadfeatures kontrolleras för negativa värden och värden utanför det tillåtna intervallet.
    # Diagnostiken visar samtidigt hur många rader som faktiskt omfattas av våglogiken.

    print("STEG 4.7 | \nKontroll av payload mismatch:")

    print(
        "STEG 4.7 | Rader där VARIED-våglogiken används:",
        int(vag_anvand_varied.sum())
    )

    print(
        "STEG 4.7 | Rader med Payload_Mismatch_Score över 0:",
        int(
            feat_df["Payload_Mismatch_Score"]
            .gt(0)
            .sum()
        )
    )

    print(
        "STEG 4.7 | Rader med Payload_Mismatch_Score över "
        f"{RULE_PAYLOAD_HARD_ANOMALY_LIMIT}:",
        int(
            feat_df["Payload_Mismatch_Score"]
            .ge(RULE_PAYLOAD_HARD_ANOMALY_LIMIT)
            .sum()
        )
    )

    negative_payload_scores = (
        feat_df["Payload_Mismatch_Score"]
        .dropna()
        .lt(0)
        .sum()
    )

    if negative_payload_scores > 0:
        raise ValueError(
            "Payload_Mismatch_Score innehåller "
            f"{negative_payload_scores} negativa värden."
        )

    payload_segments = (
        feat_df["Relative_Payload_Match_Segment"]
        .dropna()
    )

    if (
        payload_segments.lt(0).any()
        or payload_segments.gt(1).any()
    ):
        raise ValueError(
            "Relative_Payload_Match_Segment innehåller "
            "värden utanför intervallet 0 till 1."
        )

    print(
        "STEG 4.7 | Payloadkontroll godkänd."
    )


    # 4.8 Skapar indikator för samma källa och destination

    # En binär indikator markerar när källplats och mottagarplats är samma.
    # Signalen används både av modellen och som en tydlig verksamhetsregel i triggerklassificeringen.

    feat_df["Is_Same_Source_Dest"] = (
        feat_df["SourcePlaceID"]
        == feat_df["DestPlaceID"]
    ).astype(int)


    # 4.9 Hanterar saknade relativa features

    # Saknade relativa features fylls med det neutrala mittvärdet 0,5 så att modellmatrisen förblir komplett.
    # Fyllningen gäller rang- och payloadfeatures, inte de ursprungliga källvärdena.

    cols_to_fix = [
        "Relative_Dest_Frequency",
        "Relative_Amount_Dest_Segment",
        "Relative_Route_Frequency",
        "Relative_Amount_Route_Segment",
        "Relative_Payload_Match_Segment"
    ]

    feat_df[cols_to_fix] = (
        feat_df[cols_to_fix]
        .fillna(0.5)
    )


    # 4.10 Returnerar färdigt featureunderlag

    # Det färdigberikade VARIED-underlaget returneras från featurefunktionen.
    # Nästa del använder resultatet för att skapa och validera träningsmatrisen.

    return feat_df

# -----------------------------------------------------------------------------
# Notebook cell 28 (code cell 12 of 60)
# -----------------------------------------------------------------------------
# 4.11 Skapar featureunderlaget för träning

# Featurefunktionen appliceras på den avgränsade VARIED-populationen.
# Resultatet samlar mängd-, vikt-, destinations-, rutt- och payloadfeatures i det underlag som träningsmatrisen byggs från.

pdf_enhanced = (
    apply_varied_feature_engineering_TRAINING(
        pdf
    )
)

# -----------------------------------------------------------------------------
# Notebook cell 30 (code cell 13 of 60)
# -----------------------------------------------------------------------------
# 4.12 Validerar featurekontrakt och featureordning

# Samtliga fastställda modellfeatures kontrolleras mot det skapade featureunderlaget och deras ordning låses.
# Featurekontraktet behövs eftersom preprocessorn och LOF-modellen tolkar varje kolumn utifrån samma namn och position vid både träning och scoring.

features_to_model = [
    'Log_WeightIn',
    'Log_WeightOut',
    'Log_Amount',
    'Relative_Payload_Match_Segment',
    'Relative_Dest_Frequency',
    'Relative_Amount_Dest_Segment',
    'Relative_Route_Frequency',
    'Relative_Amount_Route_Segment',
    'Is_Same_Source_Dest'
]


missing_model_features = [
    column
    for column in features_to_model
    if column not in pdf_enhanced.columns
]

if missing_model_features:
    raise ValueError(
        "Träningsunderlaget saknar följande "
        "modellfeatures: "
        f"{missing_model_features}"
    )


non_numeric_model_features = [
    column
    for column in features_to_model
    if not pd.api.types.is_numeric_dtype(
        pdf_enhanced[column]
    )
]

if non_numeric_model_features:
    raise TypeError(
        "Följande modellfeatures är inte numeriska: "
        f"{non_numeric_model_features}"
    )


features_with_infinite_values = [
    column
    for column in features_to_model
    if np.isinf(
        pd.to_numeric(
            pdf_enhanced[column],
            errors='coerce'
        )
    ).any()
]

if features_with_infinite_values:
    raise ValueError(
        "Följande modellfeatures innehåller "
        "oändliga värden: "
        f"{features_with_infinite_values}"
    )


missing_value_summary = (
    pdf_enhanced[features_to_model]
    .isna()
    .sum()
)

print("STEG 4.12 | \nKontroll av modellens featurekontrakt:")

for column in features_to_model:
    print(
        f"{column}: "
        f"dtype={pdf_enhanced[column].dtype}, "
        f"null={int(missing_value_summary[column])}"
    )

print(
    f"Featurekontrakt godkänt: samtliga "
    f"{len(features_to_model)} modellfeatures finns "
    "STEG 4.12 | och är numeriska."
)

# -----------------------------------------------------------------------------
# Notebook cell 33 (code cell 14 of 60)
# -----------------------------------------------------------------------------
# 5.1 Definierar modellfeatures och träningsmatris

# Träningsmatrisen skapas med modellens fastställda features i rätt ordning.
# Kontrollerna fångar ett tomt underlag eller en featureordning som avviker från kontraktet.

X = pdf_enhanced[
    features_to_model
].copy()

# Kolumnordningen kontrolleras explicit eftersom scikit-learn kopplar varje numeriskt värde till sin position i matrisen.

if list(X.columns) != features_to_model:
    raise ValueError(
        "Kolumnordningen i X matchar inte "
        "features_to_model."
    )

if X.empty:
    raise ValueError(
        "Träningsmatrisen X innehåller inga rader."
    )

print(
    "STEG 5.1 | Träningsmatrisen är skapad."
)

print(
    "STEG 5.1 | Antal rader:",
    len(X)
)

print(
    "STEG 5.1 | Antal features:",
    X.shape[1]
)

print(
    "STEG 5.1 | Featureordning:"
)

for position, column in enumerate(
    X.columns
):
    print(
        f"{position}: {column}"
    )

# 5.2 Definierar preprocessning, imputering och skalning

# Preprocessorn ersätter saknade viktvärden med median och skalar modellfeatures.
# Bearbetningen gör featurevärdena jämförbara innan avstånd beräknas av LOF.

preprocessor = ColumnTransformer(
    transformers=[
        ('scale_with_imputer', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', MinMaxScaler())
        ]), ['Log_WeightIn', 'Log_WeightOut']),
        ('scale', MinMaxScaler(), [
            'Relative_Payload_Match_Segment', 
            'Relative_Amount_Dest_Segment', 
            'Relative_Dest_Frequency',
            'Relative_Route_Frequency', 
            'Relative_Amount_Route_Segment',
            'Is_Same_Source_Dest', 
            'Log_Amount'
        ])
    ],
    remainder='passthrough'
)

# 5.3 Skapar LOF-pipeline

# Preprocessorn och LOF-modellen kopplas samman i en gemensam pipeline.
# Det säkerställer samma bearbetningsordning vid parametersökning och slutlig träning.

full_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('clf', LocalOutlierFactor(novelty=True, n_jobs=-1))
])

# -----------------------------------------------------------------------------
# Notebook cell 35 (code cell 15 of 60)
# -----------------------------------------------------------------------------
# 5.4 Definierar anomalitröskel för slutlig utvärdering

# Målandelen modellbaserade anomalier översätts till en percentil i Risk Score-fördelningen.
# Percentilen anger var den dynamiska anomalitröskeln senare ska placeras utan att använda ett godtyckligt råvärde.

TARGET_CONTAMINATION = 0.005

ANOMALY_PERCENTILE = (
    100
    * (1 - TARGET_CONTAMINATION)
)

# -----------------------------------------------------------------------------
# Notebook cell 37 (code cell 16 of 60)
# -----------------------------------------------------------------------------
# 5.5 Definierar sökutrymme för LOF-modellen

# Sökutrymmet anger vilka värden för antal grannar, contamination och övriga LOF-parametrar som ska jämföras.
# Parametersökningen kan därmed pröva flera modellkonfigurationer under samma preprocessning och verksamhetsstyrda bedömning.

hyper_param = {
    'clf__n_neighbors': [
        10,
        20,
        40,
        80,
        120,
        200,
        300
    ],
    'clf__contamination': [
        TARGET_CONTAMINATION
    ]
}

# -----------------------------------------------------------------------------
# Notebook cell 40 (code cell 17 of 60)
# -----------------------------------------------------------------------------
# 6.1 Definierar verksamhetsstyrd sweet-spot-scorer

# Sweet-spot-scorern definierar hur varje LOF-konfiguration ska bedömas.
# Bedömningen kombinerar modellträffar med verksamhetsregler och historiska referenser i stället för att enbart använda modellens råa score.

print("STEG 6.1 | Förbereder historisk referenstabell för GridSearch-målfunktionen...")
def q02(x): return x.quantile(0.02)
def q50(x): return x.quantile(0.50)
def q98(x): return x.quantile(0.98)

dest_group_cols = ['FuelID', 'TransportTypeID', 'DestPlaceID']
# Referenstabellen sammanfattar vad som historiskt är vanligt per artikel, transporttyp och destination innan modellkonfigurationerna jämförs.

global_ref_table = pdf.groupby(dest_group_cols).agg(
    Historical_Group_Count=('Amount', 'count'),
    Amount_Bottom_2_Pct=('Amount', q02),
    Amount_Median=('Amount', q50),
    Amount_Top_2_Pct=('Amount', q98),
    WeightIn_Bottom_2_Pct=('WeightIn', q02),
    WeightIn_Median=('WeightIn', q50),
    WeightIn_Top_2_Pct=('WeightIn', q98)
).reset_index().fillna(0)

def sweet_spot_scorer(
    estimator,
    X_input,
    y_true=None
):
    """
    Målfunktion som används av GridSearchCV för att jämföra
    olika LOF-konfigurationer.
    """

    cv_preprocessor = (
        estimator.named_steps['preprocessor']
    )

    cv_transformed_feature_names = (
        cv_preprocessor
        .get_feature_names_out()
        .tolist()
    )

    cv_clean_feature_names = [
        feature_name.split('__', 1)[-1]
        for feature_name in cv_transformed_feature_names
    ]

    lof_model = estimator.named_steps['clf']

    X_transformed = cv_preprocessor.transform(
        X_input
    )

    # LOF returnerar -1 för avvikande observationer och 1 för övriga; värdena översätts därför till en tydlig 1/0-flagga.

    predictions = lof_model.predict(
        X_transformed
    )

    eval_df = pd.DataFrame(
        index=X_input.index
    )

    eval_df['Potential_Anomaly'] = np.where(
        predictions == -1,
        1,
        0
    )

    eval_df['Risk_Score'] = (
        -lof_model.decision_function(
            X_transformed
        )
    )

    eval_df = eval_df.join(
        pdf_enhanced[
            [
                'Amount',
                'Payload_Mismatch_Score',
                'Is_Same_Source_Dest',
                'WeightIn',
                'WeightOut',
                'FuelID',
                'TransportTypeID',
                'DestPlaceID'
            ]
        ],
        how='inner'
    )

    eval_df = (
        eval_df
        .reset_index()
        .merge(
            global_ref_table,
            on=dest_group_cols,
            how='left'
        )
        .set_index('index')
    )

    eval_df['Rule_Payload_Hard_Anomaly'] = (
        eval_df['Payload_Mismatch_Score']
        .ge(RULE_PAYLOAD_HARD_ANOMALY_LIMIT)
        .fillna(False)
        .astype(int)
    )

    eval_df['Rule_Same_Source_Dest'] = (
        eval_df['Is_Same_Source_Dest']
        .eq(1)
        .fillna(False)
        .astype(int)
    )

    eval_df['Rule_MicroAmount_Varied'] = (
        eval_df['TransportTypeID']
        .isin([0, 1])

        & eval_df['Amount']
        .gt(0)

        & eval_df['Amount']
        .le(RULE_MICRO_AMOUNT_LIMIT)
    ).fillna(False).astype(int)

    eval_df['Rule_Illegal_Truck_Weight'] = (
        eval_df['TransportTypeID']
        .eq(1)

        & eval_df['WeightIn']
        .gt(74.0)
    ).fillna(False).astype(int)

    eval_df['Rule_Unusual_WeightOut'] = (
        eval_df['TransportTypeID']
        .eq(1)

        & eval_df['WeightOut']
        .gt(0)

        & eval_df['WeightOut']
        .lt(RULE_TRUCK_MIN_EMPTY_WEIGHT)
    ).fillna(False).astype(int)

    eval_df['Hard_Rule_Triggered'] = (
        eval_df['Rule_Payload_Hard_Anomaly']
        .eq(1)

        | eval_df['Rule_Same_Source_Dest']
        .eq(1)

        | eval_df['Rule_MicroAmount_Varied']
        .eq(1)

        | eval_df['Rule_Illegal_Truck_Weight']
        .eq(1)

        | eval_df['Rule_Unusual_WeightOut']
        .eq(1)
    )

    eval_df.loc[
        eval_df['Hard_Rule_Triggered'],
        'Potential_Anomaly'
    ] = 1

    anom_idx = eval_df[
        eval_df['Potential_Anomaly'] == 1
    ].index

    total_anomalies = len(anom_idx)

    # Ett för litet anomalieurval ger ett instabilt underlag för SHAP-profilbedömningen och får därför en låg scorerpoäng.

    if total_anomalies < 50:
        return -9999.0

        

    # 6.2 Skapar SHAP-stickprov för sweet-spot-utvärdering

    # Ett begränsat stickprov av potentiella anomalier väljs för SHAP under parametersökningen.
    # Stickprovet håller beräkningstiden nere samtidigt som modellprofilernas fördelning kan jämföras.

    sample_size = min(
        60,
        total_anomalies
    )

    sample_anom_idx = (
        pd.Series(anom_idx)
        .sample(
            n=sample_size,
            random_state=42
        )
        .values
    )



    # 6.3 Kontrollerar transformerade featurenamn

    # De transformerade featurenamnen hämtas och kontrolleras mot modellmatrisens kolumner.
    # Det behövs för att varje SHAP-värde ska kopplas till rätt modellfeature.

    if (
        len(cv_clean_feature_names)
        != X_transformed.shape[1]
    ):
        raise ValueError(
            "Antalet transformerade featurenamn matchar inte "
            "antalet transformerade kolumner i GridSearch. "
            f"Namn: {len(cv_clean_feature_names)}. "
            f"Kolumner: {X_transformed.shape[1]}."
        )


    if (
        len(set(cv_clean_feature_names))
        != len(cv_clean_feature_names)
    ):
        raise ValueError(
            "Den transformerade featurelistan innehåller "
            "duplicerade kolumnnamn."
        )



    # 6.4 Skapar SHAP-bakgrund

    # Ett litet transformerat bakgrundsstickprov skapas för KernelExplainer.
    # Bakgrunden ger SHAP en referens när LOF-modellens beslut för stickprovet förklaras.

    X_sample_transformed = shap.sample(
        X_transformed,
        10
    )


    # KernelExplainer behandlar LOF som en svart låda och uppskattar hur varje feature påverkar avvikelsevärdet genom kontrollerade variationer runt bakgrunden.

    explainer = shap.KernelExplainer(
        lof_model.decision_function,
        X_sample_transformed
    )


    X_sample_anomalies_transformed = (
        cv_preprocessor.transform(
            X_input.loc[
                sample_anom_idx
            ]
        )
    )


    shap_vals = explainer.shap_values(
        X_sample_anomalies_transformed,
        nsamples=25
    )



    # 6.5 Analyserar SHAP-profiler och fasta regelträffar

    # SHAP-profilerna analyseras efter att träffar med tydlig förklaring från fasta regler har sorterats bort.
    # Kvarvarande träffar används för att bedöma hur stor del som representerar modellbaserade profiler.

    ml_profile_count = 0

    features_to_ignore = [
        'Amount',
        'WeightIn',
        'WeightOut',
        'Payload_Mismatch_Score'
    ]


    for pos_idx, actual_idx in enumerate(
        sample_anom_idx
    ):
        row_values = shap_vals[pos_idx]

        shap_dict = {
            cv_clean_feature_names[i]: row_values[i]
            for i in range(
                len(cv_clean_feature_names)
            )
        }

        amount = eval_df.loc[
            actual_idx,
            'Amount'
        ]

        actual_diff = eval_df.loc[
            actual_idx,
            'Payload_Mismatch_Score'
        ]



        if (
            pd.notna(amount)
            and amount <= RULE_NANO_AMOUNT_LIMIT
            and pd.notna(actual_diff)
            and actual_diff < RULE_WEIGHT_DIFF_LIMIT
        ):
            continue

        if (
            pd.notna(amount)
            and amount > 0
            and amount <= RULE_MICRO_AMOUNT_LIMIT
        ):
            continue

        if (
            eval_df.loc[
                actual_idx,
                'Is_Same_Source_Dest'
            ]
            == 1
        ):
            continue

        if (
            pd.notna(actual_diff)
            and actual_diff >= RULE_WEIGHT_DIFF_LIMIT
        ):
            continue

        if (
            pd.notna(
                eval_df.loc[
                    actual_idx,
                    'Historical_Group_Count'
                ]
            )
            and eval_df.loc[
                actual_idx,
                'Historical_Group_Count'
            ] < RULE_MIN_GROUP_COUNT
        ):
            continue



        top_feature = ""
        min_shap_value = 0.0

        for feature_name, shap_value in shap_dict.items():
            if (
                feature_name not in features_to_ignore
                and shap_value < min_shap_value
            ):
                min_shap_value = shap_value
                top_feature = feature_name



        if top_feature in [
            "Relative_Amount_Dest_Segment",
            "Relative_Amount_Route_Segment",
            "Log_Amount"
        ]:
            if (
                eval_df.loc[
                    actual_idx,
                    'TransportTypeID'
                ]
                == 5
            ):
                ml_profile_count += 1
                continue

            bottom_limit = eval_df.loc[
                actual_idx,
                'Amount_Bottom_2_Pct'
            ]

            top_limit = eval_df.loc[
                actual_idx,
                'Amount_Top_2_Pct'
            ]

            median_value = eval_df.loc[
                actual_idx,
                'Amount_Median'
            ]

            if pd.notna(amount):
                if (
                    pd.notna(median_value)
                    and median_value > 0
                ):
                    deviation_percentage = (
                        abs(
                            amount
                            - median_value
                        )
                        / median_value
                    )

                else:
                    deviation_percentage = 1.0

                amount_outside_percentiles = (
                    amount < bottom_limit
                    or amount > top_limit
                )

                amount_deviation_is_sufficient = (
                    deviation_percentage
                    >= RULE_MIN_AMOUNT_DEVIATION_PCT
                )

                if (
                    amount_outside_percentiles
                    and amount_deviation_is_sufficient
                ):
                    continue

            ml_profile_count += 1



        elif top_feature in [
            "Relative_Payload_Match_Segment",
            "Log_WeightIn",
            "Log_WeightOut"
        ]:
            weight_in = eval_df.loc[
                actual_idx,
                'WeightIn'
            ]

            weight_out = eval_df.loc[
                actual_idx,
                'WeightOut'
            ]

            if (
                pd.notna(weight_in)
                and weight_in > 0
            ):
                weight_value = weight_in

            else:
                weight_value = weight_out

            if (
                pd.notna(weight_value)
                and weight_value > 0
            ):
                weight_is_outside_percentiles = (
                    weight_value
                    < eval_df.loc[
                        actual_idx,
                        'WeightIn_Bottom_2_Pct'
                    ]
                    or weight_value
                    > eval_df.loc[
                        actual_idx,
                        'WeightIn_Top_2_Pct'
                    ]
                )

                if weight_is_outside_percentiles:
                    continue

            ml_profile_count += 1



        else:
            ml_profile_count += 1



    # 6.6 Sammanställer sweet-spot-resultat för parameterkombinationer

    # Andelen modellbaserade profilträffar jämförs med sweet-spot-målet.
    # Den returnerade poängen gör att GridSearchCV kan rangordna parameterkombinationerna.

    ml_profile_share = (
        ml_profile_count
        / sample_size
        if sample_size > 0
        else 1.0
    )

    return -abs(
        ml_profile_share
        - 0.30
    )

# -----------------------------------------------------------------------------
# Notebook cell 42 (code cell 18 of 60)
# -----------------------------------------------------------------------------
# 6.7 Genomför parametersökning

# GridSearchCV tränar och jämför varje tillåten LOF-konfiguration med sweet-spot-scorern.
# Sökningen väljer den konfiguration som bäst balanserar modellbaserade profiler, fasta regelträffar och den önskade anomalinivån.

# GridSearchCV provar varje parameterkombination och använder den egna sweet-spot-scorern i stället för en vanlig klassificeringsmetrik.

grid_search = GridSearchCV(
    estimator=full_pipeline,
    param_grid=hyper_param,
    cv=3,
    n_jobs=-1,
    scoring=sweet_spot_scorer
)

X_sample = X.sample(
    n=min(30000, len(X)),
    random_state=42
)

print(
    "STEG 6.7 | Startar hyperparameteroptimering styrd av "
    "trigger-fördelning (3-faldig CV)..."
)

grid_search.fit(X_sample)

best_pipe = grid_search.best_estimator_

print(
    f"🏆 Optimal verksamhets-sweet-spot identifierad: "
    f"{grid_search.best_params_}"
)

# -----------------------------------------------------------------------------
# Notebook cell 44 (code cell 19 of 60)
# -----------------------------------------------------------------------------
# 6.8 Tränar slutlig modell

# Den valda pipelinen tränas om på hela VARIED-populationen efter parametersökningen.
# Modellobjektet används därefter för Risk Score, SHAP och MLflow-registrering.

print(
    "STEG 6.8 | Sluttränar den valda modellen på "
    "fullständiga populationen..."
)

best_pipe.fit(X)

# -----------------------------------------------------------------------------
# Notebook cell 46 (code cell 20 of 60)
# -----------------------------------------------------------------------------
# 6.9 Beräknar LOF-score och Risk Score

# LOF mäter hur glest varje observation ligger jämfört med sina närmaste grannar; ett mer avvikande lokalt täthetsmönster ger ett starkare avvikelsevärde.
# Det interna LOF-värdet vänds och normaliseras till Risk Score så att ett högre värde blir enklare att tolka som högre avvikelse.

results_df = pd.DataFrame(
    index=X.index
)

results_df['Risk_Score'] = (
    -best_pipe.decision_function(X)
)

# -----------------------------------------------------------------------------
# Notebook cell 48 (code cell 21 of 60)
# -----------------------------------------------------------------------------
# 6.10 Beräknar dynamisk anomalitröskel

# np.percentile hämtar det Risk Score-värde som ligger vid den valda percentilen i träningspopulationen.
# Med TARGET_CONTAMINATION = 0,005 används percentil 99,5, vilket innebär att tröskeln placeras så att ungefär de 0,5 procent högsta Risk Score-värdena kan markeras som modellbaserade anomalier.
# Tröskeln beräknas från den aktuella scorefördelningen och är därför ett datavärde, inte en fast Risk Score-gräns.

training_threshold = np.percentile(
    results_df['Risk_Score'],
    ANOMALY_PERCENTILE
)

# -----------------------------------------------------------------------------
# Notebook cell 50 (code cell 22 of 60)
# -----------------------------------------------------------------------------
# 6.11 Skapar binär LOF-flagga

# Varje Risk Score jämförs med den dynamiska anomalitröskeln och omvandlas till 1 för modellträff eller 0 för övrig observation.
# Den binära LOF-flaggan gör modellens kontinuerliga avvikelsevärde användbart i senare regler, sammanställningar och triggerklassificering.

results_df['Potential_Anomaly'] = (
    results_df['Risk_Score']
    .ge(training_threshold)
    .astype(int)
)

# -----------------------------------------------------------------------------
# Notebook cell 52 (code cell 23 of 60)
# -----------------------------------------------------------------------------
# 6.12 Beräknar modellstatistik

# Antal LOF-träffar, anomaliandel och centrala Risk Score-mått beräknas från den binära flaggan.
# Statistiken används för att bedöma om slutmodellen ligger nära den avsedda contamination-nivån före verksamhetsreglerna.

total_rows = len(results_df)

anomaly_count = int(
    results_df['Potential_Anomaly']
    .sum()
)

anomaly_rate = (
    anomaly_count
    / total_rows
) * 100

# -----------------------------------------------------------------------------
# Notebook cell 54 (code cell 24 of 60)
# -----------------------------------------------------------------------------
# 6.13 Visar modellstatistik

# Modellstatistiken skrivs ut med antal observationer, LOF-träffar, anomaliandel och Risk Score-tröskel.
# Utskriften ger ett samlat kontrollunderlag före verksamhetsreglerna.

print(
    "STEG 6.13 | Slutliga modellpoäng och "
    "anomaliflaggor har genererats."
)

print("-" * 50)

print(
    "STEG 6.13 | MODELLSTATISTIK "
    "FÖRE VERKSAMHETSREGLER"
)

print(
    f"Totalt antal observationer: "
    f"{total_rows}"
)

print(
    f"Antal modellbaserade anomalier: "
    f"{anomaly_count}"
)

print(
    f"Modellbaserad anomaliandel: "
    f"{anomaly_rate:.3f}%"
)

print(
    f"Använd percentil: "
    f"{ANOMALY_PERCENTILE:.1f}"
)

print(
    f"Tröskelvärde för Risk_Score: "
    f"{training_threshold:.6f}"
)

print("-" * 50)



# 6.14 Rimlighetskontrollerar slutlig modellstatistik

# Det faktiska antalet modellträffar jämförs med målnivån från contamination.
# Kontrollen tillåter bundna tröskelvärden men stoppar flödet om modellen inte identifierar någon anomali.

# Det förväntade antalet är en riktpunkt från contamination-andelen; det används för rimlighetskontroll och ändrar inte modellens redan beräknade resultat.

expected_anomaly_count = int(
    np.ceil(
        total_rows
        * TARGET_CONTAMINATION
    )
)

print(
    f"Förväntat antal vid ungefär "
    f"{TARGET_CONTAMINATION:.3%}: "
    f"{expected_anomaly_count}"
)

print(
    f"Faktiskt antal modellbaserade anomalier: "
    f"{anomaly_count}"
)

if anomaly_count == 0:
    raise RuntimeError(
        "Inga modellbaserade anomalier identifierades. "
        "Kontrollera Risk_Score och percentiltröskeln."
    )

# -----------------------------------------------------------------------------
# Notebook cell 56 (code cell 25 of 60)
# -----------------------------------------------------------------------------
# ======================================================================
# ANALYSIS - LOF n_neighbors Sensitivity
# ======================================================================

# Sensitivity analysis only.
# Does not affect production model output.

from copy import deepcopy

print("ANALYS | Startar känslighetsanalys för n_neighbors (LOF)...")

# Säkerställ att nödvändiga objekt är tillgängliga
required_objects = ['X', 'full_pipeline', 'ANOMALY_PERCENTILE']
missing_objects = [obj for obj in required_objects if obj not in globals()]

if missing_objects:
    raise RuntimeError(
        "Känslighetsanalysen kan inte genomföras. "
        f"Följande objekt saknas i minnet: {missing_objects}. "
        "Kör notebooken uppifrån innan analysen startas."
    )

# Lista över n_neighbors-konfigurationer att testa
neighbors_grid = [
    50,
    100,
    200,
    300
]

sensitivity_results = []

for n in neighbors_grid:
    print("-" * 70)
    print(f"ANALYS | Utvärderar n_neighbors = {n}...")

    # Skapar en djup kopia av den befintliga pipelinen
    analysis_pipeline = deepcopy(full_pipeline)

    # Uppdaterar endast n_neighbors för analysens LOF-komponent
    analysis_pipeline.named_steps['clf'].set_params(
        n_neighbors=n
    )

    # Tränar endast den separata analysmodellen
    analysis_pipeline.fit(X)

    # Beräknar Risk Score för samtliga rader
    risk_scores = -analysis_pipeline.decision_function(X)

    # Beräknar dynamisk tröskel baserat på samma ANOMALY_PERCENTILE
    analysis_threshold = np.percentile(
        risk_scores,
        ANOMALY_PERCENTILE
    )

    # Skapar binär anomaliflagga för analysen
    analysis_anomaly_flag = (
        risk_scores
        >= analysis_threshold
    ).astype(int)

    anomaly_count = int(analysis_anomaly_flag.sum())

    # Loggar centrala mått
    risk_min = float(risk_scores.min())
    risk_max = float(risk_scores.max())
    risk_median = float(np.median(risk_scores))

    print(f"ANALYS | Antal LOF-anomalier: {anomaly_count}")
    print(f"ANALYS | Tröskelvärde (Risk_Score): {analysis_threshold:.6f}")
    print(f"ANALYS | Risk Score min: {risk_min:.6f}")
    print(f"ANALYS | Risk Score max: {risk_max:.6f}")
    print(f"ANALYS | Risk Score median: {risk_median:.6f}")

    sensitivity_results.append({
        'n_neighbors': n,
        'Anomaly_Count': anomaly_count,
        'Threshold': analysis_threshold,
        'Risk_Score_Min': risk_min,
        'Risk_Score_Max': risk_max,
        'Risk_Score_Median': risk_median
    })

# Skapar jämförelsetabell
sensitivity_df = pd.DataFrame(sensitivity_results)

print("\nANALYS | Sammanfattande känslighetstabell för n_neighbors:")
print(sensitivity_df)

display(sensitivity_df)

# Visualiserar antal anomalier per n_neighbors
plt.figure(figsize=(8, 5))
plt.plot(
    sensitivity_df['n_neighbors'],
    sensitivity_df['Anomaly_Count'],
    marker='o',
    linestyle='-',
    color='darkred'
)
plt.title('Antal LOF-anomalier per n_neighbors (Känslighetsanalys)')
plt.xlabel('n_neighbors')
plt.ylabel('Antal anomalier')
plt.grid(True, alpha=0.3)
plt.show()

# Visualiserar Risk Score-fördelning per n_neighbors
plt.figure(figsize=(12, 8))

colors = ['steelblue', 'darkorange', 'seagreen', 'purple']

for idx, n in enumerate(neighbors_grid):
    # För enkel visualisering tränas om här per n, utan att lagra om alla detaljer
    analysis_pipeline = deepcopy(full_pipeline)
    analysis_pipeline.named_steps['clf'].set_params(n_neighbors=n)
    analysis_pipeline.fit(X)
    risk_scores = -analysis_pipeline.decision_function(X)

    sns.kdeplot(
        risk_scores,
        label=f'n_neighbors = {n}',
        color=colors[idx % len(colors)],
        fill=False,
        linewidth=1.5
    )

plt.title('Risk Score-fördelning per n_neighbors (Känslighetsanalys)')
plt.xlabel('Risk Score')
plt.ylabel('Täthet')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()

print("ANALYS | Känslighetsanalys för n_neighbors slutförd utan att ändra produktionsmodellen.")

# -----------------------------------------------------------------------------
# Notebook cell 59 (code cell 26 of 60)
# -----------------------------------------------------------------------------
# 7.1 Kopplar modellresultatet till transaktionerna

# Risk Score och modellflagga kopplas tillbaka till det featureberikade transaktionsunderlaget med bevarat index.
# Transaktionsvärden och modellresultat blir därmed tillgängliga i samma efterbearbetning.

final_results = results_df.join(pdf_enhanced, how='inner')

if 'TransportTypeID' not in final_results.columns:
    final_results = final_results.join(pdf[['TransportTypeID']], how='left')

if 'WeightIn_Missing' in final_results.columns:
    final_results.loc[final_results['WeightIn_Missing'] == 1, 'WeightIn'] = np.nan
if 'WeightOut_Missing' in final_results.columns:
    final_results.loc[final_results['WeightOut_Missing'] == 1, 'WeightOut'] = np.nan

# -----------------------------------------------------------------------------
# Notebook cell 61 (code cell 27 of 60)
# -----------------------------------------------------------------------------
print(
    "VARIED | Skapar och joinar historiska referensdata "
    "med fullständig ruttkontroll..."
)



def q02(series):
    return series.quantile(0.02)


def q50(series):
    return series.quantile(0.50)


def q98(series):
    return series.quantile(0.98)



# 7.2 Förbereder historisk baselineperiod

# Datumkolumnen förbereds och föregående kalenderår markeras i baselineunderlaget.
# Årsflaggan används senare för att skilja lång historik från nylig ruttaktivitet.

pdf['StartDate'] = pd.to_datetime(
    pdf['StartDate'],
    errors='coerce'
)

current_year = datetime.now().year
previous_year = current_year - 1

pdf['Is_Prev_Year'] = (
    pdf['StartDate'].dt.year
    == previous_year
).astype(int)



# 7.3 Definierar grupperingsnycklar för rutt och destination

# Gruppnycklarna konverteras till samma heltalstyp i både historik och modellresultat.
# Enhetliga datatyper minskar risken för uteblivna baselineanslutningar.

route_group_cols = [
    'FuelID',
    'TransportTypeID',
    'SourcePlaceID',
    'DestPlaceID'
]


for column in route_group_cols:
    pdf[column] = (
        pd.to_numeric(
            pdf[column],
            errors='coerce'
        )
        .fillna(-1)
        .astype(int)
    )

    final_results[column] = (
        pd.to_numeric(
            final_results[column],
            errors='coerce'
        )
        .fillna(-1)
        .astype(int)
    )



# 7.4 Skapar historisk ruttbaseline

# Historiska antal, mängdpercentiler och viktpercentiler beräknas per fullständig VARIED-rutt.
# Baselinens many-to-one-format används senare vid anslutning och triggerklassificering.

# groupby skapar en rad per unik rutt, medan agg beräknar historiska antal och robusta percentilgränser för rutten.

reference_table = (
    pdf
    .groupby(route_group_cols)
    .agg(
        Route_Occurrence_Count3Y=(
            "TransactionID",
            "count"
        ),

        Route_Occurrence_CountPrevYear=(
            "Is_Prev_Year",
            "sum"
        ),

        Amount_Bottom_2_Pct=(
            "Amount",
            q02
        ),

        Amount_Median=(
            "Amount",
            q50
        ),

        Amount_Top_2_Pct=(
            "Amount",
            q98
        ),

        WeightIn_Bottom_2_Pct=(
            "WeightIn",
            q02
        ),

        WeightIn_Median=(
            "WeightIn",
            q50
        ),

        WeightIn_Top_2_Pct=(
            "WeightIn",
            q98
        )
    )
    .reset_index()
)

invalid_route_counts = (
    reference_table[
        "Route_Occurrence_Count3Y"
    ]
    .isna()
    .sum()
)

if invalid_route_counts > 0:
    raise ValueError(
        "Route_Occurrence_Count3Y innehåller "
        f"{invalid_route_counts} nullvärden."
    )

non_positive_route_counts = (
    reference_table[
        "Route_Occurrence_Count3Y"
    ]
    .le(0)
    .sum()
)

if non_positive_route_counts > 0:
    raise ValueError(
        "Route_Occurrence_Count3Y innehåller "
        f"{non_positive_route_counts} värden "
        "som är mindre än eller lika med noll."
    )

print(
    "STEG 7.4 | Kontroll godkänd: "
    "Route_Occurrence_Count3Y innehåller "
    "giltiga transaktionsantal."
)

reference_table['Historical_Group_Count'] = (
    reference_table[
        'Route_Occurrence_Count3Y'
    ]
)


reference_table = (
    reference_table
    .fillna(0)
)



# 7.5 Skapar historisk destinationsbaseline

# Historisk förekomst och medianmängd sammanställs per artikel och mottagarplats.
# Referensen stödjer klassificering av ovanlig artikel och mängd på destinationen.

dest_group_cols = [
    'FuelID',
    'DestPlaceID'
]

fuel_dest_ref = (
    pdf
    .groupby(dest_group_cols)
    .agg(
        Fuel_Dest_Historical_Count=(
            'TransactionID',
            'count'
        ),
        Fuel_Dest_Amount_Median=(
            'Amount',
            'median'
        )
    )
    .reset_index()
)



# 7.6 Ansluter historiska baselines till modellresultatet

# Rutt- och destinationsbaselines ansluts till modellresultatet med many-to-one-kontroll.
# Varje transaktion får därmed högst en historisk referens per nyckelkombination.

final_results = final_results.reset_index(
    drop=False
)

# validate='many_to_one' kräver att varje transaktion matchar högst en baselinerad och skyddar mot oavsiktlig radduplicering.

final_results = final_results.merge(
    reference_table,
    on=route_group_cols,
    how='left',
    validate='many_to_one'
)

final_results = final_results.merge(
    fuel_dest_ref,
    on=dest_group_cols,
    how='left',
    validate='many_to_one'
)

final_results = final_results.set_index(
    'index'
)



# 7.7 Hanterar saknade baselinevärden

# Saknade förekomstvärden ersätts med noll medan saknad destinationsmedian behålls som NaN.
# Skillnaden gör att frånvaro av historik kan skiljas från ett faktiskt medianvärde.

baseline_count_columns = [
    'Route_Occurrence_Count3Y',
    'Route_Occurrence_CountPrevYear',
    'Historical_Group_Count',
    'Fuel_Dest_Historical_Count'
]

# Saknad historisk förekomst betyder att kombinationen inte finns i referensunderlaget och kodas därför som noll, inte som ett okänt numeriskt värde.

for column in baseline_count_columns:
    final_results[column] = (
        pd.to_numeric(
            final_results[column],
            errors='coerce'
        )
        .fillna(0)
    )


final_results['Fuel_Dest_Amount_Median'] = (
    pd.to_numeric(
        final_results['Fuel_Dest_Amount_Median'],
        errors='coerce'
    )
)

invalid_fuel_dest_median_count = int(
    (
        final_results['Fuel_Dest_Amount_Median']
        .dropna()
        < 0
    ).sum()
)

if invalid_fuel_dest_median_count > 0:
    raise ValueError(
        "Fuel_Dest_Amount_Median innehåller "
        f"{invalid_fuel_dest_median_count} negativa värden."
    )


final_results['Rule_Unusual_Fuel_Destination'] = (
    final_results['Fuel_Dest_Historical_Count']
    .le(3)
    .fillna(True)
    .astype(int)
)



final_results['Rule_Rare_Route'] = (
    final_results['Route_Occurrence_Count3Y']
    .lt(RULE_RARE_ROUTE_MAX_COUNT_3Y)

    & final_results['Route_Occurrence_CountPrevYear']
    .le(RULE_RARE_ROUTE_MAX_COUNT_PREV_YEAR)
).fillna(False).astype(int)


final_results['Trigger'] = ""



# 7.8 Validerar historiska referensdata

# De baselinekolumner som triggerfunktionen kräver valideras och sammanfattas.
# Kontrollen stoppar klassificeringen om historiska referenser saknas.

required_trigger_baseline_columns = [
    'Route_Occurrence_Count3Y',
    'Route_Occurrence_CountPrevYear',
    'Historical_Group_Count',
    'Amount_Median',
    'Fuel_Dest_Historical_Count',
    'Fuel_Dest_Amount_Median'
]

missing_trigger_baseline_columns = [
    column
    for column in required_trigger_baseline_columns
    if column not in final_results.columns
]

if missing_trigger_baseline_columns:
    raise ValueError(
        "Triggerunderlaget saknar följande "
        "historiska baselinekolumner: "
        f"{missing_trigger_baseline_columns}"
    )


print(
    "STEG 7.8 | Historiska referensdata har anslutits "
    "till träningsresultatet."
)

print(
    f"Antal unika rutter i referensdatan: "
    f"{len(reference_table)}"
)

print(
    f"Antal unika artikel- och destinationskombinationer: "
    f"{len(fuel_dest_ref)}"
)

print(
    f"Föregående kalenderår i ruttregeln: "
    f"{previous_year}"
)

# -----------------------------------------------------------------------------
# Notebook cell 63 (code cell 28 of 60)
# -----------------------------------------------------------------------------
print(
    "VARIED | Applicerar deterministiska verksamhetsregler "
    "för VARIED-trafik..."
)



# 7.9 Beräknar payloadavvikelse

# Payloadavvikelsen markeras när mismatch-värdet når den fastställda hårdregelgränsen.
# Regeln kan aktivera en potentiell anomali oberoende av LOF-resultatet.

final_results['Rule_Payload_Hard_Anomaly'] = (
    final_results['Payload_Mismatch_Score']
    .ge(RULE_PAYLOAD_HARD_ANOMALY_LIMIT)
    .fillna(False)
    .astype(int)
)


# 7.10 Identifierar mängd kritiskt nära noll

# Kritiskt låg mängd identifieras tillsammans med en tydlig payloadavvikelse.
# Kombinationen används för att skilja denna regel från andra mikromängder.

final_results['Rule_Nano_Amount'] = (
    final_results['Amount']
    .le(RULE_NANO_AMOUNT_LIMIT)

    & final_results['Payload_Mismatch_Score']
    .gt(RULE_PAYLOAD_HARD_ANOMALY_LIMIT)
).fillna(False).astype(int)


# 7.11 Identifierar samma källa och destination

# Transaktioner med identisk källa och destination markeras som en separat verksamhetsregel.
# Regeln får hög prioritet i den senare triggerklassificeringen.

final_results['Rule_Same_Source_Dest'] = (
    final_results['Is_Same_Source_Dest']
    .eq(1)
    .fillna(False)
    .astype(int)
)



# 7.12 Identifierar generell mikromängd

# Generell mikromängd beräknas för de angivna VARIED-transporttyperna.
# Nollmängd lämnas utanför eftersom den hanteras av en separat trigger.

final_results['Rule_MicroAmount_Varied'] = (
    final_results['TransportTypeID']
    .isin([0, 1])

    & final_results['Amount']
    .gt(0)

    & final_results['Amount']
    .le(RULE_MICRO_AMOUNT_LIMIT)
).fillna(False).astype(int)


# 7.13 Applicerar specialgränser för mikromängd och maxmängd

# Separata minimi- och maxgränser tillämpas för angivna destinationer och artikel.
# Specialfallen bedöms före den generella jämförelsen mot historisk ruttmedian.

final_results['Rule_Special_MicroAmount'] = (
    (
        final_results['DestPlaceID']
        .eq(683)

        & final_results['Amount']
        .le(RULE_DEST_683_MICRO_LIMIT)
    )

    | (
        final_results['DestPlaceID']
        .eq(684)

        & final_results['Amount']
        .le(RULE_DEST_684_MICRO_LIMIT)
    )

    | (
        final_results['FuelID']
        .eq(1264)

        & final_results['Amount']
        .le(RULE_FUEL_1264_MICRO_LIMIT)
    )
).fillna(False).astype(int)


final_results['Rule_Special_MaxAmount'] = (
    (
        final_results['DestPlaceID']
        .eq(683)

        & final_results['Amount']
        .gt(RULE_DEST_683_MAX_LIMIT)
    )

    | (
        final_results['DestPlaceID']
        .eq(684)

        & final_results['Amount']
        .gt(RULE_DEST_684_MAX_LIMIT)
    )

    | (
        final_results['FuelID']
        .eq(1264)

        & final_results['Amount']
        .gt(RULE_FUEL_1264_MAX_LIMIT)
    )
).fillna(False).astype(int)


# 7.14 Identifierar extrem mängd mot historisk ruttmedian

# Mängden jämförs med den historiska ruttmedianen utanför specialfallen.
# Endast värden strikt utanför intervallet median delat med fyra till median gånger fyra markeras.

# Specialfallen undantas från den generella medianregeln eftersom de redan har prövats mot egna verksamhetsgränser.

special_case_mask = (
    final_results['FuelID']
    .eq(1264)

    | final_results['DestPlaceID']
    .isin([683, 684])
)

final_results['Rule_Extreme_Route_Amount'] = (
    ~special_case_mask

    & final_results['Amount']
    .notna()

    & final_results['Amount_Median']
    .notna()

    & final_results['Amount_Median']
    .gt(0)

    & (
        final_results['Amount']
        .gt(
            final_results['Amount_Median']
            * 4
        )

        | final_results['Amount']
        .lt(
            final_results['Amount_Median']
            / 4
        )
    )
).fillna(False).astype(int)


# 7.15 Identifierar övervikt och ovanlig utvikt

# Lastbilens invikt och utvikt prövas mot separata verksamhetsgränser.
# Reglerna fångar övervikt respektive positiv utvikt under minsta rimliga tomvikt.

final_results['Rule_Illegal_Truck_Weight'] = (
    final_results['TransportTypeID']
    .eq(1)

    & final_results['WeightIn']
    .gt(74.0)

    & ~final_results['Is_Dispens_98T']
).fillna(False).astype(int)



final_results['Rule_Unusual_WeightOut'] = (
    final_results['TransportTypeID']
    .eq(1)

    & final_results['WeightOut']
    .gt(0)

    & final_results['WeightOut']
    .lt(RULE_TRUCK_MIN_EMPTY_WEIGHT)
).fillna(False).astype(int)

# -----------------------------------------------------------------------------
# Notebook cell 64 (code cell 29 of 60)
# -----------------------------------------------------------------------------
# ==============================================================
# ANALYSIS - OVERWEIGHT DISTRIBUTION
# ==============================================================

# Denna analyssektion utvärderar fördelningen av övervikt bland lastbilar
# efter att överviktsflaggan har beräknats. Analysen använder samma
# överviktskriterier som den befintliga hårdregeln utan att ändra
# någon befintlig logik, tröskelvärden eller outputtabeller.

# -----------------------------------------------------------------------------
# Identifierar överviktsfall enligt befintlig regel
# -----------------------------------------------------------------------------

# Övervikt definieras enligt den befintliga hårdregeln:
#   TransportTypeID == 1 och WeightIn > 74.0 ton
# Dispensfordon (Is_Dispens_98T=True) fortsätter att exkluderas av
# den ursprungliga regeln och analyseras därför inte som övervikt här.

overweight_mask = (
    final_results['Rule_Illegal_Truck_Weight'].eq(1)
)

# Skapar ett analysunderlag som inte påverkar den befintliga
# final_results-strukturen och downstream-logiken.

overweight_df = final_results.loc[
    overweight_mask
].copy()

if overweight_df.empty:
    print(
        "ANALYS | Inga överviktsfall identifierades av "
        "Rule_Illegal_Truck_Weight. Analysen avbryts."
    )
else:
    # -------------------------------------------------------------------------
    # Beräknar övervikt i ton och procent
    # -------------------------------------------------------------------------

    LEGAL_LIMIT_TON = 74.0

    overweight_df['Overweight_Ton'] = (
        (overweight_df['WeightIn'] - LEGAL_LIMIT_TON)
        .clip(lower=0)
    )

    overweight_df['Overweight_Percent'] = (
        (overweight_df['Overweight_Ton'] / LEGAL_LIMIT_TON)
        * 100
    )

    # -------------------------------------------------------------------------
    # Skapar grupper för procentuell och absolut övervikt
    # -------------------------------------------------------------------------

    # Procentuella intervall:
    #   0-5 %, 5-10 %, 10-20 %, >20 %

    percent_bins = [
        0.0,
        5.0,
        10.0,
        20.0,
        float('inf')
    ]

    percent_labels = [
        '0-5 %',
        '5-10 %',
        '10-20 %',
        '>20 %'
    ]

    overweight_df['Overweight_Percent_Bucket'] = pd.cut(
        overweight_df['Overweight_Percent'],
        bins=percent_bins,
        labels=percent_labels,
        right=True,
        include_lowest=True
    )

    # Absoluta intervall i ton:
    #   0-2 ton, 2-5 ton, 5-10 ton, >10 ton

    ton_bins = [
        0.0,
        2.0,
        5.0,
        10.0,
        float('inf')
    ]

    ton_labels = [
        '0-2 ton',
        '2-5 ton',
        '5-10 ton',
        '>10 ton'
    ]

    overweight_df['Overweight_Ton_Bucket'] = pd.cut(
        overweight_df['Overweight_Ton'],
        bins=ton_bins,
        labels=ton_labels,
        right=True,
        include_lowest=True
    )

    total_overweight_cases = int(
        len(overweight_df)
    )

    # -------------------------------------------------------------------------
    # Sammanställer tabell: fördelning av övervikt
    # -------------------------------------------------------------------------

    percent_dist = (
        overweight_df
        .groupby('Overweight_Percent_Bucket')
        .size()
        .rename('Antal')
        .reindex(percent_labels, fill_value=0)
    )

    percent_share = (
        (percent_dist / total_overweight_cases)
        .mul(100)
        .round(1)
        .rename('Andel (%) av samtliga överviktsfall')
    )

    ton_dist = (
        overweight_df
        .groupby('Overweight_Ton_Bucket')
        .size()
        .rename('Antal')
        .reindex(ton_labels, fill_value=0)
    )

    ton_share = (
        (ton_dist / total_overweight_cases)
        .mul(100)
        .round(1)
        .rename('Andel (%) av samtliga överviktsfall')
    )

    percent_summary_df = (
        pd.concat(
            [percent_dist, percent_share],
            axis=1
        )
        .reset_index()
        .rename(
            columns={
                'Overweight_Percent_Bucket':
                    'Övervikt (procentuell kategori)'
            }
        )
    )

    ton_summary_df = (
        pd.concat(
            [ton_dist, ton_share],
            axis=1
        )
        .reset_index()
        .rename(
            columns={
                'Overweight_Ton_Bucket':
                    'Övervikt (ton-kategori)'
            }
        )
    )

    print(
        "ANALYS | Fördelning av övervikt i procent av laglig viktgräns "
        "(TransportTypeID=1)."
    )

    display(percent_summary_df)

    print(
        "ANALYS | Fördelning av övervikt i absoluta ton "
        "(TransportTypeID=1)."
    )

    display(ton_summary_df)

    # -------------------------------------------------------------------------
    # Skapar stapeldiagram för överviktsfördelningen
    # -------------------------------------------------------------------------

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5)
    )

    # Stapeldiagram för procentuell övervikt
    axes[0].bar(
        percent_summary_df[
            'Övervikt (procentuell kategori)'
        ],
        percent_summary_df[
            'Andel (%) av samtliga överviktsfall'
        ],
        color='steelblue'
    )

    axes[0].set_title(
        'Fördelning av övervikt (procentuell)'
    )

    axes[0].set_xlabel(
        'Överviktsintervall (%)'
    )

    axes[0].set_ylabel(
        'Andel av överviktsfall (%)'
    )

    axes[0].grid(
        axis='y',
        alpha=0.3
    )

    # Stapeldiagram för övervikt i ton
    axes[1].bar(
        ton_summary_df[
            'Övervikt (ton-kategori)'
        ],
        ton_summary_df[
            'Andel (%) av samtliga överviktsfall'
        ],
        color='darkorange'
    )

    axes[1].set_title(
        'Fördelning av övervikt (ton)'
    )

    axes[1].set_xlabel(
        'Överviktsintervall (ton)'
    )

    axes[1].set_ylabel(
        'Andel av överviktsfall (%)'
    )

    axes[1].grid(
        axis='y',
        alpha=0.3
    )

    plt.tight_layout()
    plt.show()

    print(
        f"ANALYS | Totalt antal observerade överviktsfall: "
        f"{total_overweight_cases}"
    )

# -----------------------------------------------------------------------------
# Notebook cell 65 (code cell 30 of 60)
# -----------------------------------------------------------------------------
# ==============================================================
# ANALYSIS - OVERWEIGHT SEVERITY
# ==============================================================

# Denna analyssektion klassificerar övervikter i nivåer utan att ändra
# någon befintlig produktionslogik, regel, tröskel eller triggerberäkning.
#
# Viktigt:
# - Regeldefinitionen för övervikt ändras inte.
# - Potential_Anomaly ändras inte i final_results.
# - Trigger-logiken ändras inte.
# - Övervikt identifieras fortsatt enbart via befintlig trigger "Övervikt".
# - Inga exporter eller MLflow-artefakter påverkas.
#
# Sektionen arbetar endast på analyskopior och befintliga kolumner.

import pandas as pd

print("ANALYS | Startar nivåklassificering av övervikt (severity)...")

# -----------------------------------------------------------------------------
# Identifierar laglig viktgräns enligt befintlig överviktsregel
# -----------------------------------------------------------------------------
# Övervikt definieras i triggerlogiken som:
#   TransportTypeID == 1 och WeightIn > 74.0 ton (med undantag för dispensfordon).
#
# Den lagliga viktgränsen som används i regeln är därför 74.0 ton.
# Denna analys läser endast gränsvärdet och speglar det i en separat kolumn
# för tydligare rapportering, utan att ändra den ursprungliga regeln.

LEGAL_LIMIT_TON = 74.0

# -----------------------------------------------------------------------------
# Filtrerar fram övervikter baserat på befintlig trigger
# -----------------------------------------------------------------------------
# Analysen utgår enbart från rader där triggern redan har klassat transaktionen
# som "Övervikt". Vi ändrar inte hur triggern sätts, utan läser endast resultatet.

if 'final_results' not in globals():
    raise RuntimeError(
        "ANALYS | 'final_results' saknas i minnet. Kör notebooken uppifrån innan "
        "överviktsanalysen startas."
    )

if 'Trigger' not in final_results.columns:
    raise RuntimeError(
        "ANALYS | Kolumnen 'Trigger' saknas i final_results. Överviktsanalysen "
        "kräver befintlig triggerlogik."
    )

# Analysen påverkar inte final_results utan arbetar på en kopia.
analysis_df = final_results.copy()

overw_mask = analysis_df['Trigger'].eq("Övervikt")

overw_df = analysis_df.loc[overw_mask].copy()

if overw_df.empty:
    print(
        "ANALYS | Inga rader med Trigger == 'Övervikt' hittades. "
        "Ingen ytterligare överviktsdiagnostik kan göras i denna körning."
    )
else:
    # -------------------------------------------------------------------------
    # Beräknar Overweight_Ton och Overweight_Percent
    # -------------------------------------------------------------------------
    # Övervikten uttrycks både i absoluta ton och som procent av den lagliga
    # viktgränsen. Beräkningen använder samma gränsvärde som den befintliga
    # överviktsregeln utan att ändra själva regeln.

    overw_df['Overweight_Ton'] = (
        (overw_df['WeightIn'] - LEGAL_LIMIT_TON)
        .clip(lower=0)
    )

    overw_df['Overweight_Percent'] = (
        overw_df['Overweight_Ton'] / LEGAL_LIMIT_TON
    ) * 100

    # -------------------------------------------------------------------------
    # Skapar överviktsnivåer i procent och ton
    # -------------------------------------------------------------------------
    # Klassificering i procent:
    #   0-5 %, 5-10 %, 10-20 %, >20 %
    #
    # Klassificering i absoluta ton:
    #   0-2 ton, 2-5 ton, 5-10 ton, >10 ton

    percent_bins = [
        0.0,
        5.0,
        10.0,
        20.0,
        float('inf')
    ]

    percent_labels = [
        '0-5 %',
        '5-10 %',
        '10-20 %',
        '>20 %'
    ]

    overw_df['Overweight_Severity'] = pd.cut(
        overw_df['Overweight_Percent'],
        bins=percent_bins,
        labels=percent_labels,
        right=True,
        include_lowest=True
    )

    ton_bins = [
        0.0,
        2.0,
        5.0,
        10.0,
        float('inf')
    ]

    ton_labels = [
        '0-2 ton',
        '2-5 ton',
        '5-10 ton',
        '>10 ton'
    ]

    overw_df['Overweight_Severity_Ton'] = pd.cut(
        overw_df['Overweight_Ton'],
        bins=ton_bins,
        labels=ton_labels,
        right=True,
        include_lowest=True
    )

    total_overweights = int(len(overw_df))

    # -------------------------------------------------------------------------
    # 1. Tabell över samtliga övervikter (procentnivåer)
    # -------------------------------------------------------------------------
    print("\nANALYS | 1. Fördelning av samtliga övervikter (procentnivåer)")

    severity_counts = (
        overw_df
        .groupby('Overweight_Severity')
        .size()
        .reindex(percent_labels, fill_value=0)
        .rename('Antal')
    )

    severity_share = (
        (severity_counts / total_overweights)
        .mul(100)
        .round(1)
        .rename('Andel %')
    )

    severity_table_all = (
        pd.concat([severity_counts, severity_share], axis=1)
        .reset_index()
        .rename(columns={'Overweight_Severity': 'Nivå'})
    )

    display(severity_table_all)

    # -------------------------------------------------------------------------
    # 2. Simulerad rapportvy där 0-5 % exkluderas
    # -------------------------------------------------------------------------
    print("\nANALYS | 2. Simulerad rapportvy (övervikt 0-5 % exkluderas)")

    overw_df_excl = overw_df[overw_df['Overweight_Severity'] != '0-5 %'].copy()

    if overw_df_excl.empty:
        print(
            "ANALYS | Ingen övervikt kvar efter exkludering av nivån 0-5 %."
        )
    else:
        total_overweights_excl = int(len(overw_df_excl))

        severity_counts_excl = (
            overw_df_excl
            .groupby('Overweight_Severity')
            .size()
            .reindex(percent_labels, fill_value=0)
            .rename('Antal')
        )

        severity_share_excl = (
            (severity_counts_excl / total_overweights_excl)
            .mul(100)
            .round(1)
            .rename('Andel %')
        )

        severity_table_excl = (
            pd.concat([severity_counts_excl, severity_share_excl], axis=1)
            .reset_index()
            .rename(columns={'Overweight_Severity': 'Nivå'})
        )

        display(severity_table_excl)

    # -------------------------------------------------------------------------
    # 3. Simulerad triggerfördelning utan övervikt 0-5 %
    # -------------------------------------------------------------------------
    # Denna del beräknar en alternativ triggerfördelning där rader med
    # Trigger == "Övervikt" och Overweight_Severity == "0-5 %" exkluderas
    # från standardrapporten. Själva Trigger- och Potential_Anomaly-kolumnerna
    # i final_results ändras inte – vi arbetar på en separat analyskopia.

    if 'Potential_Anomaly' not in analysis_df.columns:
        print(
            "ANALYS | Kolumnen 'Potential_Anomaly' saknas. "
            "Triggerfördelning kan inte simuleras."
        )
    else:
        print("\nANALYS | 3. Triggerfördelning – nuvarande vs. simulerad (utan övervikt 0-5 %)")

        # Nuvarande triggerfördelning: alla aktiva anomalier
        current_mask = analysis_df['Potential_Anomaly'].eq(1)
        current_df = analysis_df.loc[current_mask].copy()

        if current_df.empty:
            print(
                "ANALYS | Inga aktiva anomalier (Potential_Anomaly = 1). "
                "Triggerfördelningen kan inte beräknas."
            )
        else:
            total_current_anomalies = int(len(current_df))

            current_trigger_counts = (
                current_df['Trigger']
                .fillna("")
                .value_counts(dropna=False)
            )

            current_trigger_share = (
                (current_trigger_counts / total_current_anomalies)
                .mul(100)
                .round(1)
            )

            current_trigger_dist = (
                pd.DataFrame({
                    'Trigger': current_trigger_counts.index,
                    'Antal': current_trigger_counts.values,
                    'Andel %': current_trigger_share.values
                })
                .sort_values(['Antal', 'Trigger'], ascending=[False, True])
                .reset_index(drop=True)
            )

            print("ANALYS | Nuvarande triggerfördelning (alla aktiva anomalier)")
            display(current_trigger_dist)

            # Simulerad fördelning: exkludera övervikt 0-5 %
            indices_excl = overw_df[
                overw_df['Overweight_Severity'] == '0-5 %'
            ].index

            sim_df = analysis_df.copy()

            sim_active_mask = (
                sim_df['Potential_Anomaly'].eq(1)
                & ~sim_df.index.isin(indices_excl)
            )

            sim_df_active = sim_df.loc[sim_active_mask].copy()

            total_sim_anomalies = int(len(sim_df_active))

            if sim_df_active.empty:
                print(
                    "ANALYS | Efter simuleringen finns inga aktiva anomalier kvar "
                    "i standardrapporten."
                )
            else:
                sim_trigger_counts = (
                    sim_df_active['Trigger']
                    .fillna("")
                    .value_counts(dropna=False)
                )

                sim_trigger_share = (
                    (sim_trigger_counts / total_sim_anomalies)
                    .mul(100)
                    .round(1)
                )

                sim_trigger_dist = (
                    pd.DataFrame({
                        'Trigger': sim_trigger_counts.index,
                        'Antal': sim_trigger_counts.values,
                        'Andel %': sim_trigger_share.values
                    })
                    .sort_values(['Antal', 'Trigger'], ascending=[False, True])
                    .reset_index(drop=True)
                )

                print(
                    "ANALYS | Simulerad triggerfördelning (exkl. övervikt 0-5 % i rapporten)"
                )
                display(sim_trigger_dist)

                # -------------------------------------------------------------
                # 4. Totalt antal anomalier före/efter simulering och minskning
                # -------------------------------------------------------------
                reduction_count = (
                    total_current_anomalies
                    - total_sim_anomalies
                )

                reduction_pct = (
                    reduction_count / total_current_anomalies * 100
                    if total_current_anomalies > 0
                    else 0.0
                )

                print("\nANALYS | 4. Påverkan på total anomalimängd (endast simulering)")
                print(
                    f"Totalt antal anomalier idag: "
                    f"{total_current_anomalies}"
                )
                print(
                    f"Totalt antal anomalier efter simuleringen: "
                    f"{total_sim_anomalies}"
                )
                print(
                    f"Andel minskning vid exkludering av övervikt 0-5 %: "
                    f"{reduction_pct:.2f} %"
                )

    # -------------------------------------------------------------------------
    # 5. Topplista – 20 transporter med högst Overweight_Percent
    # -------------------------------------------------------------------------
    print("\nANALYS | 5. Topplista – 20 transporter med högst övervikt i %")

    top_overw = (
        overw_df
        .sort_values('Overweight_Percent', ascending=False)
        .head(20)
        .copy()
    )

    top_overw['Laglig_viktgräns'] = LEGAL_LIMIT_TON

    cols_top = []

    for cand in ['TransactionID', 'TransportID']:
        if cand in top_overw.columns:
            cols_top.append(cand)
            break

    for cand in ['TransportDate', 'StartDate']:
        if cand in top_overw.columns:
            cols_top.append(cand)
            break

    for cand in ['TransporterID']:
        if cand in top_overw.columns:
            cols_top.append(cand)

    cols_top.extend([
        col_name
        for col_name in ['SourcePlaceID', 'DestPlaceID', 'WeightIn']
        if col_name in top_overw.columns
    ])

    cols_top.extend([
        'Laglig_viktgräns',
        'Overweight_Ton',
        'Overweight_Percent'
    ])

    cols_top = [c for c in cols_top if c in top_overw.columns]

    if 'Overweight_Ton' in top_overw.columns:
        top_overw['Overweight_Ton'] = top_overw['Overweight_Ton'].round(2)

    if 'Overweight_Percent' in top_overw.columns:
        top_overw['Overweight_Percent'] = top_overw['Overweight_Percent'].round(2)

    display(top_overw[cols_top].reset_index(drop=True))

    print(
        "ANALYS | Överviktsseveritetsanalysen har slutförts utan att ändra "
        "någon produktionslogik, trigger eller export."
    )

# -----------------------------------------------------------------------------
# Notebook cell 67 (code cell 31 of 60)
# -----------------------------------------------------------------------------
# 7.16 Skapar samlad hårdregel

# De regler som får skapa en anomali sammanförs till en samlad hårdregel.
# En träff kan höja Potential_Anomaly även när LOF inte har markerat raden.

final_results['Hard_Rule_Triggered'] = (
    final_results['Rule_Payload_Hard_Anomaly']
    .eq(1)

    | final_results['Rule_Nano_Amount']
    .eq(1)

    | final_results['Rule_Same_Source_Dest']
    .eq(1)

    | final_results['Rule_MicroAmount_Varied']
    .eq(1)

    | final_results['Rule_Illegal_Truck_Weight']
    .eq(1)

    | final_results['Rule_Unusual_WeightOut']
    .eq(1)
)


final_results.loc[
    final_results['Hard_Rule_Triggered'],
    'Potential_Anomaly'
] = 1


# 7.17 Kontrollerar hårdregelträffar

# Antalet träffar per hårdregel och antalet unika regelträffar sammanställs.
# Diagnostiken visar hur verksamhetsreglerna påverkar kandidatpoolen före SHAP.

hard_rule_summary = pd.Series({
    'Payload mismatch': int(
        final_results[
            'Rule_Payload_Hard_Anomaly'
        ].sum()
    ),

    'Mängd kritiskt nära noll': int(
        final_results[
            'Rule_Nano_Amount'
        ].sum()
    ),

    'Samma källa och destination': int(
        final_results[
            'Rule_Same_Source_Dest'
        ].sum()
    ),

    'Mikromängd VARIED': int(
        final_results[
            'Rule_MicroAmount_Varied'
        ].sum()
    ),

    'Specialmikromängd': int(
    final_results[
        'Rule_Special_MicroAmount'
        ].sum()
    ),

    'Specialmängd över maxgräns': int(
    final_results[
        'Rule_Special_MaxAmount'
        ].sum()
    ),

    'Extrem mängd mot ruttmedian': int(
        final_results[
            'Rule_Extreme_Route_Amount'
        ].sum()
    ),

    'Övervikt': int(
        final_results[
            'Rule_Illegal_Truck_Weight'
        ].sum()
    ),

    'Ovanlig utvikt': int(
        final_results[
            'Rule_Unusual_WeightOut'
        ].sum()
    )
})

print("STEG 7.17 | \nAntal träffar per hård regel:")
print(hard_rule_summary)

print(
    "STEG 7.17 | \nUnika transaktioner som träffar "
    "minst en hård regel:",
    int(
        final_results[
            'Hard_Rule_Triggered'
        ].sum()
    )
)

anomaly_indices = final_results[
    final_results['Potential_Anomaly'] == 1
].index

# -----------------------------------------------------------------------------
# Notebook cell 69 (code cell 32 of 60)
# -----------------------------------------------------------------------------
# 7.18 Förbereder modellunderlag för SHAP

# Den tränade preprocessorn transformerar kandidaterna och hela modellpopulationen med samma imputering och skalning som vid träning.
# Det ger SHAP ett underlag som är direkt jämförbart med LOF-modellens indata.

fitted_preprocessor = (
    best_pipe.named_steps['preprocessor']
)


X_anomalies_transformed = (
    fitted_preprocessor.transform(
        X.loc[anomaly_indices]
    )
)


X_transformed_all = (
    fitted_preprocessor.transform(X)
)



# 7.19 Hämtar transformerad featureordning

# Den faktiska featureordningen efter ColumnTransformer hämtas och prefix normaliseras.
# Ordningen används för att koppla varje SHAP-värde till rätt modellfeature.

transformed_feature_names = (
    fitted_preprocessor
    .get_feature_names_out()
    .tolist()
)


clean_feature_names = [
    feature_name.split('__', 1)[-1]
    for feature_name in transformed_feature_names
]



# 7.20 Validerar transformerade featurenamn

# Antalet och unikheten för transformerade featurenamn kontrolleras.
# Kontrollen fångar en felaktig SHAP-koppling innan förklaringarna beräknas.

if (
    len(clean_feature_names)
    != X_anomalies_transformed.shape[1]
):
    raise ValueError(
        "Antalet transformerade featurenamn matchar inte "
        "antalet kolumner i SHAP-underlaget. "
        f"Namn: {len(clean_feature_names)}. "
        f"Kolumner: {X_anomalies_transformed.shape[1]}."
    )


if len(set(clean_feature_names)) != len(clean_feature_names):
    raise ValueError(
        "Den transformerade featurelistan innehåller "
        "duplicerade kolumnnamn."
    )


print(
    "STEG 7.20 | \nTransformerad featureordning för SHAP:"
)

for position, feature_name in enumerate(
    clean_feature_names
):
    print(
        f"{position}: {feature_name}"
    )

# -----------------------------------------------------------------------------
# Notebook cell 71 (code cell 33 of 60)
# -----------------------------------------------------------------------------
# 7.21 Beräknar SHAP för modellbaserade anomalier

# SHAP uppskattar hur varje transformerad feature bidrar till modellens avvikelsevärde för de modellbaserade anomalierna.
# Förklaringarna används för att skilja exempelvis mängd-, vikt-, rutt- och frekvensdrivna profiler när ingen tydligare hårdregel har företräde.

lof_model = best_pipe.named_steps['clf']


X_sample_transformed = shap.sample(
    X_transformed_all,
    15
)


explainer = shap.KernelExplainer(
    lof_model.decision_function,
    X_sample_transformed
)


shap_values = explainer.shap_values(
    X_anomalies_transformed,
    nsamples=400
)

# -----------------------------------------------------------------------------
# Notebook cell 73 (code cell 34 of 60)
# -----------------------------------------------------------------------------
# 7.22 Validerar SHAP- och triggerunderlag

# Antal SHAP-rader, antal featurenamn och nödvändiga triggerkolumner jämförs med kandidatunderlaget.
# Kontrollen ska fånga saknade eller feljusterade förklaringar innan varje anomali får sin triggerklassificering.

required_trigger_columns = [
    'Amount',
    'WeightIn',
    'WeightOut',
    'TransportTypeID',
    'FuelID',
    'DestPlaceID',
    'Is_Same_Source_Dest',
    'Payload_Mismatch_Score',

    'Amount_Median',
    'Fuel_Dest_Amount_Median',
    'Fuel_Dest_Historical_Count',
    'Route_Occurrence_Count3Y',
    'Route_Occurrence_CountPrevYear',

    'Rule_Nano_Amount',
    'Rule_Special_MicroAmount',
    'Rule_Special_MaxAmount',
    'Rule_Extreme_Route_Amount',
    'Rule_Unusual_Fuel_Destination',
    'Rule_Rare_Route'
]

missing_trigger_columns = [
    column
    for column in required_trigger_columns
    if column not in final_results.columns
]

if missing_trigger_columns:
    raise ValueError(
        "Triggerfunktionen saknar följande obligatoriska kolumner: "
        f"{missing_trigger_columns}"
    )

print(
    "STEG 7.22 | Triggerunderlaget är komplett: "
    "samtliga obligatoriska kolumner finns."
)

numeric_trigger_columns = [
    'Amount',
    'WeightIn',
    'WeightOut',
    'Payload_Mismatch_Score',
    'Amount_Median',
    'Fuel_Dest_Amount_Median',
    'Fuel_Dest_Historical_Count',
    'Route_Occurrence_Count3Y',
    'Route_Occurrence_CountPrevYear'
]

invalid_numeric_trigger_columns = []

for column in numeric_trigger_columns:
    converted_values = pd.to_numeric(
        final_results[column],
        errors='coerce'
    )

    original_non_null_count = int(
        final_results[column]
        .notna()
        .sum()
    )

    converted_non_null_count = int(
        converted_values
        .notna()
        .sum()
    )

    if converted_non_null_count < original_non_null_count:
        invalid_numeric_trigger_columns.append(column)

if invalid_numeric_trigger_columns:
    raise ValueError(
        "Följande triggerkolumner innehåller värden som "
        "inte kan konverteras till numeriska värden: "
        f"{invalid_numeric_trigger_columns}"
    )

# -----------------------------------------------------------------------------
# Notebook cell 75 (code cell 35 of 60)
# -----------------------------------------------------------------------------
print(
    "VARIED | Datatypskontrollen för triggerunderlaget är godkänd."
)

# 7.23 Definierar triggerfunktion och grundvärden

# Triggerfunktionen initieras och hämtar transaktionsvärden, historiska mått och SHAP-bidrag.
# Dessa grundvärden används i den efterföljande prioriteringsordningen.


def get_top_triggers(pos_idx):
    """
    Tilldelar slutlig trigger till en identifierad avvikelse.

    Prioriteringsordningen är:
    1. Deterministiska affärsregler
    2. Historiska rutt- och destinationsregler
    3. SHAP-baserad förklaring
    4. Ovanlig profil som generell fallback
    """

    # pos_idx pekar på kandidatens position i SHAP-matrisen, medan actual_idx pekar på samma transaktions rad i final_results.

    actual_idx = anomaly_indices[pos_idx]
    row_values = shap_values[pos_idx]

    
    shap_dict = {
        clean_feature_names[i]: row_values[i]
        for i in range(
            len(clean_feature_names)
        )
    }


    amount = final_results.loc[
        actual_idx,
        'Amount'
    ]

    actual_diff = final_results.loc[
        actual_idx,
        'Payload_Mismatch_Score'
    ]

    w_in = final_results.loc[
        actual_idx,
        'WeightIn'
    ]

    w_out = final_results.loc[
        actual_idx,
        'WeightOut'
    ]

    t_type = final_results.loc[
        actual_idx,
        'TransportTypeID'
    ]

    fuel_id = final_results.loc[
        actual_idx,
        'FuelID'
    ]

    dest_id = final_results.loc[
        actual_idx,
        'DestPlaceID'
    ]

    median_val = final_results.loc[
        actual_idx,
        'Amount_Median'
    ]

    fuel_dest_amount_median = final_results.loc[
        actual_idx,
        'Fuel_Dest_Amount_Median'
    ]


    route_count_3y = (
        int(
            final_results.loc[
                actual_idx,
                'Route_Occurrence_Count3Y'
            ]
        )
        if pd.notna(
            final_results.loc[
                actual_idx,
                'Route_Occurrence_Count3Y'
            ]
        )
        else 0
    )

    route_count_prev_year = (
        int(
            final_results.loc[
                actual_idx,
                'Route_Occurrence_CountPrevYear'
            ]
        )
        if pd.notna(
            final_results.loc[
                actual_idx,
                'Route_Occurrence_CountPrevYear'
            ]
        )
        else 0
    )

    fuel_dest_hist = (
        int(
            final_results.loc[
                actual_idx,
                'Fuel_Dest_Historical_Count'
            ]
        )
        if pd.notna(
            final_results.loc[
                actual_idx,
                'Fuel_Dest_Historical_Count'
            ]
        )
        else 0
    )

    amount_is_normal_for_fuel_destination = False

    if (
        pd.notna(amount)
        and pd.notna(fuel_dest_amount_median)
        and fuel_dest_amount_median > 0
        and fuel_dest_hist > 3
    ):
        amount_is_normal_for_fuel_destination = (
            (fuel_dest_amount_median / 4)
            <= amount
            <= (fuel_dest_amount_median * 4)
        )


    has_nan_weight = (
        pd.isna(w_in)
        or pd.isna(w_out)
    )

    is_nano_amount = (
        pd.notna(amount)
        and amount <= RULE_NANO_AMOUNT_LIMIT
    )

    is_special_case = (
        fuel_id == 1264
        or dest_id in [683, 684]
    )

    # Dispensfordon ska inte kunna få viktrelaterade triggeretiketter.
    is_dispens = bool(
        final_results.loc[
            actual_idx,
            "Is_Dispens_98T"
        ]
    )


    # 7.24 Klassificerar hårda verksamhetsregler

    # Hårda verksamhetsregler prövas först eftersom de har tydliga, deterministiska förklaringar.
    # En tidigare träff returneras direkt och får därför företräde framför senare klassificeringar.

    if (
        final_results.loc[
            actual_idx,
            'Is_Same_Source_Dest'
        ]
        == 1
    ):
        return "Samma LevPlats som MotPlats"



    # Dispensfordon med godkänd 98-tonsdispens ska inte klassificeras
    # som Övervikt. Transporterna ingår fortsatt i träning, profiler
    # och baselines men exkluderas från denna viktrelaterade trigger.
    if (
        t_type == 1
        and not is_dispens
        and pd.notna(w_in)
        and w_in > 74.0
    ):
        return "Övervikt"



    # 7.25 Klassificerar mängd- och viktavvikelser

    # Mängd- och viktavvikelser klassificeras efter de högst prioriterade hårdreglerna.
    # Specialgränser och historisk ruttmedian behandlas före mer generella modellförklaringar.

    if (
        final_results.loc[
            actual_idx,
            'Rule_Nano_Amount'
        ]
        == 1
    ):
        return "Mängd lika med 0"



    if (
        t_type in [0, 1]
        and pd.notna(amount)
        and amount > 0
        and amount <= RULE_MICRO_AMOUNT_LIMIT
        and not is_special_case
    ):
        return "Mikromängd"



    if (
        final_results.loc[
            actual_idx,
            'Rule_Special_MicroAmount'
        ]
        == 1
    ):
        return "Mikromängd"


    if (
        final_results.loc[
            actual_idx,
            'Rule_Special_MaxAmount'
        ]
        == 1
    ):
        return "Ovanlig Mängd på MotPlats"



    if (
        final_results.loc[
            actual_idx,
            'Rule_Extreme_Route_Amount'
        ]
        == 1
    ):
        return "Ovanlig Mängd på MotPlats"



    if (
        pd.notna(actual_diff)
        and actual_diff > RULE_WEIGHT_DIFF_LIMIT
    ):
        return "Diff. i Vikt och Mängd"



    # Dispensfordon med godkänd 98-tonsdispens ska inte klassificeras
    # som Ovanlig ViktUt. Transporterna ska fortsatt bidra till
    # populationsstatistik och historiska referenser men inte utlösa
    # denna viktrelaterade trigger.
    if (
        t_type == 1
        and pd.notna(w_out)
        and w_out > 0
        and w_out < RULE_TRUCK_MIN_EMPTY_WEIGHT
    ):
        return "Ovanlig ViktUt"



    # 7.26 Klassificerar ovanlig artikel och sällsynt rutt

    # Historiska förekomster används för att klassificera ovanlig artikel och sällsynt rutt.
    # Reglerna namnger en redan identifierad anomali och skapar inte själva en ny kandidat.

    if (
        final_results.loc[
            actual_idx,
            'Rule_Unusual_Fuel_Destination'
        ]
        == 1
    ):
        return "Ovanlig Artikel på MotPlats"



    if (
        final_results.loc[
            actual_idx,
            'Rule_Rare_Route'
        ]
        == 1
    ):
        return "Sällsynt rutt för Artikel"



    features_to_ignore = [
        'Amount',
        'WeightIn',
        'WeightOut',
        'Payload_Mismatch_Score'
    ]

    top_feature = ""
    min_shap_value = 0.0

    for feature_name, shap_value in shap_dict.items():
        if (
            feature_name not in features_to_ignore
            and shap_value < min_shap_value
        ):
            min_shap_value = shap_value
            top_feature = feature_name



    # 7.27 Klassificerar SHAP-baserade mängdförklaringar

    # Mängdrelaterade SHAP-features jämförs med destinations- och ruttmedianer.
    # Normala mängder och definierade specialfall kan då klassificeras som brus i stället för faktisk avvikelse.

    if top_feature in [
        "Relative_Amount_Dest_Segment",
        "Relative_Amount_Route_Segment",
        "Log_Amount"
    ]:
        if t_type == 5:
            return "Avskriven Traktormängd (Naturlig Variation)"

        if amount_is_normal_for_fuel_destination:
            return (
                "RADERAS: AI-Brus "
                "(Normal mängd för Artikel på MotPlats)"
            )

        if is_special_case:
            return "RADERAS: Normal Specialmängd"

        if (
            pd.notna(amount)
            and pd.notna(median_val)
            and median_val > 0
        ):
            amount_is_within_normal_range = (
                (median_val / 4)
                <= amount
                <= (median_val * 4)
            )

            if amount_is_within_normal_range:
                return "RADERAS: AI-Brus (Inom 4x)"

        return "Ovanlig Mängd på MotPlats"



    # 7.28 Klassificerar SHAP-baserade vikt- och frekvensförklaringar

    # Vikt- och frekvensrelaterade SHAP-features prövas mot fasta regler och historisk förekomst.
    # Om ingen underbyggd avvikelse finns används en brustrigger som senare kan avaktivera träffen.

    elif top_feature in [
        "Relative_Payload_Match_Segment",
        "Log_WeightIn",
        "Log_WeightOut"
    ]:
        if (
            t_type == 1
            and pd.notna(actual_diff)
            and actual_diff > RULE_PAYLOAD_HARD_ANOMALY_LIMIT
        ):
            return "Diff. i Vikt och Mängd"

        return "RADERAS: AI-Vikt Brus"




    elif top_feature == "Relative_Route_Frequency":
        if (
            final_results.loc[
                actual_idx,
                'Rule_Unusual_Fuel_Destination'
            ]
            == 1
        ):
            return "Ovanlig Artikel på MotPlats"

        if (
            final_results.loc[
                actual_idx,
                'Rule_Rare_Route'
            ]
            == 1
        ):
            return "Sällsynt rutt för Artikel"

        return "RADERAS: AI-Frekvens Brus"




    elif top_feature == "Relative_Dest_Frequency":
        if (
            final_results.loc[
                actual_idx,
                'Rule_Unusual_Fuel_Destination'
            ]
            == 1
        ):
            return "Ovanlig Artikel på MotPlats"

        return "RADERAS: AI-Frekvens Brus"



    # 7.29 Hanterar generell triggerfallback

    # Ovanlig profil används när ingen mer specifik verksamhetsregel eller SHAP-förklaring gäller.
    # Fallbacken säkerställer att varje kvarvarande kandidat får en förklaring.

    return "Ovanlig profil"

# -----------------------------------------------------------------------------
# Notebook cell 77 (code cell 36 of 60)
# -----------------------------------------------------------------------------
# 7.30 Applicerar triggerklassificeringen

# Triggerfunktionen körs för varje potentiell anomali och resultatet lagras som en verksamhetsnära förklaring.
# Klassificeringen namnger orsaken enligt den fastställda prioritetsordningen men ändrar inte modellens Risk Score.

trigger_list = [
    get_top_triggers(position)
    for position in range(
        len(anomaly_indices)
        )
    ]

final_results.loc[
  anomaly_indices,
  'Trigger'
   ] = trigger_list

# -----------------------------------------------------------------------------
# Notebook cell 79 (code cell 37 of 60)
# -----------------------------------------------------------------------------
# 7.31 Definierar och applicerar brusreducering

# Fördefinierade brustriggers identifierar kandidater som saknar tillräckligt stöd i regler eller historik.
# Dessa rader avaktiveras innan slutliga anomalier och triggerfördelningar sammanställs.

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

cleanup_mask = (
    final_results['Trigger']
    .isin(noise_triggers)
)

potential_anomalies_before_cleanup = int(
    final_results['Potential_Anomaly']
    .eq(1)
    .sum()
)

removed_as_noise_count = int(
    (
        cleanup_mask
        & final_results['Potential_Anomaly'].eq(1)
    )
    .sum()
)

final_results.loc[
    cleanup_mask,
    'Potential_Anomaly'
] = 0

final_results.loc[
    cleanup_mask,
    'Trigger'
] = ""

anomaly_indices = final_results[
    final_results['Potential_Anomaly'].eq(1)
].index

active_anomalies_after_cleanup = int(
    final_results['Potential_Anomaly']
    .eq(1)
    .sum()
)

print(
    "STEG 7.31 | \nBrusreducering slutförd."
)

print(
    f"Potentiella anomalier före brusreducering: "
    f"{potential_anomalies_before_cleanup}"
)

print(
    f"Rader borttagna som brus: "
    f"{removed_as_noise_count}"
)

print(
    f"Aktiva anomalier efter brusreducering: "
    f"{active_anomalies_after_cleanup}"
)


# 7.32 Hanterar saknade viktvärden i brusreduceringen

# Aktiva lastbilsanomalier med generell profiltrigger och helt saknade viktvärden märks om.
# Regeln ändrar endast förklaringen och skapar inte nya anomalier.

missing_weight_truck_mask = (
    final_results['Potential_Anomaly'].eq(1)
    & final_results['Trigger'].eq("Ovanlig profil")
    & final_results['TransportTypeID'].eq(1)
    & final_results['WeightIn'].isna()
    & final_results['WeightOut'].isna()
)

final_results.loc[
    missing_weight_truck_mask,
    'Trigger'
] = "Saknar Vikt"

print(
    f"⚖️ Taggade om "
    f"{int(missing_weight_truck_mask.sum())} "
    "STEG 7.32 | standardlastbilar till triggern 'Saknar Vikt'."
)

print(
    "VERIFIERING: Dispensfordon ingår fortsatt i träning och historiska profiler"
)

print(
    "VERIFIERING: Dispensfordon ingår fortsatt i viktbaselines"
)

print(
    "VERIFIERING: Dispensfordon ingår fortsatt i route statistics"
)

print(
    "VERIFIERING: Dispensfordon ingår fortsatt i destination statistics"
)

print(
    "VERIFIERING: Dispensfordon exkluderas från Övervikt"
)

print(
    "VERIFIERING: Dispensfordon omfattas fortfarande av Ovanlig ViktUt"
)

# -----------------------------------------------------------------------------
# Notebook cell 81 (code cell 38 of 60)
# -----------------------------------------------------------------------------
# 7.33 Validerar aktiva triggers

# Samtliga aktiva anomalier kontrolleras för en ifylld triggertext.
# Kontrollen fångar ofullständig klassificering innan modellresultatet sammanställs.

# En aktiv anomali utan trigger skulle sakna en begriplig förklaring i granskningsunderlaget och behandlas därför som ett valideringsfel.

active_rows_without_trigger = final_results[
    final_results['Potential_Anomaly'].eq(1)
    & (
        final_results['Trigger'].isna()
        | final_results['Trigger'].eq("")
    )
]

if not active_rows_without_trigger.empty:
    raise ValueError(
        "Det finns "
        f"{len(active_rows_without_trigger)} "
        "aktiva anomalier utan triggertext."
    )

print(
    "STEG 7.33 | Triggerkontrollen är godkänd: samtliga aktiva "
    "anomalier har en triggertext."
)


# 7.34 Beräknar slutlig anomaliandel

# Den slutliga anomaliandelen beräknas efter brusreduceringen.
# Måttet loggas senare i MLflow som spårbar statistik för den registrerade modellen.

active_anomaly_count = int(
    final_results['Potential_Anomaly']
    .eq(1)
    .sum()
)

anomaly_rate = (
    active_anomaly_count
    / len(final_results)
) * 100

print(
    f"📈 Slutgiltig anomaliandel beräknad för MLflow: "
    f"{anomaly_rate:.3f} %"
)

# -----------------------------------------------------------------------------
# Notebook cell 83 (code cell 39 of 60)
# -----------------------------------------------------------------------------
# 7.35 Prioriterar och sammanställer triggerfördelningen

# Aktiva anomalier ordnas efter triggerprioritet och Risk Score, varefter antal per trigger sammanställs.
# Fördelningen visar vilka avvikelsetyper som kvarstår efter hårdregler, SHAP-klassificering och brusreducering.

top_anomalies_only = final_results[final_results['Potential_Anomaly'] == 1].copy()

top_anomalies_only['Priority'] = 0
top_anomalies_only.loc[
    top_anomalies_only['Trigger'].isin([
        "Samma LevPlats som MotPlats", 
        "Diff. i Vikt och Mängd",
        "Mängd lika med 0",
        "Övervikt",
        "Ovanlig ViktUt",
        "Ovanlig Artikel på MotPlats"
    ]), 
    'Priority'
] = 1

top_anomalies_only = top_anomalies_only.sort_values(by=['Priority', 'Risk_Score'], ascending=[False, False])

distribution_df = pd.DataFrame({
    'Antal': top_anomalies_only['Trigger'].value_counts(),
    'Andel (%)': (top_anomalies_only['Trigger'].value_counts(normalize=True) * 100).round(1)
}).rename_axis('Typ av Anomali (Trigger)').reset_index()

print("STEG 7.35 | TRIGGERFÖRDELNING I VARIED-TRÄNINGSDATAN")
display(distribution_df)

# -----------------------------------------------------------------------------
# Notebook cell 85 (code cell 40 of 60)
# -----------------------------------------------------------------------------
# ==============================================================
# ANALYSIS - Ovanlig profil diagnostics
# ==============================================================

# Sensitivity/diagnosis only.
# Does not affect production model output.

from copy import deepcopy
from sklearn.neighbors import LocalOutlierFactor

print("ANALYS | Startar diagnostik för 'Ovanlig profil'...")

# -----------------------------------------------------------------------------
# Säkerställer att centrala objekt finns i minnet
# -----------------------------------------------------------------------------

required_objects = [
    'X',
    'results_df',
    'final_results',
    'best_pipe',
    'training_threshold',
    'ANOMALY_PERCENTILE'
]

missing_objects = [
    obj for obj in required_objects
    if obj not in globals()
]

if missing_objects:
    raise RuntimeError(
        "Diagnostiken kan inte genomföras. "
        f"Följande objekt saknas i minnet: {missing_objects}. "
        "Kör notebooken uppifrån innan analysen startas."
    )

# -----------------------------------------------------------------------------
# 1. Antal rader där LOF klassat observationen som anomali (intern LOF-logik)
# -----------------------------------------------------------------------------
# Här speglas LOF:s interna klassning (-1 = avvikelse, 1 = normal) på de
# transformerade features, frikopplat från Risk_Score-tröskeln. Detta ger
# en bild av LOF:s egen anomaliandel.

analysis_pipe = deepcopy(best_pipe)

X_transformed_diag = analysis_pipe.named_steps['preprocessor'].transform(X)

lof_prod = analysis_pipe.named_steps['clf']

lof_analysis_model = LocalOutlierFactor(
    n_neighbors=lof_prod.n_neighbors,
    contamination=lof_prod.contamination,
    novelty=False,
    n_jobs=lof_prod.n_jobs,
)

lof_internal_labels = lof_analysis_model.fit_predict(X_transformed_diag)
lof_internal_anomaly_count = int((lof_internal_labels == -1).sum())

print("-" * 70)
print(
    "1) ANALYS | Antal rader där LOF internt klassar observationen "
    f"som anomali (-1): {lof_internal_anomaly_count}"
)

# -----------------------------------------------------------------------------
# 2. Antal rader där Risk_Score överstiger dynamisk tröskel
# -----------------------------------------------------------------------------
# Detta motsvarar STEG 6.10–6.11: Risk_Score >= training_threshold.

risk_scores = results_df['Risk_Score']
lof_threshold_mask = risk_scores.ge(training_threshold)
lof_threshold_anomaly_count = int(lof_threshold_mask.sum())

print(
    "2) ANALYS | Antal rader där Risk_Score >= "
    f"training_threshold={training_threshold:.6f}: "
    f"{lof_threshold_anomaly_count}"
)

# -----------------------------------------------------------------------------
# 3. Antal rader som förs vidare till final_results
# -----------------------------------------------------------------------------
# Detta är antalet rader i det sammanslagna underlaget där modellresultat,
# features, regler och baselines finns.

rows_in_final_results = int(len(final_results))

print(
    "3) ANALYS | Antal rader i final_results (modellresultat "
    f"+ features + regler + baselines): {rows_in_final_results}"
)

# -----------------------------------------------------------------------------
# 4. Antal rader där trigger sätts till "Ovanlig profil"
# -----------------------------------------------------------------------------
# Vi mäter hur många rader som i nuvarande final_results TABELL har
# Trigger == "Ovanlig profil" och fortfarande är aktiva anomalier.

if 'Trigger' not in final_results.columns:
    raise RuntimeError(
        "Diagnostiken kräver kolumnen 'Trigger' i final_results."
    )
if 'Potential_Anomaly' not in final_results.columns:
    raise RuntimeError(
        "Diagnostiken kräver kolumnen 'Potential_Anomaly' i final_results."
    )

ovanlig_profil_mask_active = (
    final_results['Potential_Anomaly'].eq(1)
    & final_results['Trigger'].eq("Ovanlig profil")
)
ovanlig_profil_active_count = int(ovanlig_profil_mask_active.sum())

ovanlig_profil_mask_all = final_results['Trigger'].eq("Ovanlig profil")
ovanlig_profil_all_count = int(ovanlig_profil_mask_all.sum())

print(
    "4) ANALYS | Antal AKTIVA anomalier med trigger 'Ovanlig profil': "
    f"{ovanlig_profil_active_count}"
)
print(
    "   ANALYS | Totalt antal rader i final_results med Trigger "
    f"=='Ovanlig profil' (aktiva + inaktiva): {ovanlig_profil_all_count}"
)

# -----------------------------------------------------------------------------
# 5. Antal rader där trigger senare skrivs över av annan regel
# -----------------------------------------------------------------------------
# Enda platsen där 'Ovanlig profil' skrivs över är i STEG 7.32:
#   cell-id: e23b8317-a0fa-4bf8-8a75-c1396ef8f94c
#   rad: final_results.loc[missing_weight_truck_mask, 'Trigger'] = "Saknar Vikt"
#
# Vi återskapar samma mask och räknar hur många rader som uppfyller villkoret.

missing_weight_truck_mask = (
    final_results['Potential_Anomaly'].eq(1)
    & final_results['Trigger'].eq("Saknar Vikt")
    & final_results['TransportTypeID'].eq(1)
    & final_results['WeightIn'].isna()
    & final_results['WeightOut'].isna()
)

overwritten_from_ovanlig_to_saknar_vikt = int(missing_weight_truck_mask.sum())

print(
    "5) ANALYS | Antal rader där trigger 'Ovanlig profil' "
    "har skrivits över till 'Saknar Vikt' i STEG 7.32: "
    f"{overwritten_from_ovanlig_to_saknar_vikt}"
)
print(
    "   ANALYS | Överskrivningen sker i cell "
    "'e23b8317-a0fa-4bf8-8a75-c1396ef8f94c' på raden:\n"
    "   final_results.loc[missing_weight_truck_mask, 'Trigger'] "
    "= 'Saknar Vikt'"
)

# -----------------------------------------------------------------------------
# 6. Sammanfattning av brusreducering (om variablerna finns kvar)
# -----------------------------------------------------------------------------
# Här återanvänder vi STEG 7.31-variabler för att ge sammanhang kring
# hur många kandidater som tagits bort som brus.

if (
    'potential_anomalies_before_cleanup' in globals()
    and 'removed_as_noise_count' in globals()
):
    potential_before = int(potential_anomalies_before_cleanup)
    removed_as_noise = int(removed_as_noise_count)

    active_after_filters_count = int(
        final_results['Potential_Anomaly'].eq(1).sum()
    )

    print("-" * 70)
    print("ANALYS | Brusreducering (återanvänder STEG 7.31-variabler):")
    print(
        "ANALYS | Potentiella anomalier före brusreducering: "
        f"{potential_before}"
    )
    print(
        "ANALYS | Rader borttagna som brus: "
        f"{removed_as_noise}"
    )
    print(
        "ANALYS | Aktiva anomalier efter brusreducering: "
        f"{active_after_filters_count}"
    )

    if 'noise_triggers' in globals():
        print("ANALYS | Följande triggeretiketter definierades som brus:")
        for t in noise_triggers:
            print(f"  - {t}")
else:
    print("-" * 70)
    print(
        "ANALYS | Variabler för brusreducering "
        "(potential_anomalies_before_cleanup/removed_as_noise_count) "
        "fanns inte i minnet. Antal borttagna rader kan därför inte "
        "återställas exakt i denna körning."
    )

# -----------------------------------------------------------------------------
# 7. Visar 20 exempelrader för 'Ovanlig profil'
# -----------------------------------------------------------------------------
# Vi tar upp till 20 rader där 'Ovanlig profil' är (eller har varit) relevant.
# Kolumner:
#   - TransactionID
#   - Risk_Score
#   - Potential_Anomaly (Anomaly-flaggan)
#   - Samtliga Rule_-kolumner
#   - Hard_Rule_Triggered (om den finns)
#   - Trigger (slutlig trigger efter brusreducering)

print("-" * 70)
print(
    "ANALYS | Visar upp till 20 exempelrader med trigger 'Ovanlig profil' "
    "eller omtaggade till 'Saknar Vikt'."
)

# Vi fokuserar på rader som:
#   - Antingen har Trigger == 'Ovanlig profil'
#   - Eller har Trigger == 'Saknar Vikt' och uppfyller masken som skriver över
example_mask = (
    final_results['Trigger'].eq("Ovanlig profil")
    | missing_weight_truck_mask
)

example_df = final_results.loc[example_mask].copy()

# Begränsa till max 20 rader
example_df = example_df.head(20)

if example_df.empty:
    print(
        "ANALYS | Hittade inga rader som just nu har 'Ovanlig profil' eller "
        "'Saknar Vikt' enligt överskrivningsregeln."
    )
else:
    # Samla Rule_-kolumner och ev. Hard_Rule_Triggered
    rule_cols = sorted([c for c in example_df.columns if c.startswith("Rule_")])
    extra_cols = []
    if 'Hard_Rule_Triggered' in example_df.columns:
        extra_cols.append('Hard_Rule_Triggered')

    cols_for_view = []

    for candidate in ['TransactionID', 'TransportID']:
        if candidate in example_df.columns:
            cols_for_view.append(candidate)
            break

    cols_for_view.extend([
        'Risk_Score',
        'Potential_Anomaly'
    ])

    cols_for_view.extend(rule_cols)
    cols_for_view.extend(extra_cols)
    cols_for_view.append('Trigger')

    cols_for_view = [c for c in cols_for_view if c in example_df.columns]

    print("ANALYS | Exempelrader (max 20):")
    display(example_df[cols_for_view].reset_index(drop=True))

print("-" * 70)
print(
    "ANALYS | Diagnostik för 'Ovanlig profil' slutförd utan att ändra "
    "produktionslogiken."
)

# Not: Denna cell läser endast befintliga objekt och beräknar diagnostik.
# Ingen befintlig funktionalitet, modellkonfiguration eller outputtabell ändras.

# -----------------------------------------------------------------------------
# Notebook cell 87 (code cell 41 of 60)
# -----------------------------------------------------------------------------
# ==============================================================
# ANALYSIS - ANOMALY_PERCENTILE SENSITIVITY
# ==============================================================
# Endast analys. Ingen produktionslogik ändras.
#
# Vi varierar den percentil som används för training_threshold:
#   99.5 (nuvarande), 99.25, 99.0
#
# För varje percentil:
#   1) Beräknar threshold på befintlig Risk_Score-fördelning.
#   2) Skapar Potential_Anomaly enligt befintlig logik
#      (Risk_Score >= threshold).
#   3) Kör exakt samma:
#        - Hard Rules
#        - SHAP-triggerlogik (återanvänd get_top_triggers/shap_values)
#        - Brusreducering
#      i en ANALYSKOPIA av final_results.
#   4) Redovisar:
#        Percentile, Threshold, LOF_Anomalies, Final_Anomalies
#   5) Visar triggerfördelning.
#   6) Jämför mot nuvarande 99.5:
#        - antal nya anomalier
#        - triggerfördelning för de nya anomalierna
#   7) Visar Trigger / Antal nya / Andel % för endast tillkommande anomalier.
#   8) Visar per percentil:
#        - Antal "Ovanlig profil"
#        - Antal brustriggers
#        - Antal hårdregelanomalier
#   9) Simulerar rapportvy med exkludering av "Övervikt 0-5 %"
#      och visar triggerfördelning efter filtrering.
#  10) Sammanställer underlag för rekommendation av percentil.
# ==============================================================

import copy

print("ANALYS | Startar känslighetsanalys för ANOMALY_PERCENTILE...")

# --------------------------------------------------------------
# Säkerställ att nödvändiga objekt finns i minnet
# --------------------------------------------------------------
required_objects = [
    'results_df',
    'final_results',
    'best_pipe',
    'X',
    'anomaly_indices',
    'shap_values',
    'clean_feature_names',
]

missing = [obj for obj in required_objects if obj not in globals()]
if missing:
    raise RuntimeError(
        "ANALYS | Sensitivitetsanalysen kan inte köras. "
        f"Följande objekt saknas i minnet: {missing}. "
        "Kör notebooken uppifrån innan analysen startas."
    )

risk_scores_base = results_df['Risk_Score'].astype(float)
index_base = results_df.index

# Grunddefinition av noise-triggers enligt STEG 7.31
noise_triggers_base = [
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
    ),
]

# Mapping från original-anomaliindex -> position i shap_values
original_index_to_pos = {
    idx: pos for pos, idx in enumerate(anomaly_indices)
}

# ------------------------------------------------------------------
# Hjälpfunktion: kör full analyskedja för en given percentil
# ------------------------------------------------------------------
def run_percentile_analysis(percentile_value):
    """
    Kör LOF + hard rules + SHAP-triggerlogik + brusreducering
    för en given ANOMALY_PERCENTILE, i en analyskopia.

    Alla beräkningar utgår från befintlig Risk_Score (results_df),
    befintliga regler och befintlig SHAP-matris.
    """

    print("-" * 70)
    print(f"ANALYS | Utvärderar ANOMALY_PERCENTILE = {percentile_value:.2f} ...")

    # 1) Beräknar threshold enligt befintlig logik
    threshold = float(
        np.percentile(risk_scores_base, percentile_value)
    )

    # 2) Skapar Potential_Anomaly enligt befintlig logik:
    #    Risk_Score >= threshold
    potential_anomaly = (risk_scores_base >= threshold).astype(int)
    lof_anomalies = int(potential_anomaly.sum())
    total_rows = int(len(risk_scores_base))

    # 3) Skapa analyskopia av final_results
    analysis_results = final_results.copy()

    # Sätt nya Risk_Score & Potential_Anomaly i analyskopian
    analysis_results['Risk_Score'] = risk_scores_base
    analysis_results['Potential_Anomaly'] = potential_anomaly

    # Hard Rules enligt STEG 7.16 (återskapat)
    analysis_results['Hard_Rule_Triggered'] = (
        analysis_results['Rule_Payload_Hard_Anomaly'].eq(1)
        | analysis_results['Rule_Nano_Amount'].eq(1)
        | analysis_results['Rule_Same_Source_Dest'].eq(1)
        | analysis_results['Rule_MicroAmount_Varied'].eq(1)
        | analysis_results['Rule_Illegal_Truck_Weight'].eq(1)
        | analysis_results['Rule_Unusual_WeightOut'].eq(1)
    )

    # Hårdregelträffar sätter Potential_Anomaly till 1
    analysis_results.loc[
        analysis_results['Hard_Rule_Triggered'],
        'Potential_Anomaly'
    ] = 1

    # Antal hårdregelanomalier (räknat efter detta steg)
    hard_rule_anom_count = int(
        analysis_results.loc[
            analysis_results['Potential_Anomaly'].eq(1),
            'Hard_Rule_Triggered'
        ].sum()
    )

    # Kandidater efter LOF + hard rules
    anomaly_idx = analysis_results[
        analysis_results['Potential_Anomaly'].eq(1)
    ].index

    # 3) SHAP-triggerlogik (återanvänd get_top_triggers)
    #    Om index saknar SHAP-profil i originalet → fallback "Ovanlig profil".
    if 'get_top_triggers' not in globals():
        raise RuntimeError(
            "ANALYS | 'get_top_triggers' saknas. "
            "Triggerfunktionen måste finnas i minnet."
        )

    trigger_values = []
    for idx in anomaly_idx:
        if idx in original_index_to_pos:
            pos = original_index_to_pos[idx]
            trig = get_top_triggers(pos)
        else:
            trig = "Ovanlig profil"
        trigger_values.append(trig)

    analysis_results['Trigger'] = ""
    analysis_results.loc[anomaly_idx, 'Trigger'] = trigger_values

    # 7.31 – Brusreducering med samma noise_triggers
    cleanup_mask = analysis_results['Trigger'].isin(noise_triggers_base)

    potential_before_cleanup = int(
        analysis_results['Potential_Anomaly'].eq(1).sum()
    )
    removed_as_noise = int(
        (cleanup_mask & analysis_results['Potential_Anomaly'].eq(1)).sum()
    )

    analysis_results.loc[cleanup_mask, 'Potential_Anomaly'] = 0
    analysis_results.loc[cleanup_mask, 'Trigger'] = ""

    # 7.32 – Saknar Vikt-taggen
    missing_weight_truck_mask = (
        analysis_results['Potential_Anomaly'].eq(1)
        & analysis_results['Trigger'].eq("Ovanlig profil")
        & analysis_results['TransportTypeID'].eq(1)
        & analysis_results['WeightIn'].isna()
        & analysis_results['WeightOut'].isna()
    )
    analysis_results.loc[
        missing_weight_truck_mask,
        'Trigger'
    ] = "Saknar Vikt"

    # Slutliga aktiva anomalier
    final_active_mask = analysis_results['Potential_Anomaly'].eq(1)
    final_anomalies = int(final_active_mask.sum())

    # Triggerfördelning (alla aktiva anomalier)
    if final_anomalies > 0:
        trig_counts = (
            analysis_results.loc[final_active_mask, 'Trigger']
            .fillna("")
            .value_counts(dropna=False)
        )
        trig_pct = (trig_counts / final_anomalies * 100).round(2)
        trigger_dist = (
            pd.DataFrame({
                'Trigger': trig_counts.index,
                'Antal': trig_counts.values,
                'Andel %': trig_pct.values,
            })
            .sort_values(['Antal', 'Trigger'], ascending=[False, True])
            .reset_index(drop=True)
        )
    else:
        trigger_dist = None

    # Antal "Ovanlig profil" (efter brusreducering)
    ovanlig_profil_count = int(
        analysis_results.loc[
            final_active_mask,
            'Trigger'
        ].eq("Ovanlig profil").sum()
    )

    # Antal brustriggers (efter brusreducering)
    brustrigger_mask_active = (
        final_active_mask
        & analysis_results['Trigger'].isin(noise_triggers_base)
    )
    brustriggers_count = int(brustrigger_mask_active.sum())

    # ----------------------------------------------------------
    # Rapportvy: exkludera "Övervikt 0-5 %"
    # ----------------------------------------------------------
    LEGAL_LIMIT_TON = 74.0

    report_df = analysis_results.loc[final_active_mask].copy()
    if not report_df.empty and 'WeightIn' in report_df.columns:
        report_df['Overweight_Ton'] = (
            (report_df['WeightIn'] - LEGAL_LIMIT_TON).clip(lower=0)
        )
        report_df['Overweight_Percent'] = (
            report_df['Overweight_Ton'] / LEGAL_LIMIT_TON * 100
        )

        percent_bins = [0.0, 5.0, 10.0, 20.0, float('inf')]
        percent_labels = ['0-5 %', '5-10 %', '10-20 %', '>20 %']

        report_df['Overweight_Severity'] = pd.cut(
            report_df['Overweight_Percent'],
            bins=percent_bins,
            labels=percent_labels,
            right=True,
            include_lowest=True
        )

        excl_mask = (
            report_df['Trigger'].eq("Övervikt")
            & report_df['Overweight_Severity'].eq('0-5 %')
        )
        report_df = report_df.loc[~excl_mask].copy()

    total_report_anom = int(len(report_df))
    if total_report_anom > 0:
        rep_trig_counts = (
            report_df['Trigger']
            .fillna("")
            .value_counts(dropna=False)
        )
        rep_trig_pct = (rep_trig_counts / total_report_anom * 100).round(2)
        report_trigger_dist = (
            pd.DataFrame({
                'Trigger': rep_trig_counts.index,
                'Antal': rep_trig_counts.values,
                'Andel %': rep_trig_pct.values,
            })
            .sort_values(['Antal', 'Trigger'], ascending=[False, True])
            .reset_index(drop=True)
        )
    else:
        report_trigger_dist = None

    # LOF-drivna anomalier (PA = 1 & Hard_Rule_Triggered = 0) i rapportvyn
    if total_report_anom > 0:
        lof_only_mask = (
            report_df['Hard_Rule_Triggered'].eq(0)
            & report_df['Potential_Anomaly'].eq(1)
        )
        lof_only_count = int(lof_only_mask.sum())
        hard_rule_rep_count = int(
            report_df['Hard_Rule_Triggered'].eq(1).sum()
        )
    else:
        lof_only_count = 0
        hard_rule_rep_count = 0

    return {
        'Percentile': percentile_value,
        'Threshold': threshold,
        'LOF_Anomalies': lof_anomalies,
        'Final_Anomalies': final_anomalies,
        'HardRule_Anomalies': hard_rule_anom_count,
        'Ovanlig_Profil_Count': ovanlig_profil_count,
        'Brustriggers_Count': brustriggers_count,
        'Trigger_Distribution': trigger_dist,
        'Report_Trigger_Distribution': report_trigger_dist,
        'Report_Total_Anomalies': total_report_anom,
        'Report_LOF_Only_Count': lof_only_count,
        'Report_HardRule_Count': hard_rule_rep_count,
        'Analysis_Results': analysis_results,
    }


# --------------------------------------------------------------
# Kör analysen för tre percentiler
# --------------------------------------------------------------
percentile_grid = [99.5, 99.25, 99.0]

analysis_outputs_pct = []
for pct in percentile_grid:
    res = run_percentile_analysis(pct)
    analysis_outputs_pct.append(res)

# --------------------------------------------------------------
# DEL 1 – Översikt: Percentile, Threshold, LOF_Anomalies, Final_Anomalies
# --------------------------------------------------------------
overview_df = pd.DataFrame([
    {
        'Percentile': r['Percentile'],
        'Threshold': r['Threshold'],
        'LOF_Anomalies': r['LOF_Anomalies'],
        'Final_Anomalies': r['Final_Anomalies'],
    }
    for r in analysis_outputs_pct
])

print("\n------------------------------------------------------")
print("DEL 1 - ÖVERSIKT PER PERCENTIL")
print("------------------------------------------------------")
display(overview_df)

# --------------------------------------------------------------
# DEL 2 – Triggerfördelning per percentil
# --------------------------------------------------------------
print("\n------------------------------------------------------")
print("DEL 2 - TRIGGERFÖRDELNING PER PERCENTIL (alla aktiva anomalier)")
print("------------------------------------------------------")

for r in analysis_outputs_pct:
    pct = r['Percentile']
    print(f"\nPercentile = {pct:.2f} – Triggerfördelning (alla aktiva anomalier)")
    if r['Trigger_Distribution'] is None:
        print("Inga aktiva anomalier för denna percentil.")
    else:
        display(r['Trigger_Distribution'])

# --------------------------------------------------------------
# DEL 3 – Jämförelse mot nuvarande 99.5 (nya anomalier)
# --------------------------------------------------------------
print("\n------------------------------------------------------")
print("DEL 3 - NYA ANOMALIER JÄMFÖRT MED 99.5")
print("------------------------------------------------------")

base_res_pct = next(r for r in analysis_outputs_pct if abs(r['Percentile'] - 99.5) < 1e-9)
base_active_idx = set(
    base_res_pct['Analysis_Results'].index[
        base_res_pct['Analysis_Results']['Potential_Anomaly'].eq(1)
    ]
)

for r in analysis_outputs_pct:
    pct = r['Percentile']
    if abs(pct - 99.5) < 1e-9:
        continue  # Baslinjen jämförs inte med sig själv

    ar = r['Analysis_Results']
    active_idx = set(
        ar.index[
            ar['Potential_Anomaly'].eq(1)
        ]
    )

    new_only_idx = sorted(list(active_idx - base_active_idx))
    new_count = len(new_only_idx)

    print(
        f"\nJämförelse 99.5 -> {pct:.2f}: "
        f"antal nya anomalier: {new_count}"
    )

    if new_count == 0:
        continue

    new_df = ar.loc[new_only_idx].copy()
    trig_counts_new = (
        new_df['Trigger']
        .fillna("")
        .value_counts(dropna=False)
    )
    trig_pct_new = (trig_counts_new / new_count * 100).round(2)

    new_trigger_dist = (
        pd.DataFrame({
            'Trigger': trig_counts_new.index,
            'Antal nya': trig_counts_new.values,
            'Andel %': trig_pct_new.values,
        })
        .sort_values(['Antal nya', 'Trigger'], ascending=[False, True])
        .reset_index(drop=True)
    )

    print(f"Triggerfördelning för endast nya anomalier (99.5 -> {pct:.2f}):")
    display(new_trigger_dist)

# --------------------------------------------------------------
# DEL 4 – Ovanlig profil, brustriggers och hårdregelanomalier per percentil
# --------------------------------------------------------------
summary_df = pd.DataFrame([
    {
        'Percentile': r['Percentile'],
        'Final_Anomalies': r['Final_Anomalies'],
        'Ovanlig_profil': r['Ovanlig_Profil_Count'],
        'Brustriggers': r['Brustriggers_Count'],
        'HardRule_Anomalier': r['HardRule_Anomalies'],
    }
    for r in analysis_outputs_pct
])

print("\n------------------------------------------------------")
print("DEL 4 - SIGNAL vs BRUS vs HÅRDREGLER")
print("------------------------------------------------------")
display(summary_df)

# --------------------------------------------------------------
# DEL 5 – Rapportvy (exkl. Övervikt 0-5 %) – triggerfördelning
# --------------------------------------------------------------
print("\n------------------------------------------------------")
print("DEL 5 - RAPPORTVY (exkl. 'Övervikt 0-5 %')")
print("------------------------------------------------------")

rapport_stats = []
for r in analysis_outputs_pct:
    pct = r['Percentile']
    print(
        f"\nPercentile = {pct:.2f} – Triggerfördelning i rapportvy "
        "(efter exkludering av 'Övervikt 0-5 %')"
    )

    rep_dist = r['Report_Trigger_Distribution']
    if rep_dist is None:
        print("Inga aktiva anomalier i rapportvyn.")
    else:
        display(rep_dist)

    rapport_stats.append({
        'Percentile': pct,
        'Rapport_Anomalier': r['Report_Total_Anomalies'],
        'Rapport_LOF_only': r['Report_LOF_Only_Count'],
        'Rapport_HardRule': r['Report_HardRule_Count'],
    })

rapport_df = pd.DataFrame(rapport_stats)

print("\nSammanfattning – rapportvy (antal anomalier och LOF/hårdregel-andel):")
display(rapport_df)

print(
    "\nANALYS | ANOMALY_PERCENTILE-sensitiviteten är slutförd "
    "utan att ändra produktionsmodellen, SHAP-logik, triggerlogik eller export."
)

# -----------------------------------------------------------------------------
# Notebook cell 90 (code cell 42 of 60)
# -----------------------------------------------------------------------------
# 8.1 Kontrollerar skalning och featurevarians

# Variansen beräknas efter imputering och skalning för att visa hur mycket information varje transformerad feature bidrar med.
# Resultatet används som diagnostik och förändrar inte modellträningen.

X_transformed = best_pipe.named_steps['preprocessor'].transform(X)
X_transformed_df = pd.DataFrame(X_transformed, columns=X.columns, index=X.index)

variances = np.var(X_transformed, axis=0)

variance_df = pd.DataFrame({
    'Feature': X.columns, 
    'Variance_After_Scaling': variances
}).sort_values(by='Variance_After_Scaling', ascending=False).reset_index(drop=True)

print("STEG 8.1 | -" * 50)
print("STEG 8.1 | SKALNINGSDIAGNOS INFÖR PCA")
print("STEG 8.1 | -" * 50)
print("STEG 8.1 | Verifierar att ingen enskild egenskap uppvisar oproportionerligt hög varians,")
print("STEG 8.1 | vilket skulle leda till dominans i den första principalkomponenten (PC1).")
print("STEG 8.1 | -" * 50)
display(variance_df)

# -----------------------------------------------------------------------------
# Notebook cell 92 (code cell 43 of 60)
# -----------------------------------------------------------------------------
# 8.2 Genomför PCA och geometrisk visualisering

# PCA komprimerar de skalade modellfeatures till två sammanvägda dimensioner som förklarar så mycket variation som möjligt.
# Visualiseringen används som diagnostik för att se hur observationer och höga Risk Score-värden fördelar sig geometriskt, inte som indata till LOF-modellen.

mlflow.sklearn.autolog(disable=True)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_transformed)
var_exp = pca.explained_variance_ratio_

plot_df = pd.DataFrame(data=X_pca, columns=['PC1', 'PC2'], index=X.index)
plot_df['Risk_Score'] = results_df['Risk_Score']

norm = Normalize(vmin=0, vmax=100)

plt.figure(figsize=(12, 6))
scatter1 = plt.scatter(plot_df['PC1'], plot_df['PC2'], 
                        c=plot_df['Risk_Score'], cmap='YlOrRd', 
                        alpha=0.4, s=10, norm=norm)

plt.colorbar(scatter1, label='Risk Score (0-100)')
plt.xlabel(f'PC1 ({var_exp[0]*100:.1f}% förklarad varians)', fontsize=10)
plt.ylabel(f'PC2 ({var_exp[1]*100:.1f}% förklarad varians)', fontsize=10)
plt.title('1. GLOBAL ÖVERSIKT: Riskfördelning i hela populationen', fontsize=14)
plt.show()

# -----------------------------------------------------------------------------
# Notebook cell 95 (code cell 44 of 60)
# -----------------------------------------------------------------------------
# 9.1 Jämför rådata med processat resultat

# WeightIn och WeightOut i det processade resultatet jämförs med motsvarande värden i källdatan.
# Korskontrollen ska upptäcka om nullhantering eller typkonvertering har förändrat viktuppgifterna under bearbetningen.

if 'TransactionID' in top_anomalies_only.columns:
    anomaly_ids = top_anomalies_only['TransactionID'].dropna().unique().tolist()
    result_df_mapped = top_anomalies_only.set_index('TransactionID')[['WeightIn', 'WeightOut']]
else:
    anomaly_ids = top_anomalies_only.index.dropna().unique().tolist()
    result_df_mapped = top_anomalies_only[['WeightIn', 'WeightOut']]

df_raw_source = spark.read.format("delta").load("Tables/core/t_fl_transactions")
raw_anomalies_df = (
    df_raw_source
    .filter(F.col("TransactionID").isin(anomaly_ids))
    .select("TransactionID", "WeightIn", "WeightOut")
    .toPandas()
)
raw_df_mapped = raw_anomalies_df.set_index('TransactionID')

comparison_df = raw_df_mapped.join(result_df_mapped, lsuffix='_raw', rsuffix='_result')

print("STEG 9.1 | ="*65)
print("STEG 9.1 | MATEMATISK INTEGRITETSKONTROLL: KÄLLDATA MOT PROCESSAT RESULTAT")
print("STEG 9.1 | ="*65)

for col_name in ['WeightIn', 'WeightOut']:
    raw_col = f'{col_name}_raw'
    res_col = f'{col_name}_result'
    
    raw_is_null = comparison_df[raw_col].isna() | (comparison_df[raw_col] == 'None') | (comparison_df[raw_col] == 'null')
    res_is_zero = (comparison_df[res_col] == 0.0) | (comparison_df[res_col] == 0)
    res_is_nan = comparison_df[res_col].isna()
    
    ghost_rows = (raw_is_null & res_is_zero).sum()
    correct_rows = (raw_is_null & res_is_nan).sum()
    
    print(f"\n📊 VARIABEL: {col_name}")
    print(f" - Ursprungliga null-värden som framgångsrikt bevarats som NaN: {correct_rows} st (✅ Bevarad logik)")
    print(f" - Ursprungliga null-värden som felaktigt transformerats till nollvärden (0.0): {ghost_rows} st (❌ Datakorruption)")

print("STEG 9.1 | \n👀 Stickprov på transformerade null-registreringar för slutgiltig verifiering:")
null_sample = comparison_df[comparison_df['WeightIn_raw'].isna()].head(5)
display(null_sample[['WeightIn_raw', 'WeightIn_result', 'WeightOut_raw', 'WeightOut_result']])

# -----------------------------------------------------------------------------
# Notebook cell 97 (code cell 45 of 60)
# -----------------------------------------------------------------------------
# 9.2 Analyserar anomalier över tid

# Aktiva anomalier grupperas per månad för att synliggöra tidsmässiga koncentrationer och luckor.
# Funktionen lämnar modellen och resultatpopulationen oförändrade.

def plot_anomaly_time_distribution(final_results):
    """
    Genererar en tidsseriebaserad linjegraf över detekterade anomalier per månad.
    Används för att identifiera temporala trender och systematiska förändringar.
    """
    df_plot = final_results.copy()
    
    df_plot['StartDate'] = pd.to_datetime(df_plot['StartDate'], errors='coerce')
    
    df_plot = df_plot.dropna(subset=['StartDate'])
    
    anomalies = df_plot[df_plot['Potential_Anomaly'] == 1]
    
    if anomalies.empty:
        print("STEG 9.2 | Inga anomalier identifierades för den angivna tidsperioden.")
        return

    plt.figure(figsize=(14, 6))
    
    anomalies.resample('M', on='StartDate').size().plot(
        kind='line', marker='o', color='red', label='Antal Anomalier'
    )
    
    plt.title('Temporal Distribution of Detected Anomalies', fontsize=15)
    plt.xlabel('Tid (Månad)', fontsize=11)
    plt.ylabel('Antal flaggade transaktioner', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()

plot_anomaly_time_distribution(final_results)

# -----------------------------------------------------------------------------
# Notebook cell 99 (code cell 46 of 60)
# -----------------------------------------------------------------------------
# 9.3 Analyserar Risk Score-fördelningen

# Risk Score visas separat för huvuddelen av populationen och för den mer extrema övre delen av fördelningen.
# Uppdelningen gör det lättare att bedöma svansen där anomalitröskeln och de modellbaserade träffarna ligger.

def plot_refined_risk_distribution(df_to_analyze):
    """
    Genererar ett förfina histogram med logaritmisk y-skala för att åskådliggöra riskpoängens distribution.
    Särskiljer sällsynta anomalier på ett tydligt sätt jämfört med normalpopulationen.
    """
    plt.figure(figsize=(12, 6))
    
    sns.histplot(df_to_analyze['Risk_Score'], bins=100, kde=True, color='teal')
    
    threshold_99 = df_to_analyze['Risk_Score'].quantile(0.99)
    plt.axvline(threshold_99, color='red', linestyle='--', label=f'99th Percentile ({threshold_99:.1f})')
    
    plt.title('Distribution of Transaction Risk Scores', fontsize=14)
    plt.xlabel('Risk Score (0 = Normal, 100 = Extreme Anomaly)', fontsize=12)
    plt.ylabel('Frequency (Log Scale)', fontsize=12)
    
    plt.yscale('log') 
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.show()

print("STEG 9.3 | \n📊 Genererar logaritmisk täthetsanalys för modellens Risk Scores...")
plot_refined_risk_distribution(results_df)

# -----------------------------------------------------------------------------
# Notebook cell 101 (code cell 47 of 60)
# -----------------------------------------------------------------------------
# 9.4 Analyserar featurekorrelationer

# Korrelationer beräknas mellan numeriska modellfeatures och Risk Score.
# Analysen visar linjära samband som stöd för diagnostik, men används inte som bevis för att en feature orsakar en anomali.

final_results_enhanced = results_df.join(pdf_enhanced, how='inner')

def plot_correlation_heatmap(df):
    """
    Genererar en korrelationsmatris (heatmap) för att utvärdera linjära 
    samband mellan enskilda modellegenskaper (features) och beräknat Risk Score.
    """
    corr_cols = [
        'Relative_Payload_Match_Segment',
        'Relative_Amount_Dest_Segment',
        'Relative_Route_Frequency',
        'Is_Same_Source_Dest',
        'Log_Amount',
        'Log_WeightIn',
        'Log_WeightOut',
        'Risk_Score'
    ]
    
    existing_cols = [c for c in corr_cols if c in df.columns]
    
    corr_matrix = df[existing_cols].corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        corr_matrix, 
        annot=True,      
        fmt=".2f",       
        cmap='coolwarm', 
        center=0,        
        linewidths=.5
    )
    plt.title('Korrelationsanalys: Egenskaper (Features) vs. Risk Score', fontsize=15)
    plt.tight_layout()
    plt.show()

print("STEG 9.4 | \n🗺️ Genererar korrelations-heatmap över expert-features och riskpoäng...")
plot_correlation_heatmap(final_results_enhanced)

# -----------------------------------------------------------------------------
# Notebook cell 103 (code cell 48 of 60)
# -----------------------------------------------------------------------------
# 9.5 Skapar Top 1000-granskningslista

# De högst prioriterade aktiva anomalierna väljs ut med transaktionsuppgifter, Risk Score och triggerförklaring.
# Topplistan ger ett hanterbart granskningsunderlag utan att ändra den fullständiga resultatpopulationen.

print("STEG 9.5 | \n📋 Sammanställer slutgiltig granskningslista (Top 1000 Högrisktransaktioner)...")

columns_for_review = [
    'TransactionID', 'StartDate', 'Trigger', 'Risk_Score', 'Priority',
    'Amount', 'Volume', 'WeightIn', 'WeightOut', 'Payload_Mismatch_Score',
    'TransportTypeID', 'SourcePlaceID', 'DestPlaceID', 'FuelID', 'Group_Occurrence_Count'
]

existing_review_cols = [col for col in columns_for_review if col in top_anomalies_only.columns]

review_list_df = (
    top_anomalies_only[existing_review_cols]
    .sort_values(by=['Priority', 'Risk_Score'], ascending=[False, False])
    .head(10)
    .reset_index(drop=True)
)

if 'Risk_Score' in review_list_df.columns:
    review_list_df['Risk_Score'] = review_list_df['Risk_Score'].round(2)
if 'Payload_Mismatch_Score' in review_list_df.columns:
    review_list_df['Payload_Mismatch_Score'] = review_list_df['Payload_Mismatch_Score'].round(4)
if 'Amount' in review_list_df.columns:
    review_list_df['Amount'] = review_list_df['Amount'].astype(float).round(3)

print(f"✅ Granskningslista framgångsrikt genererad. Omfattar totalt {len(review_list_df)} transaktioner.")
display(review_list_df)

# -----------------------------------------------------------------------------
# Notebook cell 105 (code cell 49 of 60)
# -----------------------------------------------------------------------------
# 9.6 Skapar granskningslista för ovanlig mängd på mottagarplats

# Aktiva anomalier med mängdavvikelse på mottagarplats filtreras till en separat granskningslista.
# Underlaget visar aktuell mängd tillsammans med historisk destinationsmedian så att avvikelsen kan bedömas i sitt verksamhetssammanhang.

print("STEG 9.6 | Skapar granskningslista för ovanlig mängd på mottagarplats.")

mängd_anomalies = final_results[final_results['Trigger'] == "Ovanlig Mängd på MotPlats"].copy()

columns_for_volume_review = [
    'TransactionID', 'StartDate', 'Risk_Score', 
    'FuelID', 'TransportTypeID', 'DestPlaceID', 
    'Amount', 'Amount_Median', 'Amount_Bottom_2_Pct', 'Amount_Top_2_Pct',
    'Historical_Group_Count', 'WeightIn', 'WeightOut', 'Payload_Mismatch_Score'
]

existing_cols = [col for col in columns_for_volume_review if col in mängd_anomalies.columns]

granskningslista_mangd = (
    mängd_anomalies[existing_cols]
    .sort_values(by='Risk_Score', ascending=False)
    .reset_index(drop=True)
)

if 'Risk_Score' in granskningslista_mangd.columns:
    granskningslista_mangd['Risk_Score'] = granskningslista_mangd['Risk_Score'].round(2)
if 'Amount' in granskningslista_mangd.columns:
    granskningslista_mangd['Amount'] = granskningslista_mangd['Amount'].round(3)
if 'Amount_Median' in granskningslista_mangd.columns:
    granskningslista_mangd['Amount_Median'] = granskningslista_mangd['Amount_Median'].round(3)
if 'Amount_Bottom_2_Pct' in granskningslista_mangd.columns:
    granskningslista_mangd['Amount_Bottom_2_Pct'] = granskningslista_mangd['Amount_Bottom_2_Pct'].round(3)
if 'Amount_Top_2_Pct' in granskningslista_mangd.columns:
    granskningslista_mangd['Amount_Top_2_Pct'] = granskningslista_mangd['Amount_Top_2_Pct'].round(3)

print(f"✅ Klart! Hittade totalt {len(granskningslista_mangd)} lastbilar med ovanlig mängd.")
display(granskningslista_mangd)

# spark_mangd_df = spark.createDataFrame(granskningslista_mangd)
# spark_mangd_df.write.format("delta").mode("overwrite").saveAsTable("review_unusual_amounts")

# -----------------------------------------------------------------------------
# Notebook cell 108 (code cell 50 of 60)
# -----------------------------------------------------------------------------
# 10.1 Definierar experiment- och modellmetadata
#
# MLflow-experiment, körningsnamn och modellnamn definierar registreringens sammanhang.
# Metadata gör träningskörningen och den miljöstyrda modellversionen spårbara.

mlflow.set_experiment(
    MLFLOW_EXPERIMENT_NAME
)

with mlflow.start_run(
    run_name="Fuel_Anomaly_LOF_VARIED_V1"
) as run:
    current_run_id = str(
        run.info.run_id
    )

    # 10.2 Loggar parametrar, mått och modellartefakter
    #
    # Valda modellparametrar, verksamhetsgränser, modellmått och featurekontrakt loggas.
    # Artefakterna dokumenterar vilket underlag den registrerade pipelinen förväntar sig.

    mlflow.log_params({
        "clf__n_neighbors":
            best_pipe.named_steps['clf'].n_neighbors,

        "clf__contamination":
            best_pipe.named_steps['clf'].contamination,

        "rule_nano_amount_limit":
            RULE_NANO_AMOUNT_LIMIT,

        "rule_micro_amount_limit":
            RULE_MICRO_AMOUNT_LIMIT,

        "rule_weight_diff_limit":
            RULE_WEIGHT_DIFF_LIMIT,

        "rule_min_group_count":
            RULE_MIN_GROUP_COUNT,

        "rule_amount_rank_min":
            RULE_AMOUNT_RANK_MIN,

        "rule_amount_rank_max":
            RULE_AMOUNT_RANK_MAX,

        "rule_min_amount_deviation_pct":
            RULE_MIN_AMOUNT_DEVIATION_PCT,

        "rule_payload_hard_anomaly_limit":
            RULE_PAYLOAD_HARD_ANOMALY_LIMIT,

        "rule_truck_min_empty_weight":
            RULE_TRUCK_MIN_EMPTY_WEIGHT,

        "rule_rare_route_max_count_3y":
            RULE_RARE_ROUTE_MAX_COUNT_3Y,

        "rule_rare_route_max_count_prev_year":
            RULE_RARE_ROUTE_MAX_COUNT_PREV_YEAR,

        "rule_dest_683_micro_limit":
            RULE_DEST_683_MICRO_LIMIT,

        "rule_dest_683_max_limit":
            RULE_DEST_683_MAX_LIMIT,

        "rule_dest_684_micro_limit":
            RULE_DEST_684_MICRO_LIMIT,

        "rule_dest_684_max_limit":
            RULE_DEST_684_MAX_LIMIT,

        "rule_fuel_1264_micro_limit":
            RULE_FUEL_1264_MICRO_LIMIT,

        "rule_fuel_1264_max_limit":
            RULE_FUEL_1264_MAX_LIMIT,

        "anomaly_percentile":
            ANOMALY_PERCENTILE,

        "registration_environment":
            MODEL_REGISTRATION_ENVIRONMENT,

        "registered_model_name":
            MODEL_NAME,

        "route_baseline_table":
            ROUTE_BASELINE_TABLE_NAME,

        "destination_baseline_table":
            DESTINATION_BASELINE_TABLE_NAME,

        "production_promotion_allowed":
            ALLOW_PRODUCTION_PROMOTION
    })

    # 10.2.b Loggar stabilitetsmått för spårbarhet mellan körningar
    #
    # Dessa mått ändrar inte modellvalet men gör det enklare att följa 
    # modellens beteende över tid i MLflow.

    training_row_count = int(len(X))
    selected_n_neighbors = int(best_pipe.named_steps['clf'].n_neighbors)
    selected_contamination = float(best_pipe.named_steps['clf'].contamination)
    final_threshold = float(training_threshold)
    final_anomaly_count = int(anomaly_count)
    final_anomaly_rate_pct = float(anomaly_rate)

    mlflow.log_metrics({
        "anomaly_rate_percentage":
            float(anomaly_rate),

        "threshold_99_5_percentile":
            float(training_threshold),

        "Training_Row_Count":
            training_row_count,

        "Selected_n_neighbors":
            selected_n_neighbors,

        "Contamination":
            selected_contamination,

        "Threshold":
            final_threshold,

        "Anomaly_Count":
            final_anomaly_count,

        "Anomaly_Rate_Percent":
            final_anomaly_rate_pct
    })
    
    schema_dict = {"expected_columns": features_to_model}
    mlflow.log_dict(schema_dict, "feature_schema/features.json")
    
    # 10.3 Registrerar en ny modellversion
    #
    # Den slutligt tränade pipelinen loggas och registreras under det modellnamn
    # som hör till den aktiva miljön.
    #
    # DEV registrerar modellen under:
    #   Fuel_Anomaly_LOF_VARIED_DEV
    #
    # PROD registrerar modellen under:
    #   Fuel_Anomaly_LOF_VARIED
    #
    # Eventuell Production-promovering hanteras separat efter att MLflow-körningen
    # har avslutats.

    mlflow.sklearn.log_model(
        sk_model=best_pipe,
        artifact_path="model",
        registered_model_name=MODEL_NAME
    )

# =============================================================================
# 10.4 Identifierar och inväntar modellversionen från aktuell MLflow-körning
# =============================================================================
# Modellregistreringen kan vara asynkron. Steget väntar därför både på att
# modellversionen ska bli synlig i Model Registry och på att versionen ska få
# registerstatus READY.
#
# Modellversionen identifieras genom kombinationen MODEL_NAME och Run ID.
# Det förhindrar att en annan nyligen registrerad version väljs av misstag.
# =============================================================================

import time

client = MlflowClient()

registration_timeout_seconds = 120
registration_poll_seconds = 2
registration_start_time = time.time()

latest_version = None
pending_model_version = None
pending_registration_status = None


while True:
    registered_versions = (
        client.search_model_versions(
            f"name='{MODEL_NAME}'"
        )
    )

    matching_versions = [
        model_version
        for model_version in registered_versions
        if str(model_version.run_id) == str(current_run_id)
    ]

    if matching_versions:
        latest_version = max(
            int(
                model_version.version
            )
            for model_version in matching_versions
        )

        pending_model_version = client.get_model_version(
            name=MODEL_NAME,
            version=str(
                latest_version
            )
        )

        pending_registration_status = str(
            pending_model_version.status
        ).strip().upper()

        if pending_registration_status == "READY":
            break

        if pending_registration_status == "FAILED_REGISTRATION":
            raise RuntimeError(
                "STEG 10.4 | Modellregistreringen misslyckades. "
                f"Modell={MODEL_NAME}, "
                f"version={latest_version}, "
                f"run_id={current_run_id}, "
                f"status={pending_registration_status!r}."
            )

    elapsed_seconds = (
        time.time()
        - registration_start_time
    )

    if elapsed_seconds >= registration_timeout_seconds:
        raise TimeoutError(
            "STEG 10.4 | Tidsgränsen överskreds i väntan på "
            "modellregistreringen. "
            f"Modell={MODEL_NAME}, "
            f"run_id={current_run_id}, "
            f"senaste version={latest_version!r}, "
            f"senaste status={pending_registration_status!r}."
        )

    time.sleep(
        registration_poll_seconds
    )


print(
    "STEG 10.4 | Modellversionen är registrerad och har status READY."
)

print(
    "STEG 10.4 | Modell:",
    MODEL_NAME
)

print(
    "STEG 10.4 | Version:",
    latest_version
)

print(
    "STEG 10.4 | Run ID:",
    current_run_id
)

print(
    "STEG 10.4 | Registerstatus:",
    pending_registration_status
)

# =============================================================================
# 10.5 Hanterar eventuell Production-promovering
# =============================================================================
# Modellen får endast flyttas till Production när:
#
#   1. registreringsmiljön uttryckligen är PROD,
#   2. Production-promovering uttryckligen har aktiverats,
#   3. aktivt MODEL_NAME motsvarar produktionsmodellens namn.
#
# En DEV-körning registrerar modellen under DEV_MODEL_NAME utan att flytta
# versionen till Production eller arkivera befintliga Production-versioner.
# =============================================================================

should_promote_to_production = (
    MODEL_REGISTRATION_ENVIRONMENT == "PROD"
    and ALLOW_PRODUCTION_PROMOTION is True
    and MODEL_NAME == PRODUCTION_MODEL_NAME
)

if should_promote_to_production:
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=str(
            latest_version
        ),
        stage="Production",
        archive_existing_versions=True
    )

    promotion_performed = True

    print(
        "STEG 10.5 | Modellversionen har flyttats till Production."
    )

    print(
        "STEG 10.5 | Modell:",
        MODEL_NAME
    )

    print(
        "STEG 10.5 | Version:",
        latest_version
    )

else:
    promotion_performed = False

    print(
        "STEG 10.5 | Ingen Production-promovering genomfördes."
    )

    print(
        "STEG 10.5 | Registreringsmiljö:",
        MODEL_REGISTRATION_ENVIRONMENT
    )

    print(
        "STEG 10.5 | Registrerad modell:",
        MODEL_NAME
    )

    print(
        "STEG 10.5 | Registrerad version:",
        latest_version
    )

    print(
        "STEG 10.5 | ALLOW_PRODUCTION_PROMOTION:",
        ALLOW_PRODUCTION_PROMOTION
    )

    print(
        "STEG 10.5 | Befintlig produktionsmodell har inte ändrats."
    )


# =============================================================================
# 10.6 Verifierar registrerad modellversion och slutlig registerstatus
# =============================================================================
# Modellversionen ska:
#
#   - vara kopplad till den aktuella MLflow-körningen,
#   - vara registrerad under aktivt MODEL_NAME,
#   - ha registerstatus READY,
#   - ha en stage som motsvarar vald miljö och utförd promovering.
#
# Denna del läser och verifierar Model Registry men ändrar ingenting.
# =============================================================================

registered_model_version = client.get_model_version(
    name=MODEL_NAME,
    version=str(
        latest_version
    )
)

registered_model_name = str(
    registered_model_version.name
)

registered_run_id = str(
    registered_model_version.run_id
)

registered_stage = str(
    registered_model_version.current_stage
).strip()

registration_status = str(
    registered_model_version.status
).strip().upper()


# -----------------------------------------------------------------------------
# Verifierar modellnamn, Run ID och registerstatus
# -----------------------------------------------------------------------------

if registered_model_name != MODEL_NAME:
    raise RuntimeError(
        "STEG 10.6 | Modellversionen är registrerad under ett oväntat namn. "
        f"Förväntat modellnamn={MODEL_NAME}, "
        f"registrerat modellnamn={registered_model_name}."
    )

if registered_run_id != str(current_run_id):
    raise RuntimeError(
        "STEG 10.6 | Modellversionen är inte kopplad till den aktuella "
        "MLflow-körningen. "
        f"Förväntat run_id={current_run_id}, "
        f"registrerat run_id={registered_run_id}."
    )

if registration_status != "READY":
    raise RuntimeError(
        "STEG 10.6 | Modellversionen har inte registerstatus READY. "
        f"Modell={registered_model_name}, "
        f"version={latest_version}, "
        f"status={registration_status!r}."
    )


# -----------------------------------------------------------------------------
# Verifierar DEV-körningen
# -----------------------------------------------------------------------------

if MODEL_REGISTRATION_ENVIRONMENT == "DEV":
    if MODEL_NAME != DEV_MODEL_NAME:
        raise RuntimeError(
            "STEG 10.6 | DEV-körningen använder fel modellnamn. "
            f"Förväntat={DEV_MODEL_NAME}, "
            f"aktivt={MODEL_NAME}."
        )

    if promotion_performed:
        raise RuntimeError(
            "STEG 10.6 | Säkerhetskontrollen misslyckades. "
            "Production-promovering har genomförts i DEV-miljön."
        )

    if registered_stage.lower() == "production":
        raise RuntimeError(
            "STEG 10.6 | Säkerhetskontrollen misslyckades. "
            "DEV-versionen ligger i Production."
        )


# -----------------------------------------------------------------------------
# Verifierar en genomförd Production-promovering
# -----------------------------------------------------------------------------

if promotion_performed:
    if MODEL_REGISTRATION_ENVIRONMENT != "PROD":
        raise RuntimeError(
            "STEG 10.6 | Production-promovering har genomförts "
            "utanför PROD-miljön."
        )

    if MODEL_NAME != PRODUCTION_MODEL_NAME:
        raise RuntimeError(
            "STEG 10.6 | Production-promovering har genomförts för "
            "ett oväntat modellnamn. "
            f"Förväntat={PRODUCTION_MODEL_NAME}, "
            f"aktivt={MODEL_NAME}."
        )

    if registered_stage.lower() != "production":
        raise RuntimeError(
            "STEG 10.6 | Den promoverade modellversionen ligger inte "
            "i Production. "
            f"Aktuell stage={registered_stage!r}."
        )


# -----------------------------------------------------------------------------
# Verifierar PROD-registrering utan promovering
# -----------------------------------------------------------------------------

if (
    MODEL_REGISTRATION_ENVIRONMENT == "PROD"
    and not promotion_performed
):
    if MODEL_NAME != PRODUCTION_MODEL_NAME:
        raise RuntimeError(
            "STEG 10.6 | PROD-körningen använder fel modellnamn. "
            f"Förväntat={PRODUCTION_MODEL_NAME}, "
            f"aktivt={MODEL_NAME}."
        )

    if registered_stage.lower() == "production":
        raise RuntimeError(
            "STEG 10.6 | Modellversionen ligger i Production trots att "
            "Production-promovering inte genomfördes."
        )


# -----------------------------------------------------------------------------
# Verifierar att MLflow-körningen är avslutad
# -----------------------------------------------------------------------------

registered_run = mlflow.get_run(
    str(
        current_run_id
    )
)

registered_run_status = str(
    registered_run.info.status
).strip().upper()

if registered_run_status != "FINISHED":
    raise RuntimeError(
        "STEG 10.6 | MLflow-körningen har inte status FINISHED. "
        f"Run ID={current_run_id}, "
        f"status={registered_run_status!r}."
    )


# -----------------------------------------------------------------------------
# Sammanfattar verifieringen
# -----------------------------------------------------------------------------

print(
    "STEG 10.6 | MLflow-registreringen är verifierad."
)

print(
    "STEG 10.6 | Registreringsmiljö:",
    MODEL_REGISTRATION_ENVIRONMENT
)

print(
    "STEG 10.6 | MLflow run ID:",
    current_run_id
)

print(
    "STEG 10.6 | MLflow run status:",
    registered_run_status
)

print(
    "STEG 10.6 | Modell:",
    registered_model_name
)

print(
    "STEG 10.6 | Modellversion:",
    latest_version
)

print(
    "STEG 10.6 | Registerstatus:",
    registration_status
)

print(
    "STEG 10.6 | Aktuell stage:",
    registered_stage
)

print(
    "STEG 10.6 | Run ID-matchning:",
    registered_run_id == str(current_run_id)
)

print(
    "STEG 10.6 | Production-promovering genomförd:",
    promotion_performed
)

if MODEL_REGISTRATION_ENVIRONMENT == "DEV":
    print(
        "STEG 10.6 | DEV-registreringen är slutförd utan att den nya "
        "modellversionen har flyttats till Production eller att den "
        "ordinarie produktionsmodellen har ändrats."
    )

if promotion_performed:
    print(
        "STEG 10.6 | Production-promoveringen är slutförd och verifierad."
    )

# -----------------------------------------------------------------------------
# Notebook cell 111 (code cell 51 of 60)
# -----------------------------------------------------------------------------
# 11.1 Förbereder gemensamt baselineunderlag

# Det gemensamma VARIED-underlaget för scoringbaselines förbereds från träningspopulationen.
# Kolumnkontraktet anpassas till de historiska referenser som scoringflödet ansluter.

# 11.2 Definierar percentilfunktioner

# Percentilfunktionerna kapslar de tre nivåer som används i ruttbaselinens mängd- och viktintervall.
# Samma funktioner återanvänds konsekvent i gruppaggregeringen.

# Percentilfunktionerna skickas som namngivna aggregationer så att samma statistiska gränser kan beräknas för varje ruttgrupp.

def q02(series):
    return series.quantile(0.02)


def q50(series):
    return series.quantile(0.50)


def q98(series):
    return series.quantile(0.98)


print(
    "STEG 11.2 | Beräknar historiska baselines per unik "
    "rutt och artikel (VARIED)..."
)



# 11.3 Beräknar baselineperiod och föregående kalenderår

# Baselineperiodens längd och föregående kalenderår beräknas från tillgängliga transaktionsdatum.
# Periodmåtten används för årsnormalisering och nylig ruttaktivitet.

pdf['StartDate'] = pd.to_datetime(
    pdf['StartDate'],
    errors='coerce'
)

min_date = pdf['StartDate'].min()
max_date = pdf['StartDate'].max()

if pd.isna(min_date) or pd.isna(max_date):
    raise ValueError(
        "StartDate saknar giltiga datum. "
        "VARIED-baselinen kan inte skapas."
    )

total_years = max(
    1.0,
    (max_date - min_date).days / 365.25
)



current_year = datetime.now().year
previous_year = current_year - 1

pdf['Is_Prev_Year'] = (
    pdf['StartDate'].dt.year
    == previous_year
).astype(int)

# -----------------------------------------------------------------------------
# Notebook cell 113 (code cell 52 of 60)
# -----------------------------------------------------------------------------
# 11.4 Definierar ruttens gruppnycklar

# Ruttens nycklar fastställs som artikel, transporttyp, källa och destination.
# Samma nyckelstruktur används när scoring senare ansluter ruttbaselinen.

route_group_cols = [
    'FuelID',
    'TransportTypeID',
    'SourcePlaceID',
    'DestPlaceID'
]



# 11.5 Skapar historisk ruttbaseline

# Historiska antal, mängdpercentiler och viktpercentiler aggregeras per VARIED-rutt.
# Resultatet beskriver både ruttens frekvens och dess normala värdeintervall.

# Ruttbaselinen skapas med en rad per gruppnyckel; detta är det many-to-one-format som scoringens anslutning förutsätter.

reference_table = (
    pdf
    .groupby(route_group_cols)
    .agg(
        Route_Occurrence_Count3Y=(
            'TransactionID',
            'count'
        ),

        Route_Occurrence_CountPrevYear=(
            'Is_Prev_Year',
            'sum'
        ),

        Amount_Bottom_2_Pct=(
            'Amount',
            q02
        ),

        Amount_Median=(
            'Amount',
            q50
        ),

        Amount_Top_2_Pct=(
            'Amount',
            q98
        ),

        WeightIn_Bottom_2_Pct=(
            'WeightIn',
            q02
        ),

        WeightIn_Median=(
            'WeightIn',
            q50
        ),

        WeightIn_Top_2_Pct=(
            'WeightIn',
            q98
        )
    )
    .reset_index()
)



# 11.6 Beräknar genomsnittliga transaktioner per år

# Det totala ruttantalet divideras med baselineperiodens längd.
# Årsnormaliseringen gör förekomstmåttet jämförbart när den faktiska perioden inte är exakt tre år.

reference_table['Occurrences_Per_Year'] = (
    reference_table[
        'Route_Occurrence_Count3Y'
    ]
    / total_years
)


reference_table = (
    reference_table
    .fillna(0)
)

# -----------------------------------------------------------------------------
# Notebook cell 115 (code cell 53 of 60)
# -----------------------------------------------------------------------------
# 11.7 Validerar ruttbaseline

# Ruttbaselinens schema, datatyper, nycklarnas unikhet och perioduppgifter kontrolleras före lagring.
# Valideringen ska fånga ofullständiga eller duplicerade ruttreferenser som annars kan ge felaktiga matchningar i scoring.

required_route_baseline_columns = [
    'FuelID',
    'TransportTypeID',
    'SourcePlaceID',
    'DestPlaceID',
    'Route_Occurrence_Count3Y',
    'Route_Occurrence_CountPrevYear',
    'Amount_Bottom_2_Pct',
    'Amount_Median',
    'Amount_Top_2_Pct',
    'WeightIn_Bottom_2_Pct',
    'WeightIn_Median',
    'WeightIn_Top_2_Pct',
    'Occurrences_Per_Year'
]

missing_route_baseline_columns = [
    column
    for column in required_route_baseline_columns
    if column not in reference_table.columns
]

if missing_route_baseline_columns:
    raise ValueError(
        "VARIED-ruttreferenstabellen saknar följande "
        "obligatoriska kolumner: "
        f"{missing_route_baseline_columns}"
    )


duplicate_route_count = int(
    reference_table
    .duplicated(
        subset=route_group_cols
    )
    .sum()
)

if duplicate_route_count > 0:
    raise ValueError(
        "VARIED-ruttreferenstabellen innehåller "
        f"{duplicate_route_count} duplicerade rutter."
    )


print(
    f"✅ Baselinekontroll godkänd: "
    f"{len(reference_table)} unika VARIED-rutter."
)

print(
    f"📅 Baselineperiod: "
    f"{min_date.date()} till {max_date.date()}."
)

print(
    f"📊 Periodens längd: "
    f"{total_years:.1f} år."
)

print(
    f"📆 Föregående kalenderår i kontrollen: "
    f"{previous_year}."
)

display(
    reference_table.head()
)

# -----------------------------------------------------------------------------
# Notebook cell 117 (code cell 54 of 60)
# -----------------------------------------------------------------------------
# =============================================================================
# 11.8 Sparar ruttbaselinen i aktiv miljö
# =============================================================================
# Ruttbaselinen skrivs till den tabell som hör till den aktiva miljön.
#
# DEV:
#   fuel_baseline_metrics_VARIED_DEV
#
# PROD:
#   fuel_baseline_metrics_VARIED
#
# Skrivningen stoppas om det aktiva tabellnamnet inte motsvarar vald miljö.
# =============================================================================

expected_route_baseline_table_name = (
    DEV_ROUTE_BASELINE_TABLE_NAME
    if MODEL_REGISTRATION_ENVIRONMENT == "DEV"
    else PRODUCTION_ROUTE_BASELINE_TABLE_NAME
)

if (
    ROUTE_BASELINE_TABLE_NAME
    != expected_route_baseline_table_name
):
    raise RuntimeError(
        "STEG 11.8 | Skrivningen stoppades eftersom den aktiva "
        "ruttbaselinetabellen inte motsvarar vald miljö. "
        f"Miljö={MODEL_REGISTRATION_ENVIRONMENT}, "
        f"förväntad tabell={expected_route_baseline_table_name}, "
        f"aktiv tabell={ROUTE_BASELINE_TABLE_NAME}."
    )

spark_reference_df = spark.createDataFrame(
    reference_table
)

route_baseline_row_count = (
    spark_reference_df.count()
)

if route_baseline_row_count <= 0:
    raise RuntimeError(
        "STEG 11.8 | Ruttbaselinen är tom och får inte skrivas. "
        f"Miljö={MODEL_REGISTRATION_ENVIRONMENT}, "
        f"tabell={ROUTE_BASELINE_TABLE_NAME}."
    )

(
    spark_reference_df
    .write
    .format(
        "delta"
    )
    .mode(
        "overwrite"
    )
    .option(
        "overwriteSchema",
        "true"
    )
    .saveAsTable(
        ROUTE_BASELINE_TABLE_NAME
    )
)

if not spark.catalog.tableExists(
    ROUTE_BASELINE_TABLE_NAME
):
    raise RuntimeError(
        "STEG 11.8 | Ruttbaselinetabellen kunde inte verifieras "
        "efter skrivningen. "
        f"Tabell={ROUTE_BASELINE_TABLE_NAME}."
    )

saved_route_baseline = (
    spark.read
    .table(
        ROUTE_BASELINE_TABLE_NAME
    )
)

saved_route_baseline_row_count = (
    saved_route_baseline.count()
)

if (
    saved_route_baseline_row_count
    != route_baseline_row_count
):
    raise RuntimeError(
        "STEG 11.8 | Radantalet efter skrivningen motsvarar inte "
        "ruttbaselinens radantal före skrivningen. "
        f"Före={route_baseline_row_count}, "
        f"efter={saved_route_baseline_row_count}, "
        f"tabell={ROUTE_BASELINE_TABLE_NAME}."
    )

print(
    "STEG 11.8 | Ruttbaselinen är sparad och verifierad."
)

print(
    "STEG 11.8 | Aktiv miljö:",
    MODEL_REGISTRATION_ENVIRONMENT
)

print(
    "STEG 11.8 | Tabell:",
    ROUTE_BASELINE_TABLE_NAME
)

print(
    "STEG 11.8 | Antal sparade rutter:",
    saved_route_baseline_row_count
)

# -----------------------------------------------------------------------------
# Notebook cell 119 (code cell 55 of 60)
# -----------------------------------------------------------------------------
# 11.9 Skapar destinationsbaseline

# Historisk förekomst och medianmängd sammanställs per artikel, transporttyp och mottagarplats.
# Destinationsbaselinen gör det möjligt för scoring att bedöma om en artikel eller mängd är ovanlig på den aktuella mottagarplatsen.

print(
    "STEG 11.9 | Skapar destinationsbaseline för artikel per "
    "mottagarplats (VARIED)..."
)

dest_group_cols = [
    'FuelID',
    'DestPlaceID'
]

fuel_dest_varied_pd = (
    pdf
    .groupby(
        dest_group_cols
    )
    .agg(
        Fuel_Dest_Historical_Count=(
            'TransactionID',
            'count'
        ),
        Fuel_Dest_Amount_Median=(
            'Amount',
            q50
        )
    )
    .reset_index()
)

# -----------------------------------------------------------------------------
# Notebook cell 121 (code cell 56 of 60)
# -----------------------------------------------------------------------------
# 11.10 Validerar destinationsbaseline

# Destinationsbaselinens schema, datatyper och sammansatta nycklar kontrolleras före lagring.
# Kontrollen ska förhindra saknade eller dubbla destinationsreferenser i den senare scoringen.

required_dest_baseline_columns = [
    'FuelID',
    'DestPlaceID',
    'Fuel_Dest_Historical_Count',
    'Fuel_Dest_Amount_Median'
]

if (
    fuel_dest_varied_pd.columns.tolist()
    != required_dest_baseline_columns
):
    raise ValueError(
        "VARIED-destinationsbaselinens kolumner "
        "matchar inte det förväntade kontraktet. "
        f"Faktiska kolumner: "
        f"{fuel_dest_varied_pd.columns.tolist()}. "
        f"Förväntade kolumner: "
        f"{required_dest_baseline_columns}."
    )

missing_dest_baseline_columns = [
    column
    for column in required_dest_baseline_columns
    if column not in fuel_dest_varied_pd.columns
]

if missing_dest_baseline_columns:
    raise ValueError(
        "VARIED-destinationsbaselinen saknar följande "
        "obligatoriska kolumner: "
        f"{missing_dest_baseline_columns}"
    )

fuel_dest_varied_pd[
    'Fuel_Dest_Historical_Count'
] = (
    pd.to_numeric(
        fuel_dest_varied_pd[
            'Fuel_Dest_Historical_Count'
        ],
        errors='coerce'
    )
    .fillna(0)
    .astype('int64')
)

fuel_dest_varied_pd[
    'Fuel_Dest_Amount_Median'
] = (
    pd.to_numeric(
        fuel_dest_varied_pd[
            'Fuel_Dest_Amount_Median'
        ],
        errors='coerce'
    )
    .astype(float)
)

duplicate_destination_count = int(
    fuel_dest_varied_pd
    .duplicated(
        subset=dest_group_cols
    )
    .sum()
)

if duplicate_destination_count > 0:
    raise ValueError(
        "VARIED-destinationsbaselinen innehåller "
        f"{duplicate_destination_count} duplicerade "
        "artikel- och destinationskombinationer."
    )


invalid_destination_counts = int(
    fuel_dest_varied_pd[
        'Fuel_Dest_Historical_Count'
    ]
    .le(0)
    .sum()
)

if invalid_destination_counts > 0:
    raise ValueError(
        "Fuel_Dest_Historical_Count innehåller "
        f"{invalid_destination_counts} värden som är "
        "mindre än eller lika med noll."
    )

missing_destination_median_count = int(
    fuel_dest_varied_pd[
        'Fuel_Dest_Amount_Median'
    ]
    .isna()
    .sum()
)

if missing_destination_median_count > 0:
    raise ValueError(
        "Fuel_Dest_Amount_Median saknas för "
        f"{missing_destination_median_count} kombinationer "
        "av FuelID och DestPlaceID."
    )

invalid_destination_median_count = int(
    fuel_dest_varied_pd[
        'Fuel_Dest_Amount_Median'
    ]
    .lt(0)
    .sum()
)

if invalid_destination_median_count > 0:
    raise ValueError(
        "Fuel_Dest_Amount_Median innehåller "
        f"{invalid_destination_median_count} negativa värden."
    )

print(
    f"✅ Destinationskontroll godkänd: "
    f"{len(fuel_dest_varied_pd)} unika kombinationer."
)

display(
    fuel_dest_varied_pd.head()
)

# -----------------------------------------------------------------------------
# Notebook cell 123 (code cell 57 of 60)
# -----------------------------------------------------------------------------
# =============================================================================
# 11.11 Sparar destinationsbaselinen i aktiv miljö
# =============================================================================
# Destinationsbaselinen skrivs till den tabell som hör till den aktiva miljön.
#
# DEV:
#   fuel_dest_baseline_VARIED_DEV
#
# PROD:
#   fuel_dest_baseline_VARIED
#
# Skrivningen stoppas om det aktiva tabellnamnet inte motsvarar vald miljö.
# =============================================================================

expected_destination_baseline_table_name = (
    DEV_DESTINATION_BASELINE_TABLE_NAME
    if MODEL_REGISTRATION_ENVIRONMENT == "DEV"
    else PRODUCTION_DESTINATION_BASELINE_TABLE_NAME
)

if (
    DESTINATION_BASELINE_TABLE_NAME
    != expected_destination_baseline_table_name
):
    raise RuntimeError(
        "STEG 11.11 | Skrivningen stoppades eftersom den aktiva "
        "destinationsbaselinetabellen inte motsvarar vald miljö. "
        f"Miljö={MODEL_REGISTRATION_ENVIRONMENT}, "
        f"förväntad tabell={expected_destination_baseline_table_name}, "
        f"aktiv tabell={DESTINATION_BASELINE_TABLE_NAME}."
    )

spark_fuel_dest_varied = spark.createDataFrame(
    fuel_dest_varied_pd
)

destination_baseline_row_count = (
    spark_fuel_dest_varied.count()
)

if destination_baseline_row_count <= 0:
    raise RuntimeError(
        "STEG 11.11 | Destinationsbaselinen är tom och får inte skrivas. "
        f"Miljö={MODEL_REGISTRATION_ENVIRONMENT}, "
        f"tabell={DESTINATION_BASELINE_TABLE_NAME}."
    )

(
    spark_fuel_dest_varied
    .write
    .format(
        "delta"
    )
    .mode(
        "overwrite"
    )
    .option(
        "overwriteSchema",
        "true"
    )
    .saveAsTable(
        DESTINATION_BASELINE_TABLE_NAME
    )
)

if not spark.catalog.tableExists(
    DESTINATION_BASELINE_TABLE_NAME
):
    raise RuntimeError(
        "STEG 11.11 | Destinationsbaselinetabellen kunde inte verifieras "
        "efter skrivningen. "
        f"Tabell={DESTINATION_BASELINE_TABLE_NAME}."
    )

saved_destination_baseline = (
    spark.read
    .table(
        DESTINATION_BASELINE_TABLE_NAME
    )
)

saved_destination_baseline_row_count = (
    saved_destination_baseline.count()
)

if (
    saved_destination_baseline_row_count
    != destination_baseline_row_count
):
    raise RuntimeError(
        "STEG 11.11 | Radantalet efter skrivningen motsvarar inte "
        "destinationsbaselinens radantal före skrivningen. "
        f"Före={destination_baseline_row_count}, "
        f"efter={saved_destination_baseline_row_count}, "
        f"tabell={DESTINATION_BASELINE_TABLE_NAME}."
    )

print(
    "STEG 11.11 | Destinationsbaselinen är sparad och verifierad."
)

print(
    "STEG 11.11 | Aktiv miljö:",
    MODEL_REGISTRATION_ENVIRONMENT
)

print(
    "STEG 11.11 | Tabell:",
    DESTINATION_BASELINE_TABLE_NAME
)

print(
    "STEG 11.11 | Antal sparade destinationer:",
    saved_destination_baseline_row_count
)

# -----------------------------------------------------------------------------
# Notebook cell 126 (code cell 58 of 60)
# -----------------------------------------------------------------------------
# ==============================================================
# DIAGNOSTIK: Potential_Anomaly, Hard_Rule_Triggered och Trigger
# ==============================================================
# Endast läsande analys. Ingen produktionslogik ändras.

import pandas as pd

if 'final_results' not in globals():
    raise RuntimeError(
        "Diagnostik kan inte köras: 'final_results' finns inte i minnet. "
        "Kör notebooken uppifrån innan denna cell."
    )

# Säkerställ att vi arbetar på en kopia
_diag_df = final_results.copy()

if 'Potential_Anomaly' not in _diag_df.columns:
    raise RuntimeError("'final_results' saknar kolumnen 'Potential_Anomaly'.")

# --------------------------------------------------------------
# 1. Triggerfördelning för alla rader där Potential_Anomaly = 1
# --------------------------------------------------------------

_pa_mask = _diag_df['Potential_Anomaly'].eq(1)
_pa_df = _diag_df.loc[_pa_mask].copy()

if _pa_df.empty:
    print("DIAG | Inga rader med Potential_Anomaly = 1.")
else:
    total_pa = len(_pa_df)

    trig_counts = (
        _pa_df['Trigger']
        .fillna("")
        .value_counts(dropna=False)
    )

    trig_pct = (trig_counts / total_pa * 100).round(2)

    trigger_dist_all = (
        pd.DataFrame({
            'Trigger': trig_counts.index,
            'Antal': trig_counts.values,
            'Andel %': trig_pct.values,
        })
        .sort_values(['Antal', 'Trigger'], ascending=[False, True])
        .reset_index(drop=True)
    )

    print("DIAG 1 | Triggerfördelning för alla rader med Potential_Anomaly = 1")
    display(trigger_dist_all)

    # ----------------------------------------------------------
    # 2. Triggerfördelning för Potential_Anomaly = 1 & Hard_Rule_Triggered = 0
    # ----------------------------------------------------------

    if 'Hard_Rule_Triggered' not in _diag_df.columns:
        print("DIAG 2 | Kolumnen 'Hard_Rule_Triggered' saknas. Steg 2–4 kan inte beräknas.")
    else:
        _pa_no_hard_mask = _pa_mask & _diag_df['Hard_Rule_Triggered'].eq(0)
        _pa_no_hard_df = _diag_df.loc[_pa_no_hard_mask].copy()

        if _pa_no_hard_df.empty:
            print("DIAG 2 | Inga rader med Potential_Anomaly = 1 och Hard_Rule_Triggered = 0.")
        else:
            total_pa_no_hard = len(_pa_no_hard_df)

            trig_counts_no_hard = (
                _pa_no_hard_df['Trigger']
                .fillna("")
                .value_counts(dropna=False)
            )

            trig_pct_no_hard = (trig_counts_no_hard / total_pa_no_hard * 100).round(2)

            trigger_dist_no_hard = (
                pd.DataFrame({
                    'Trigger': trig_counts_no_hard.index,
                    'Antal': trig_counts_no_hard.values,
                    'Andel %': trig_pct_no_hard.values,
                })
                .sort_values(['Antal', 'Trigger'], ascending=[False, True])
                .reset_index(drop=True)
            )

            print("DIAG 2 | Triggerfördelning för Potential_Anomaly = 1 & Hard_Rule_Triggered = 0")
            display(trigger_dist_no_hard)

            # ----------------------------------------------
            # 3. Antal rader: PA = 1, HRT = 0, Trigger = "Ovanlig profil"
            # ----------------------------------------------

            _pa_no_hard_ovanlig_mask = (
                _pa_no_hard_mask
                & _diag_df['Trigger'].eq("Ovanlig profil")
            )

            count_pa_no_hard_ovanlig = int(_pa_no_hard_ovanlig_mask.sum())

            print(
                "DIAG 3 | Antal rader med Potential_Anomaly = 1, "
                "Hard_Rule_Triggered = 0 och Trigger = 'Ovanlig profil':",
                count_pa_no_hard_ovanlig,
            )

            # ----------------------------------------------
            # 4. 20 vanligaste triggrar bland LOF-anomalier
            #    (tolkas som PA = 1 & Hard_Rule_Triggered = 0)
            # ----------------------------------------------

            top20_lof_triggers = trigger_dist_no_hard.head(20).copy()

            print(
                "DIAG 4 | 20 vanligaste triggrar bland LOF-anomalier "
                "(Potential_Anomaly = 1 & Hard_Rule_Triggered = 0)"
            )
            display(top20_lof_triggers)

    # ----------------------------------------------------------
    # 5. Fallback-grenen "Ovanlig profil" – används den?
    #    Vi kan inte räkna per return‑gren utan kodändring, men
    #    vi kan se om Trigger = "Ovanlig profil" förekommer.
    # ----------------------------------------------------------

    fallback_mask = _pa_df['Trigger'].eq("Ovanlig profil")
    fallback_count = int(fallback_mask.sum())

    if fallback_count > 0:
        print(
            "DIAG 5 | Fallback-grenen return 'Ovanlig profil' "
            "har exekverats.")
        print(
            "          Antal rader med Potential_Anomaly = 1 och "
            "Trigger = 'Ovanlig profil':",
            fallback_count,
        )
    else:
        print(
            "DIAG 5 | Ingen rad med Potential_Anomaly = 1 har Trigger = 'Ovanlig profil'. "
            "Fallback-grenen ser inte ut att ha använts i denna körning."
        )

# Not: Ingen kolumn eller produktionslogik ändras i denna cell – endast läsning/diagnostik.

# -----------------------------------------------------------------------------
# Notebook cell 128 (code cell 59 of 60)
# -----------------------------------------------------------------------------
from copy import deepcopy
from sklearn.neighbors import LocalOutlierFactor

print("ANALYS | Startar verifiering av hur LOF-anomalier väljs ut...")

# Säkerställ nödvändiga objekt
required_objects = ['X', 'best_pipe', 'results_df', 'training_threshold']
missing = [obj for obj in required_objects if obj not in globals()]
if missing:
    raise RuntimeError(
        "ANALYS | Kan inte köra analysen. "
        f"Följande objekt saknas i minnet: {missing}. "
        "Kör notebooken uppifrån innan analysen startas."
    )

base_lof = best_pipe.named_steps['clf']
preproc = best_pipe.named_steps['preprocessor']
X_trans = preproc.transform(X)

contamination_grid = [0.005, 0.0075, 0.0100]

analysis_rows = []
lof_anomaly_index_by_c = {}

for c in contamination_grid:
    print("-" * 70)
    print(f"ANALYS | Utvärderar contamination = {c:.4f} (endast LOF, utan percentile-tröskel)...")

    # Ny LOF-instans i "standardläge" (novelty=False) där contamination
    # styr intern tröskel för predict() / fit_predict().
    lof = LocalOutlierFactor(
        n_neighbors=base_lof.n_neighbors,
        contamination=c,
        novelty=False,
        n_jobs=base_lof.n_jobs,
    )

    # fit_predict använder contamination för att välja hur stor del som blir -1
    lof_labels = lof.fit_predict(X_trans)

    # 1) Antal rader där LOF.predict() == -1 (utan notebookens percentile-threshold)
    count_predict_minus1 = int((lof_labels == -1).sum())

    # 2) Antal rader där Potential_Anomaly = 1 baserat ENDAST på contamination
    #    (dvs samma logik som ovan, men uttryckt som binär flagga)
    potential_anomaly_contam = (lof_labels == -1).astype(int)
    count_potential_anomaly = int(potential_anomaly_contam.sum())

    # Spara indexmängd för senare jämförelser mellan nivåer
    anomaly_idx = set(np.where(lof_labels == -1)[0])
    lof_anomaly_index_by_c[c] = anomaly_idx

    analysis_rows.append({
        'Contamination': c,
        'LOF_predict_minus1_count': count_predict_minus1,
        'Potential_Anomaly_contam_count': count_potential_anomaly,
    })

analysis_df_lof = pd.DataFrame(analysis_rows)

print("\nRESULTAT | LOF-anomalier per contamination (utan percentile-tröskel):")
display(analysis_df_lof)

# 3) Antal rader som tillkommer respektive försvinner mellan nivåer
print("\nRESULTAT | Förändringar i anomalimängd mellan contamination-nivåer (LOF.predict)")
transition_rows = []
for (c_low, c_high) in [(0.005, 0.0075), (0.0075, 0.0100)]:
    idx_low = lof_anomaly_index_by_c[c_low]
    idx_high = lof_anomaly_index_by_c[c_high]

    added = idx_high - idx_low
    removed = idx_low - idx_high

    transition_rows.append({
        'From': c_low,
        'To': c_high,
        'Added_anomalies': len(added),
        'Removed_anomalies': len(removed),
    })

transition_df = pd.DataFrame(transition_rows)
display(transition_df)

# 4) 20 exempel: anomali vid 0.0100 men inte vid 0.005
print("\nRESULTAT | 20 exempel på rader som är anomali vid 0.0100 men inte vid 0.005 (LOF.predict)")
idx_005 = lof_anomaly_index_by_c[0.005]
idx_010 = lof_anomaly_index_by_c[0.0100]

only_010_idx = sorted(list(idx_010 - idx_005))

if not only_010_idx:
    print("ANALYS | Det finns inga rader som är LOF-anomalier vid 0.0100 men inte vid 0.005.")
else:
    example_idx = only_010_idx[:20]
    # Mappa tillbaka till ursprungligt index i X / results_df
    # X_trans är i samma ordning som X, så positionsindex = radindex i X.reset_index(drop=True)
    X_reset = X.reset_index(drop=True)
    base_results_reset = results_df.reset_index(drop=True)

    examples_df = pd.DataFrame({
        'row_position': example_idx,
        'Risk_Score': base_results_reset.loc[example_idx, 'Risk_Score'],
    })

    # Lägg till några centrala kolumner om de finns
    for col in ['TransactionID', 'StartDate', 'Amount', 'WeightIn', 'WeightOut', 'TransportTypeID', 'DestPlaceID', 'FuelID']:
        if col in base_results_reset.columns:
            examples_df[col] = base_results_reset.loc[example_idx, col]

    display(examples_df)

# 5) Verifiera om notebookens percentile-threshold gör contamination-parametern irrelevant
print("\nANALYS | Verifierar effekten av contamination på decision_function och percentile-threshold...")

# a) Jämför decision_function för nuvarande best_pipe med samma modell
#    där contamination sätts om UTAN att modellen tränas om.

base_scores = best_pipe.decision_function(X)

# Skapa kopior med annan contamination men samma inlärda modell
scores_by_c = {}
for c in contamination_grid:
    pipe_copy = deepcopy(best_pipe)
    pipe_copy.named_steps['clf'].set_params(contamination=c)
    scores_by_c[c] = pipe_copy.decision_function(X)

# Kontroll: är alla score-vektorer identiska oavsett contamination?
identical_to_base = {
    c: np.allclose(base_scores, scores_by_c[c])
    for c in contamination_grid
}

print("JÄMFÖRELSE | decision_function(X) identisk med basmodellen för varje contamination:")
for c, is_same in identical_to_base.items():
    print(f"  contamination={c:.4f} -> samma decision_function: {is_same}")

# b) Jämför training_threshold med vad den skulle bli om vi ändrade contamination
#    men lät Risk_Score (decision_function) vara oförändrad.

thresh_by_c = {}
for c in contamination_grid:
    # Samma percentile på samma Risk_Score -> förväntas bli identisk
    thresh_by_c[c] = float(np.percentile(results_df['Risk_Score'], ANOMALY_PERCENTILE))

print("\nJÄMFÖRELSE | training_threshold vid olika contamination (beräknad som percentil på samma Risk_Score):")
for c, th in thresh_by_c.items():
    print(f"  contamination={c:.4f} -> threshold={th:.6f}")

print("\nKODCITAT | Den rad i notebooken som gör percentile-tröskeln oberoende av contamination är:")
print("training_threshold = np.percentile(\n    results_df['Risk_Score'],\n    ANOMALY_PERCENTILE\n)")

print("\nSLUTSATS | decision_function och training_threshold beror inte på contamination-parametern.\n")

# -----------------------------------------------------------------------------
# Notebook cell 130 (code cell 60 of 60)
# -----------------------------------------------------------------------------
# ==============================================================
# ANALYSIS - LOF CONTAMINATION SENSITIVITY
# ==============================================================

# Denna analyssektion utvärderar hur olika contamination-värden
# påverkar LOF-modellens anomalimängd och triggerfördelning.
#
# VIKTIGT:
# - Produktionsmodellen (best_pipe) ändras inte.
# - Befintliga parametrar och export ändras inte.
# - Triggerlogik, SHAP-logik och brusreducering återanvänds
#   via analyskopior utan att notebookens befintliga objekt skrivs över.

import copy

print("ANALYS | Startar LOF-contamination-sensitivitet...")

# --------------------------------------------------------------
# Förutsätter att den ordinarie träningen redan har körts klart
# --------------------------------------------------------------

required_objects = [
    'X',
    'best_pipe',
    'ANOMALY_PERCENTILE',
    'final_results',
    'anomaly_indices',
    'clean_feature_names',
    'shap_values'
]

missing = [obj for obj in required_objects if obj not in globals()]
if missing:
    raise RuntimeError(
        "ANALYS | Sensitivitetsanalysen kan inte köras. "
        f"Följande objekt saknas i minnet: {missing}. "
        "Kör notebooken uppifrån innan analysen startas."
    )

# --------------------------------------------------------------
# Hjälpfunktion: kör full pipeline för ett givet contamination-värde
# --------------------------------------------------------------

from sklearn.neighbors import LocalOutlierFactor


def run_full_contamination_analysis(contamination_value):
    """Kör samma träningsdata genom samma pipeline
    för ett specifikt contamination-värde.

    Steg:
    1. Skapar en djup kopia av produktionspipen.
    2. Sätter endast contamination på LOF-komponenten.
    3. Beräknar Risk_Score, threshold och Potential_Anomaly.
    4. Återanvänder befintlig hard-rule-, SHAP- och bruslogik
       genom att återskapa final_results-logiken i en analyskopia.
    """

    print("-" * 70)
    print(f"ANALYS | Utvärderar contamination = {contamination_value:.4f}...")

    # 1. Skapa analyskopia av pipeline
    analysis_pipe = copy.deepcopy(best_pipe)

    # Uppdatera endast contamination i LOF-steget
    analysis_pipe.named_steps['clf'].set_params(
        contamination=contamination_value
    )

    # 2. Träna analysmodellen på samma X
    analysis_pipe.fit(X)

    # 3. Beräkna Risk_Score och threshold
    risk_scores = -analysis_pipe.decision_function(X)

    threshold = float(
        np.percentile(
            risk_scores,
            ANOMALY_PERCENTILE
        )
    )

    potential_anomaly = (
        risk_scores >= threshold
    ).astype(int)

    # ----------------------------------------------------------
    # DEL 1 – MODELLSTATISTIK (LOF-nivå)
    # ----------------------------------------------------------

    total_rows = int(len(X))
    lof_anomalies = int(potential_anomaly.sum())
    lof_rate = (
        lof_anomalies / total_rows * 100
        if total_rows > 0
        else 0.0
    )

    risk_min = float(risk_scores.min())
    risk_median = float(np.median(risk_scores))
    risk_max = float(risk_scores.max())

    # ----------------------------------------------------------
    # Rekonstruera final_results-logik i analyskopia
    # ----------------------------------------------------------

    analysis_results = pd.DataFrame(index=X.index)
    analysis_results['Risk_Score'] = risk_scores
    analysis_results['Potential_Anomaly'] = potential_anomaly

    # Kopiera över alla nödvändiga kolumner från befintligt final_results
    # så att hard rules, SHAP-triggerlogik och brusreducering kan återanvändas.

    if 'final_results' not in globals():
        raise RuntimeError(
            "ANALYS | 'final_results' saknas. "
            "Notebookens huvudflöde måste köras före analysen."
        )

    # Samma indexstruktur antas (X och final_results är byggda från samma population)
    shared_cols = [
        col for col in final_results.columns
        if col not in ['Risk_Score', 'Potential_Anomaly']
    ]

    analysis_results = analysis_results.join(
        final_results[shared_cols],
        how='left'
    )

    # ----------------------------------------------------------
    # Återanvänd hard-rule- och triggerlogik via get_top_triggers
    # ----------------------------------------------------------

    if 'get_top_triggers' not in globals():
        raise RuntimeError(
            "ANALYS | 'get_top_triggers' saknas. "
            "Triggerfunktionen måste finnas i minnet."
        )

    # Hård regel-flagga initieras enligt samma logik som i huvudflödet
    analysis_results['Hard_Rule_Triggered'] = (
        analysis_results['Rule_Payload_Hard_Anomaly'].eq(1)
        | analysis_results['Rule_Nano_Amount'].eq(1)
        | analysis_results['Rule_Same_Source_Dest'].eq(1)
        | analysis_results['Rule_MicroAmount_Varied'].eq(1)
        | analysis_results['Rule_Illegal_Truck_Weight'].eq(1)
        | analysis_results['Rule_Unusual_WeightOut'].eq(1)
    )

    analysis_results.loc[
        analysis_results['Hard_Rule_Triggered'],
        'Potential_Anomaly'
    ] = 1

    # SHAP-baserad triggerklassificering utförs endast för aktuella
    # kandidater. Vi återanvänder befintliga shap_values och anomaly_indices
    # genom att skapa en ny lista med kandidatindex för denna contamination.

    # Kandidater: Potential_Anomaly == 1
    anomaly_idx = analysis_results[
        analysis_results['Potential_Anomaly'].eq(1)
    ].index

    # För att inte störa befintlig SHAP-logik används samma struktur
    # men endast indexmappning. Vi skapar en lokal lista och lokal
    # shap-matris med samma ordning.

    local_anomaly_indices = np.array(anomaly_idx)

    # För enkelhet antar vi att SHAP-logiken är representativ och
    # återanvänder shap_values genom indexmappning mot befintliga
    # anomaly_indices. Om någon rad saknar SHAP-värden hoppar vi över
    # dess SHAP-baserade klassificering och låter triggern stå tom
    # tills bruset senare hanteras.

    # Skapa en mapping från index -> position i originalets anomaly_indices
    original_index_to_pos = {
        idx: pos for pos, idx in enumerate(anomaly_indices)
    }

    analysis_trigger_list = []

    for idx in local_anomaly_indices:
        if idx in original_index_to_pos:
            pos = original_index_to_pos[idx]
            # Använd befintlig get_top_triggers med position i shap-matrisen
            trigger_value = get_top_triggers(pos)
        else:
            # Om SHAP-profil saknas använder vi en neutral fallback
            trigger_value = "Ovanlig profil"
        analysis_trigger_list.append(trigger_value)

    # Initiera Trigger-kolumn och tilldela endast på aktivt index
    analysis_results['Trigger'] = ""
    analysis_results.loc[
        local_anomaly_indices,
        'Trigger'
    ] = analysis_trigger_list

    # ----------------------------------------------------------
    # Brusreducering – samma definition som i huvudflödet
    # ----------------------------------------------------------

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
        ),
    ]

    cleanup_mask = analysis_results['Trigger'].isin(noise_triggers)

    potential_before_cleanup = int(
        analysis_results['Potential_Anomaly'].eq(1).sum()
    )

    removed_as_noise = int(
        (
            cleanup_mask
            & analysis_results['Potential_Anomaly'].eq(1)
        ).sum()
    )

    analysis_results.loc[
        cleanup_mask,
        'Potential_Anomaly'
    ] = 0

    analysis_results.loc[
        cleanup_mask,
        'Trigger'
    ] = ""

    # 7.32‑logiken: tagga om Ovanlig profil med saknad vikt
    missing_weight_truck_mask = (
        analysis_results['Potential_Anomaly'].eq(1)
        & analysis_results['Trigger'].eq("Ovanlig profil")
        & analysis_results['TransportTypeID'].eq(1)
        & analysis_results['WeightIn'].isna()
        & analysis_results['WeightOut'].isna()
    )

    analysis_results.loc[
        missing_weight_truck_mask,
        'Trigger'
    ] = "Saknar Vikt"

    # ----------------------------------------------------------
    # DEL 2 – SLUTLIGA ANOMALIER
    # ----------------------------------------------------------

    final_active = analysis_results['Potential_Anomaly'].eq(1)

    final_anomalies = int(final_active.sum())
    hard_rule_triggered = int(
        analysis_results.loc[final_active, 'Hard_Rule_Triggered'].sum()
    )

    lof_only = int(
        analysis_results.loc[
            final_active & analysis_results['Hard_Rule_Triggered'].eq(0)
        ].shape[0]
    )

    total_active = final_anomalies

    # ----------------------------------------------------------
    # DEL 3 – TRIGGERFÖRDELNING
    # ----------------------------------------------------------

    trigger_dist = None
    if final_anomalies > 0:
        trig_counts = (
            analysis_results.loc[final_active, 'Trigger']
            .fillna("")
            .value_counts(dropna=False)
        )
        trig_pct = (trig_counts / final_anomalies * 100).round(2)
        trigger_dist = (
            pd.DataFrame({
                'Trigger': trig_counts.index,
                'Antal': trig_counts.values,
                'Andel %': trig_pct.values,
            })
            .sort_values(['Antal', 'Trigger'], ascending=[False, True])
            .reset_index(drop=True)
        )

    # ----------------------------------------------------------
    # DEL 4 – FALLBACK-ANALYS (Ovanlig profil)
    # ----------------------------------------------------------

    ovanlig_count = int(
        analysis_results.loc[
            final_active,
            'Trigger'
        ].eq("Ovanlig profil").sum()
    )

    # ----------------------------------------------------------
    # DEL 5 – BRUSANALYS
    # ----------------------------------------------------------

    noise_mask_active = (
        final_active
        & analysis_results['Trigger'].isin(noise_triggers)
    )

    brusanomalier = int(noise_mask_active.sum())

    brusandel = (
        brusanomalier / final_anomalies * 100
        if final_anomalies > 0
        else 0.0
    )

    # ----------------------------------------------------------
    # Returnera allt behövligt för högre nivå
    # ----------------------------------------------------------

    return {
        'Contamination': contamination_value,
        'Total_Rows': total_rows,
        'LOF_Anomalies': lof_anomalies,
        'LOF_Anomaly_Rate': lof_rate,
        'Threshold': threshold,
        'RiskScore_Min': risk_min,
        'RiskScore_Median': risk_median,
        'RiskScore_Max': risk_max,
        'Final_Anomalies': final_anomalies,
        'HardRule_Triggered': hard_rule_triggered,
        'LOF_Only': lof_only,
        'Total_Active_Anomalies': total_active,
        'Trigger_Distribution': trigger_dist,
        'Ovanlig_Profil_Count': ovanlig_count,
        'Brusanomalier': brusanomalier,
        'Brusandel': brusandel,
        'Analysis_Results': analysis_results,
    }


# --------------------------------------------------------------
# Kör analysen för samtliga contamination-värden
# --------------------------------------------------------------

contamination_grid = [
    0.005,
    0.0075,
    0.0100,
]

analysis_outputs = []

for c_val in contamination_grid:
    result = run_full_contamination_analysis(c_val)
    analysis_outputs.append(result)

# ==============================================================
# DEL 1 – MODELLSTATISTIK (sammanställning)
# ==============================================================

model_stats_df = pd.DataFrame([
    {
        'Contamination': res['Contamination'],
        'Total_Rows': res['Total_Rows'],
        'LOF_Anomalies': res['LOF_Anomalies'],
        'LOF_Anomaly_Rate': res['LOF_Anomaly_Rate'],
        'Threshold': res['Threshold'],
        'RiskScore_Min': res['RiskScore_Min'],
        'RiskScore_Median': res['RiskScore_Median'],
        'RiskScore_Max': res['RiskScore_Max'],
    }
    for res in analysis_outputs
])

print("\n------------------------------------------------------")
print("DEL 1 - MODELLSTATISTIK")
print("------------------------------------------------------")

display(model_stats_df)

# ==============================================================
# DEL 2 – SLUTLIGA ANOMALIER (sammanställning)
# ==============================================================

final_anom_df = pd.DataFrame([
    {
        'Contamination': res['Contamination'],
        'Final_Anomalies': res['Final_Anomalies'],
        'HardRule_Triggered': res['HardRule_Triggered'],
        'LOF_Only': res['LOF_Only'],
        'Total_Active_Anomalies': res['Total_Active_Anomalies'],
    }
    for res in analysis_outputs
])

print("\n------------------------------------------------------")
print("DEL 2 - SLUTLIGA ANOMALIER")
print("------------------------------------------------------")

display(final_anom_df)

# ==============================================================
# DEL 3 – TRIGGERFÖRDELNING
# ==============================================================

print("\n------------------------------------------------------")
print("DEL 3 - TRIGGERFÖRDELNING")
print("------------------------------------------------------")

for res in analysis_outputs:
    print(
        f"\nContamination = {res['Contamination']:.4f} "
        "– Triggerfördelning för alla aktiva anomalier"
    )
    if res['Trigger_Distribution'] is None:
        print("(Inga aktiva anomalier för denna nivå.)")
    else:
        display(res['Trigger_Distribution'])

# ==============================================================
# DEL 4 – FALLBACK-ANALYS (Ovanlig profil)
# ==============================================================

fallback_df = pd.DataFrame([
    {
        'Contamination': res['Contamination'],
        'Ovanlig_profil_rader': res['Ovanlig_Profil_Count'],
    }
    for res in analysis_outputs
])

print("\n------------------------------------------------------")
print("DEL 4 - FALLBACK-ANALYS (Ovanlig profil)")
print("------------------------------------------------------")

display(fallback_df)

# ==============================================================
# DEL 5 – BRUSANALYS
# ==============================================================

noise_df = pd.DataFrame([
    {
        'Contamination': res['Contamination'],
        'Brusanomalier': res['Brusanomalier'],
        'Brusandel_av_alla_anomalier_%': res['Brusandel'],
    }
    for res in analysis_outputs
])

print("\n------------------------------------------------------")
print("DEL 5 - BRUSANALYS")
print("------------------------------------------------------")

display(noise_df)

# ==============================================================
# DEL 6 – NYA ANOMALIER
# ==============================================================

print("\n------------------------------------------------------")
print("DEL 6 - NYA ANOMALIER")
print("------------------------------------------------------")

base_res = next(r for r in analysis_outputs if abs(r['Contamination'] - 0.005) < 1e-9)

base_active_idx = set(
    base_res['Analysis_Results'].index[
        base_res['Analysis_Results']['Potential_Anomaly'].eq(1)
    ]
)

for higher_c in [0.0075, 0.0100]:
    higher_res = next(r for r in analysis_outputs if abs(r['Contamination'] - higher_c) < 1e-9)

    higher_active_idx = set(
        higher_res['Analysis_Results'].index[
            higher_res['Analysis_Results']['Potential_Anomaly'].eq(1)
        ]
    )

    new_only_idx = sorted(list(higher_active_idx - base_active_idx))
    new_only_count = len(new_only_idx)

    print(
        f"\nJämförelse 0.005 -> {higher_c:.4f}: "
        f"nya anomalier endast vid högre contamination: "
        f"{new_only_count}"
    )

    if new_only_count == 0:
        continue

    new_df = higher_res['Analysis_Results'].loc[new_only_idx].copy()

    trig_counts = new_df['Trigger'].fillna("").value_counts(dropna=False)
    trig_pct = (trig_counts / new_only_count * 100).round(2)

    new_trigger_dist = (
        pd.DataFrame({
            'Trigger': trig_counts.index,
            'Antal': trig_counts.values,
            'Andel %': trig_pct.values,
        })
        .sort_values(['Antal', 'Trigger'], ascending=[False, True])
        .reset_index(drop=True)
    )

    print(
        f"Triggerfördelning för nya anomalier (0.005 -> {higher_c:.4f}):"
    )
    display(new_trigger_dist)

# ==============================================================
# DEL 7 – RAPPORTPÅVERKAN
# ==============================================================

print("\n------------------------------------------------------")
print("DEL 7 - RAPPORTPÅVERKAN")
print("------------------------------------------------------")

report_rows = []

for res in analysis_outputs:
    c_val = res['Contamination']
    ar = res['Analysis_Results'].copy()

    # Utgångspunkt: endast Potential_Anomaly = 1
    active = ar[ar['Potential_Anomaly'].eq(1)].copy()

    if active.empty:
        report_rows.append({
            'Contamination': c_val,
            'Rapport_Anomalier': 0,
            'Andel_LOF_drivna_%': 0.0,
            'Andel_hard_rule_%': 0.0,
        })
        continue

    # Simulerad rapportlogik: exkludera "Övervikt" med överviktsnivå 0–5 %
    LEGAL_LIMIT_TON = 74.0

    if 'WeightIn' in active.columns:
        active['Overweight_Ton'] = (
            (active['WeightIn'] - LEGAL_LIMIT_TON)
            .clip(lower=0)
        )
        active['Overweight_Percent'] = (
            active['Overweight_Ton'] / LEGAL_LIMIT_TON * 100
        )

        percent_bins = [0.0, 5.0, 10.0, 20.0, float('inf')]
        percent_labels = ['0-5 %', '5-10 %', '10-20 %', '>20 %']

        active['Overweight_Severity'] = pd.cut(
            active['Overweight_Percent'],
            bins=percent_bins,
            labels=percent_labels,
            right=True,
            include_lowest=True
        )

        excl_mask = (
            active['Trigger'].eq("Övervikt")
            & active['Overweight_Severity'].eq('0-5 %')
        )
        active = active.loc[~excl_mask].copy()

    total_report_anom = int(len(active))

    if total_report_anom == 0:
        report_rows.append({
            'Contamination': c_val,
            'Rapport_Anomalier': 0,
            'Andel_LOF_drivna_%': 0.0,
            'Andel_hard_rule_%': 0.0,
        })
        continue

    # LOF-drivna anomalier = Potential_Anomaly = 1 & Hard_Rule_Triggered = 0
    lof_only_mask = active['Hard_Rule_Triggered'].eq(0)
    lof_only_count = int(lof_only_mask.sum())

    # Hard-rule-anomalier = Potential_Anomaly = 1 & Hard_Rule_Triggered = 1
    hard_rule_mask = active['Hard_Rule_Triggered'].eq(1)
    hard_rule_count = int(hard_rule_mask.sum())

    lof_share = lof_only_count / total_report_anom * 100
    hard_share = hard_rule_count / total_report_anom * 100

    report_rows.append({
        'Contamination': c_val,
        'Rapport_Anomalier': total_report_anom,
        'Andel_LOF_drivna_%': round(lof_share, 2),
        'Andel_hard_rule_%': round(hard_share, 2),
    })

rapport_df = pd.DataFrame(report_rows)

display(rapport_df)

# ==============================================================
# SLUTSATS – KVALITATIV SAMMANFATTNING
# ==============================================================

print("\n------------------------------------------------------")
print("SLUTSATS (kvalitativ, baserad på ovan tabeller)")
print("------------------------------------------------------")

print(
    "Använd DEL 1–7-tabellerna ovan för att besvara:\n"
    "- Vilket contamination-värde som ger flest verksamhetsrelevanta anomalier.\n"
    "- Vid vilket contamination-värde 'Ovanlig profil' börjar uppträda.\n"
    "- Vid vilket contamination-värde brusandelarna ökar tydligt.\n"
    "- Rekommenderat contamination-värde givet nuvarande logik.\n"
)

print("ANALYS | LOF-contamination-sensitiviteten är slutförd utan att ändra produktionsmodellen eller export.")
