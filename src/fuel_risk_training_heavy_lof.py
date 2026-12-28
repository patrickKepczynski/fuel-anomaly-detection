# =============================================================================
# Fuel Transaction Anomaly Detection — extracted Python/PySpark source
#
# Source notebook : notebooks/A_fuel_risk_training_HEAVY_LOF.ipynb
# Code cells      : 51 (preserved in original notebook order)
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
#   `Fuel_Anomaly_Detection`; production model `Fuel_Anomaly_LOF_HEAVY` (DEV
#   model `Fuel_Anomaly_LOF_HEAVY_DEV`); writes baseline Delta tables
#   `fuel_baseline_metrics_HEAVY` and `fuel_dest_baseline_HEAVY` (DEV variants
#   configured in code).
#
# Notebook-only instructions / behavior:
# - Cells must run top-to-bottom in the Fabric notebook with variables and
#   objects kept in the notebook kernel.
# - `display(...)` calls, MLflow run-widget output and inline validation
#   checkpoints rely on the notebook runtime.
# - Original Markdown step instructions remain in the source notebook.
#
# Python dependencies: pyspark, pandas, numpy, scikit-learn, shap, mlflow, joblib, matplotlib, seaborn
# =============================================================================

# -----------------------------------------------------------------------------
# Notebook cell 3 (code cell 1 of 51)
# -----------------------------------------------------------------------------
# 1.1 Importerar bibliotek, konfigurerar träning och definierar HEAVY-konstanter

# Bibliotek för Spark, pandas, numeriska beräkningar, visualisering, LOF, SHAP och MLflow görs tillgängliga.
# Importerna samlar de tekniska beroenden som används genom hela HEAVY-träningen.

from datetime import datetime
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


pd.set_option(
    "display.max_columns",
    None
)

pd.set_option(
    "display.width",
    200
)

np.random.seed(
    42
)


LOOKBACK_YEARS = 3

HEAVY_TRANSPORT_TYPE_IDS = [
    2,
    3
]


# MODELLKONFIGURATION

TARGET_CONTAMINATION = 0.005

ANOMALY_PERCENTILE = (
    100.0
    * (
        1.0
        - TARGET_CONTAMINATION
    )
)


GRIDSEARCH_NEIGHBORS = [10, 20, 40, 80, 120, 200, 300]

GRIDSEARCH_CV_FOLDS = 3

RANDOM_STATE = 42


# AFFÄRSKONSTANTER

RULE_NANO_AMOUNT_LIMIT = 0.005

RULE_MICRO_AMOUNT_LIMIT = 0.05

RULE_WEIGHT_DIFF_LIMIT = 0.01

RULE_MIN_GROUP_COUNT = 50

RULE_AMOUNT_RANK_MIN = 0.02

RULE_AMOUNT_RANK_MAX = 0.98

RULE_RARE_ROUTE_MAX_COUNT_3Y = 20

RULE_RARE_ROUTE_MAX_COUNT_PREV_YEAR = 2

RULE_MIN_VOLUME_DEVIATION_PCT = 0.50


RULE_HEAVY_MICRO_LIMIT = 5.0
RULE_PAYLOAD_HARD_ANOMALY_LIMIT = 0.05
RULE_DEST_683_MICRO_LIMIT = 0.02
RULE_DEST_683_MAX_LIMIT = 5.0
RULE_DEST_684_MICRO_LIMIT = 0.05
RULE_DEST_684_MAX_LIMIT = 1.0
RULE_FUEL_1264_MICRO_LIMIT = 0.01
RULE_FUEL_1264_MAX_LIMIT = 2.0


FEATURES_TO_MODEL = [
    "Log_WeightIn",
    "Log_WeightOut",
    "Log_Amount",
    "Relative_Payload_Match_Segment",
    "Relative_Dest_Frequency",
    "Relative_Amount_Dest_Segment",
    "Relative_Route_Frequency",
    "Relative_Amount_Route_Segment",
    "Is_Same_Source_Dest"
]


# =============================================================================
# MODELLREGISTRERING
# =============================================================================
# MODEL_REGISTRATION_ENVIRONMENT styr vilket registrerat modellnamn som används.
#
# Tillåtna värden:
#   DEV  = utveckling, test och hyperparameteroptimering
#   PROD = kontrollerad registrering mot produktionsmodellens namn
#
# DEV är säker standard. Valet PROD innebär inte i sig att en modellversion
# flyttas till Production. Promovering kräver även ett separat uttryckligt val.
# =============================================================================

MODEL_REGISTRATION_ENVIRONMENT = "PROD"

ALLOWED_MODEL_REGISTRATION_ENVIRONMENTS = {
    "DEV",
    "PROD"
}

MODEL_REGISTRATION_ENVIRONMENT = (
    str(MODEL_REGISTRATION_ENVIRONMENT)
    .strip()
    .upper()
)

if (
    MODEL_REGISTRATION_ENVIRONMENT
    not in ALLOWED_MODEL_REGISTRATION_ENVIRONMENTS
):
    raise ValueError(
        "STEG 1.1 | Ogiltig MODEL_REGISTRATION_ENVIRONMENT. "
        f"Tillåtna värden="
        f"{sorted(ALLOWED_MODEL_REGISTRATION_ENVIRONMENTS)}, "
        f"angivet värde={MODEL_REGISTRATION_ENVIRONMENT!r}."
    )


# -----------------------------------------------------------------------------
# Registrerade modellnamn
# -----------------------------------------------------------------------------

PRODUCTION_MODEL_NAME = (
    "Fuel_Anomaly_LOF_HEAVY"
)

DEV_MODEL_NAME = (
    "Fuel_Anomaly_LOF_HEAVY_DEV"
)


# -----------------------------------------------------------------------------
# Aktivt modellnamn
# -----------------------------------------------------------------------------
# Befintlig kod längre ned i notebooken kan fortsätta använda MODEL_NAME.
# Det aktiva värdet härleds centralt från vald registreringsmiljö.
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
# Baselinetabellerna följer samma miljö som modellregistreringen.
#
# DEV-körningar skriver till separata DEV-tabeller och kan därför inte skriva
# över de tabeller som används av den ordinarie produktionsscoringen.
#
# Befintlig kod längre ned i notebooken kan fortsätta använda arbetsvariablerna
# ROUTE_BASELINE_TABLE_NAME och DESTINATION_BASELINE_TABLE_NAME.
# -----------------------------------------------------------------------------


# Produktionsresurser

PRODUCTION_ROUTE_BASELINE_TABLE_NAME = (
    "fuel_baseline_metrics_HEAVY"
)

PRODUCTION_DESTINATION_BASELINE_TABLE_NAME = (
    "fuel_dest_baseline_HEAVY"
)


# DEV-resurser

DEV_ROUTE_BASELINE_TABLE_NAME = (
    "fuel_baseline_metrics_HEAVY_DEV"
)

DEV_DESTINATION_BASELINE_TABLE_NAME = (
    "fuel_dest_baseline_HEAVY_DEV"
)



# Aktiva tabellnamn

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

if not PRODUCTION_ROUTE_BASELINE_TABLE_NAME:
    raise ValueError(
        "STEG 1.1 | PRODUCTION_ROUTE_BASELINE_TABLE_NAME saknas."
    )

if not PRODUCTION_DESTINATION_BASELINE_TABLE_NAME:
    raise ValueError(
        "STEG 1.1 | PRODUCTION_DESTINATION_BASELINE_TABLE_NAME saknas."
    )

if not DEV_ROUTE_BASELINE_TABLE_NAME:
    raise ValueError(
        "STEG 1.1 | DEV_ROUTE_BASELINE_TABLE_NAME saknas."
    )

if not DEV_DESTINATION_BASELINE_TABLE_NAME:
    raise ValueError(
        "STEG 1.1 | DEV_DESTINATION_BASELINE_TABLE_NAME saknas."
    )

if (
    DEV_ROUTE_BASELINE_TABLE_NAME
    == PRODUCTION_ROUTE_BASELINE_TABLE_NAME
):
    raise ValueError(
        "STEG 1.1 | DEV- och PROD-ruttbaselinetabellerna "
        "får inte ha samma namn."
    )

if (
    DEV_DESTINATION_BASELINE_TABLE_NAME
    == PRODUCTION_DESTINATION_BASELINE_TABLE_NAME
):
    raise ValueError(
        "STEG 1.1 | DEV- och PROD-destinationsbaselinetabellerna "
        "får inte ha samma namn."
    )

if MODEL_REGISTRATION_ENVIRONMENT == "DEV":
    if ROUTE_BASELINE_TABLE_NAME != DEV_ROUTE_BASELINE_TABLE_NAME:
        raise ValueError(
            "STEG 1.1 | DEV-miljön använder fel ruttbaselinetabell."
        )

    if (
        DESTINATION_BASELINE_TABLE_NAME
        != DEV_DESTINATION_BASELINE_TABLE_NAME
    ):
        raise ValueError(
            "STEG 1.1 | DEV-miljön använder fel "
            "destinationsbaselinetabell."
        )

if MODEL_REGISTRATION_ENVIRONMENT == "PROD":
    if (
        ROUTE_BASELINE_TABLE_NAME
        != PRODUCTION_ROUTE_BASELINE_TABLE_NAME
    ):
        raise ValueError(
            "STEG 1.1 | PROD-miljön använder fel ruttbaselinetabell."
        )

    if (
        DESTINATION_BASELINE_TABLE_NAME
        != PRODUCTION_DESTINATION_BASELINE_TABLE_NAME
    ):
        raise ValueError(
            "STEG 1.1 | PROD-miljön använder fel "
            "destinationsbaselinetabell."
        )

if not PRODUCTION_MODEL_NAME:
    raise ValueError(
        "STEG 1.1 | PRODUCTION_MODEL_NAME saknas."
    )

if not DEV_MODEL_NAME:
    raise ValueError(
        "STEG 1.1 | DEV_MODEL_NAME saknas."
    )

if DEV_MODEL_NAME == PRODUCTION_MODEL_NAME:
    raise ValueError(
        "STEG 1.1 | DEV_MODEL_NAME och PRODUCTION_MODEL_NAME "
        "får inte vara identiska."
    )

if not MODEL_NAME:
    raise ValueError(
        "STEG 1.1 | Aktivt MODEL_NAME saknas."
    )

if (
    MODEL_REGISTRATION_ENVIRONMENT == "DEV"
    and MODEL_NAME != DEV_MODEL_NAME
):
    raise ValueError(
        "STEG 1.1 | DEV-miljön använder ett oväntat modellnamn. "
        f"Förväntat={DEV_MODEL_NAME}, "
        f"aktivt={MODEL_NAME}."
    )

if (
    MODEL_REGISTRATION_ENVIRONMENT == "PROD"
    and MODEL_NAME != PRODUCTION_MODEL_NAME
):
    raise ValueError(
        "STEG 1.1 | PROD-miljön använder ett oväntat modellnamn. "
        f"Förväntat={PRODUCTION_MODEL_NAME}, "
        f"aktivt={MODEL_NAME}."
    )

if (
    ALLOW_PRODUCTION_PROMOTION
    and MODEL_REGISTRATION_ENVIRONMENT != "PROD"
):
    raise ValueError(
        "STEG 1.1 | ALLOW_PRODUCTION_PROMOTION=True kräver "
        "MODEL_REGISTRATION_ENVIRONMENT='PROD'."
    )

if (
    ALLOW_PRODUCTION_PROMOTION
    and MODEL_NAME != PRODUCTION_MODEL_NAME
):
    raise ValueError(
        "STEG 1.1 | Production-promovering kräver att MODEL_NAME "
        "motsvarar PRODUCTION_MODEL_NAME."
    )

if not MLFLOW_EXPERIMENT_NAME:
    raise ValueError(
        "STEG 1.1 | MLFLOW_EXPERIMENT_NAME saknas."
    )

if not ROUTE_BASELINE_TABLE_NAME:
    raise ValueError(
        "STEG 1.1 | ROUTE_BASELINE_TABLE_NAME saknas."
    )

if not DESTINATION_BASELINE_TABLE_NAME:
    raise ValueError(
        "STEG 1.1 | DESTINATION_BASELINE_TABLE_NAME saknas."
    )

if (
    ROUTE_BASELINE_TABLE_NAME
    == DESTINATION_BASELINE_TABLE_NAME
):
    raise ValueError(
        "STEG 1.1 | Rutt- och destinationsbaselinen får inte "
        "använda samma tabellnamn."
    )

# -----------------------------------------------------------------------------
# Skriver ut aktiv konfiguration
# -----------------------------------------------------------------------------

print(
    "STEG 1.1 | Miljö-, modell- och baselinekonfigurationen "
    "är verifierad."
)

print(
    "STEG 1.1 | Registreringsmiljö:",
    MODEL_REGISTRATION_ENVIRONMENT
)

print(
    "STEG 1.1 | Aktivt modellnamn:",
    MODEL_NAME
)

print(
    "STEG 1.1 | Produktionsmodell:",
    PRODUCTION_MODEL_NAME
)

print(
    "STEG 1.1 | DEV-modell:",
    DEV_MODEL_NAME
)

print(
    "STEG 1.1 | Production-promovering tillåten:",
    ALLOW_PRODUCTION_PROMOTION
)

print(
    "STEG 1.1 | Ruttbaselinetabell:",
    ROUTE_BASELINE_TABLE_NAME
)

print(
    "STEG 1.1 | Destinationsbaselinetabell:",
    DESTINATION_BASELINE_TABLE_NAME
)


# GRUNDKONTROLLER

if not (
    0.0
    < TARGET_CONTAMINATION
    < 1.0
):
    raise ValueError(
        "TARGET_CONTAMINATION måste vara större än 0 "
        "och mindre än 1."
    )

if not (
    0.0
    < ANOMALY_PERCENTILE
    < 100.0
):
    raise ValueError(
        "ANOMALY_PERCENTILE måste vara större än 0 "
        "och mindre än 100."
    )

if len(
    FEATURES_TO_MODEL
) != 9:
    raise ValueError(
        "HEAVY-modellen ska använda exakt nio features."
    )

if len(
    set(
        FEATURES_TO_MODEL
    )
) != len(
    FEATURES_TO_MODEL
):
    raise ValueError(
        "FEATURES_TO_MODEL innehåller duplicerade kolumnnamn."
    )

if set(
    HEAVY_TRANSPORT_TYPE_IDS
) != {
    2,
    3
}:
    raise ValueError(
        "HEAVY-populationen ska bestå av "
        "TransportTypeID 2 och 3."
    )


print(
    "STEG 1.1 | Konfigurationen för HEAVY är laddad."
)

print(
    "STEG 1.1 | Lookback:",
    LOOKBACK_YEARS,
    "år"
)

print(
    "STEG 1.1 | HEAVY TransportTypeID:",
    HEAVY_TRANSPORT_TYPE_IDS
)

print(
    "STEG 1.1 | Target contamination:",
    TARGET_CONTAMINATION
)

print(
    "STEG 1.1 | Anomalipercentil:",
    ANOMALY_PERCENTILE
)

print(
    "STEG 1.1 | Antal modellfeatures:",
    len(
        FEATURES_TO_MODEL
    )
)

# -----------------------------------------------------------------------------
# Notebook cell 6 (code cell 2 of 51)
# -----------------------------------------------------------------------------
# 2.1 Beräknar träningsperiodens tidsfönster

# En rullande treårsperiod används för modellträning och framtagning av
# träningsbaserade referensvärden i HEAVY.
#
# För att skapa en karantänzon flyttas hela träningsfönstret en månad
# bakåt från exekveringstidpunkten. Träningsfönstrets längd är fortsatt
# tre år, men den senaste månaden exkluderas från träningspopulationen.
#
# Träningsperioden används som grund för:
# - LOF-träning
# - hyperparameteroptimering
# - route baselines
# - destination baselines
# - referenstabeller
# - övriga träningsbaserade referensvärden i HEAVY

# Träningsfönstrets slut flyttas en månad bakåt
end_date = (
    pd.Timestamp.now()
    - pd.DateOffset(months=1)
)

# Träningsfönstrets start beräknas tre år före det nya slutdatumet
start_date = (
    end_date
    - pd.DateOffset(
        years=LOOKBACK_YEARS
    )
)

start_date_str = start_date.strftime(
    "%Y-%m-%d 00:00:00"
)

end_date_str = end_date.strftime(
    "%Y-%m-%d 23:59:59"
)

print(
    "STEG 2.1 | TRÄNINGSPERIOD FÖR HEAVY"
)

print(
    f"Startdatum ({LOOKBACK_YEARS} år rullande lookback): "
    f"{start_date_str}"
)

print(
    "STEG 2.1 | Träningsslut:"
    f" {end_date_str}"
)

print(
    "STEG 2.1 | Karantänzon:"
)

print(
    f"{(end_date + pd.Timedelta(days=1)).strftime('%Y-%m-%d')} "
    f"till "
    f"{pd.Timestamp.now().strftime('%Y-%m-%d')}"
)


# 2.2 Läser transaktioner från Delta Lake

# Transaktioner läses inom den rullande träningsperioden och begränsas till de kolumner som behövs i fortsatt bearbetning.
# Tidsfiltret appliceras i Spark innan materialisering för att hålla underlaget avgränsat.


cols_to_keep = [
    "StartDate",
    "TransactionID",
    "TransportTypeID",
    "Amount",
    "Volume",
    "Temperature",
    "WeightIn",
    "WeightOut",
    "DistanceInKm",
    "SourcePlaceID",
    "DestPlaceID",
    "FuelID"
]

df = (
    spark.read
    .format("delta")
    .load(
        "Tables/core/t_fl_transactions"
    )
    .filter(
        (
            F.col("StartDate")
            >= F.lit(start_date_str)
        )
        &
        (
            F.col("StartDate")
            <= F.lit(end_date_str)
        )
    )
    .select(
        cols_to_keep
    )
)


# 2.3 Ansluter FuelTypeID

# Bränsletypen ansluts via FuelID så att senare payloadregler kan skilja relevanta bränslefall.
# En left join bevarar transaktionerna även om kvalitetskontrollen senare skulle upptäcka saknad referensdata.


fuels = (
    spark.read
    .format("delta")
    .load(
        "Tables/core/t_fd_fuels"
    )
)

df_joined = (
    df.alias("t")
    .join(
        fuels.alias("f"),
        F.col("t.FuelID")
        == F.col("f.FuelID"),
        "left"
    )
    .select(
        "t.*",
        "f.FuelTypeID"
    )
)

# -----------------------------------------------------------------------------
# Notebook cell 8 (code cell 3 of 51)
# -----------------------------------------------------------------------------
# 2.4 Rensar och konverterar viktkolumner

# Textbaserade nullmarkörer i viktkolumnerna ersätts med riktiga nullvärden och övriga värden konverteras till double.
# Rensningen görs före Pandas-konverteringen så att saknade vikter inte misstolkas som noll.

# Textbaserade nullvärden konverteras till riktiga nullvärden.
# Övriga värden konverteras till double.

df_joined = df_joined.withColumn(
    "WeightIn",
    F.when(
        F.lower(
            F.trim(
                F.col("WeightIn")
                .cast("string")
            )
        ).isin(
            "null",
            "none",
            ""
        ),
        F.lit(None)
        .cast("double")
    ).otherwise(
        F.regexp_replace(
            F.col("WeightIn")
            .cast("string"),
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
                F.col("WeightOut")
                .cast("string")
            )
        ).isin(
            "null",
            "none",
            ""
        ),
        F.lit(None)
        .cast("double")
    ).otherwise(
        F.regexp_replace(
            F.col("WeightOut")
            .cast("string"),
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


# 2.5 Konverterar Spark-underlaget till pandas

# Det färdigfiltrerade Spark-underlaget materialiseras i Pandas för den fortsatta modellträningen.
# Efter denna punkt sker feature engineering, träning och diagnostik i samma radindex.


pdf = df_joined.toPandas()


# 2.6 Kontrollerar populationen före HEAVY-filter

# Antal rader och TransportTypeID kontrolleras i det aktuella populationssteget.
# Valideringen ska förhindra att en tom population eller andra transporttyper än 2 och 3 förs vidare.


print(
    "STEG 2.6 | KONTROLL FÖRE HEAVY-FILTER"
)

print(
    "STEG 2.6 | Antal rader före HEAVY-filter:",
    len(pdf)
)

print(
    "STEG 2.6 | Kolumner:"
)

print(
    pdf.columns.tolist()
)

print(
    "STEG 2.6 | TransportTypeID-fördelning före filter:"
)

print(
    pdf["TransportTypeID"]
    .value_counts(
        dropna=False
    )
    .sort_index()
)


# 2.7 Avgränsar HEAVY-populationen

# Antal rader och TransportTypeID kontrolleras i det aktuella populationssteget.
# Valideringen ska förhindra att en tom population eller andra transporttyper än 2 och 3 förs vidare.

# HEAVY omfattar TransportTypeID 2 och 3.

original_count = len(pdf)

pdf = pdf[
    pdf["TransportTypeID"].isin(
        HEAVY_TRANSPORT_TYPE_IDS
    )
].copy()

heavy_count = len(pdf)

# -----------------------------------------------------------------------------
# Notebook cell 10 (code cell 4 of 51)
# -----------------------------------------------------------------------------
# 2.8 Kontroll efter HEAVY-filter

# Antal rader och TransportTypeID kontrolleras i det aktuella populationssteget.
# Valideringen ska förhindra att en tom population eller andra transporttyper än 2 och 3 förs vidare.


if pdf.empty:
    raise ValueError(
        "HEAVY-underlaget innehåller inga rader "
        "efter filtreringen."
    )

unexpected_transport_types = sorted(
    set(
        pdf["TransportTypeID"]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )
    - set(
        HEAVY_TRANSPORT_TYPE_IDS
    )
)

if unexpected_transport_types:
    raise ValueError(
        "HEAVY-underlaget innehåller oväntade "
        "TransportTypeID: "
        f"{unexpected_transport_types}"
    )

missing_fuel_type_count = int(
    pdf["FuelTypeID"]
    .isna()
    .sum()
)

if missing_fuel_type_count > 0:
    raise ValueError(
        "FuelTypeID saknas för "
        f"{missing_fuel_type_count} HEAVY-rader."
    )

print(
    "STEG 2.8 | KONTROLL EFTER HEAVY-FILTER"
)

print(
    "STEG 2.8 | Antal rader kvar:",
    heavy_count
)

print(
    "STEG 2.8 | TransportTypeID efter filter:"
)

print(
    pdf["TransportTypeID"]
    .value_counts(
        dropna=False
    )
    .sort_index()
)

print(
    "STEG 2.8 | Bortfiltrerade rader:",
    original_count - heavy_count
)

print(
    "STEG 2.8 | HEAVY-filtrering godkänd."
)

print(
    "STEG 2.8 | Populationen innehåller endast "
    "TransportTypeID 2 och 3."
)

# -----------------------------------------------------------------------------
# Notebook cell 13 (code cell 5 of 51)
# -----------------------------------------------------------------------------
# 3.1 Konverterar datatyper och validerar datastrukturen

# StartDate standardiseras till datetime och ogiltiga datum stoppas innan tidsbaserade kontroller genomförs.
# Därmed får efterföljande baselines och visualiseringar en entydig datumkolumn.


print(
    "STEG 3.1 | Startar datatypsvalidering."
)

pdf["StartDate"] = pd.to_datetime(
    pdf["StartDate"],
    errors="coerce"
)

invalid_start_date_count = int(
    pdf["StartDate"]
    .isna()
    .sum()
)

if invalid_start_date_count > 0:
    raise ValueError(
        "StartDate innehåller "
        f"{invalid_start_date_count} ogiltiga värden."
    )


# 3.2 Konverterar numeriska kolumner

# Numeriska fördelningar visas för att synliggöra spridning, skevhet och extrema värden.
# Analysen ger ett diagnostiskt underlag för logtransformering, skalning och tolkning av LOF-avstånd.


cols_to_convert = [
    column
    for column in pdf.columns
    if column != "StartDate"
]

pdf[cols_to_convert] = (
    pdf[cols_to_convert]
    .apply(
        pd.to_numeric,
        errors="coerce"
    )
)

print(
    "STEG 3.2 | Numerisk konvertering klar."
)


# 3.3 Bevarar ursprungliga nullvärden i viktkolumnerna

# Flaggor sparar vilka viktvärden som ursprungligen saknades innan preprocessorn får imputera modellmatrisen.
# Informationen används senare för att återställa nullvärden i gransknings- och triggerunderlaget.


pdf["WeightIn_Missing"] = (
    pdf["WeightIn"]
    .isna()
    .astype(int)
)

pdf["WeightOut_Missing"] = (
    pdf["WeightOut"]
    .isna()
    .astype(int)
)


# 3.4 Validerar obligatoriska kolumner

# De kolumner som krävs av HEAVY-flödet jämförs med det faktiska Pandas-schemat.
# Träningen stoppas tidigt om någon transaktions-, vikt- eller nyckelkolumn saknas.


required_columns = [
    "StartDate",
    "TransactionID",
    "TransportTypeID",
    "Amount",
    "WeightIn",
    "WeightOut",
    "SourcePlaceID",
    "DestPlaceID",
    "FuelID",
    "FuelTypeID"
]

missing_required_columns = [
    column
    for column in required_columns
    if column not in pdf.columns
]

if missing_required_columns:
    raise ValueError(
        "HEAVY-underlaget saknar obligatoriska kolumner: "
        f"{missing_required_columns}"
    )


# 3.5 Validerar obligatoriska nyckelvärden

# Obligatoriska verksamhetsnycklar och mängdvärden kontrolleras för null efter typkonverteringen.
# Saknade värden redovisas per kolumn så att datakvalitetsfelet kan lokaliseras.


required_non_null_columns = [
    "TransactionID",
    "TransportTypeID",
    "Amount",
    "SourcePlaceID",
    "DestPlaceID",
    "FuelID",
    "FuelTypeID"
]

invalid_required_values = {
    column: int(
        pdf[column]
        .isna()
        .sum()
    )
    for column in required_non_null_columns
    if pdf[column].isna().any()
}

if invalid_required_values:
    raise ValueError(
        "HEAVY-underlaget innehåller nullvärden i "
        "obligatoriska kolumner: "
        f"{invalid_required_values}"
    )


# 3.6 Validerar TransactionID

# TransactionID kontrolleras för dubbletter eftersom varje rad ska representera en unik transaktion genom hela flödet.
# Dubbletter stoppas innan modellresultat och baselines börjar kopplas tillbaka till radindex.


duplicate_transaction_count = int(
    pdf["TransactionID"]
    .duplicated()
    .sum()
)

if duplicate_transaction_count > 0:
    raise ValueError(
        "HEAVY-underlaget innehåller "
        f"{duplicate_transaction_count} duplicerade TransactionID."
    )

# -----------------------------------------------------------------------------
# Notebook cell 15 (code cell 6 of 51)
# -----------------------------------------------------------------------------
# 3.7 Validerar HEAVY-populationen

# Antal rader och TransportTypeID kontrolleras i det aktuella populationssteget.
# Valideringen ska förhindra att en tom population eller andra transporttyper än 2 och 3 förs vidare.


unexpected_transport_types = sorted(
    set(
        pdf["TransportTypeID"]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )
    - set(
        HEAVY_TRANSPORT_TYPE_IDS
    )
)

if unexpected_transport_types:
    raise ValueError(
        "HEAVY-underlaget innehåller oväntade "
        "TransportTypeID: "
        f"{unexpected_transport_types}"
    )


# 3.8 Sammanfattar träningsunderlaget

# Träningspopulationens omfattning, saknade vikter och minnesanvändning sammanfattas efter datatypskontrollerna.
# Utskriften ger en teknisk kontrollpunkt innan fördelningar och features analyseras.


print(
    "STEG 3.8 | Datatypsvalidering godkänd."
)

print(
    "STEG 3.8 | Antal HEAVY-rader:",
    len(pdf)
)

print(
    "STEG 3.8 | Duplicerade TransactionID:",
    duplicate_transaction_count
)

print(
    "STEG 3.8 | Ursprungliga nullvärden i WeightIn:",
    int(
        pdf["WeightIn_Missing"]
        .sum()
    )
)

print(
    "STEG 3.8 | Ursprungliga nullvärden i WeightOut:",
    int(
        pdf["WeightOut_Missing"]
        .sum()
    )
)

print(
    "STEG 3.8 | Minnesanvändning för Pandas DataFrame:",
    f"{pdf.memory_usage(deep=True).sum() / 1048576:.2f} MB"
)

pdf.info()

print(
    "STEG 3.8 | Datatypsvalideringen är slutförd och godkänd."
)

# -----------------------------------------------------------------------------
# Notebook cell 17 (code cell 7 of 51)
# -----------------------------------------------------------------------------
# 3.9 Analyserar numeriska fördelningar

# Numeriska fördelningar visas för att synliggöra spridning, skevhet och extrema värden.
# Analysen ger ett diagnostiskt underlag för logtransformering, skalning och tolkning av LOF-avstånd.


print(
    "STEG 3.9 | Skapar histogram för numeriska kolumner..."
)

numeric_columns_for_histogram = (
    pdf
    .select_dtypes(
        include=[
            "number"
        ]
    )
    .columns
    .tolist()
)

pdf[
    numeric_columns_for_histogram
].hist(
    figsize=(
        14,
        10
    ),
    bins=100
)

plt.tight_layout()

plt.show()

print(
    "STEG 3.9 | Histogrammen är skapade."
)

# -----------------------------------------------------------------------------
# Notebook cell 20 (code cell 8 of 51)
# -----------------------------------------------------------------------------

def spark_percent_rank_pandas(series):
    row_count = len(series)

    if row_count <= 1:
        return pd.Series(
            0.0,
            index=series.index,
            dtype=float
        )

    rank_value = series.rank(
        method="min",
        na_option="top"
    )

    return (
        rank_value
        - 1.0
    ) / (
        row_count
        - 1.0
    )


def apply_heavy_feature_engineering_TRAINING(df):
    feat_df = df.copy()


    # 4.1 Skapar logaritmerade grundfeatures

    # Antal rader och TransportTypeID kontrolleras i det aktuella populationssteget.
    # Valideringen ska förhindra att en tom population eller andra transporttyper än 2 och 3 förs vidare.


    numeric_log_columns = [
        "Amount",
        "WeightIn",
        "WeightOut"
    ]

    for column in numeric_log_columns:
        numeric_values = pd.to_numeric(
            feat_df[column],
            errors="coerce"
        )

        feat_df[
            f"Log_{column}"
        ] = np.log1p(
            numeric_values
        )


    # 4.2 Beräknar destinationsförekomster och destinationsranker

    # Blocket genomför den aktuella HEAVY-bearbetningen och lämnar ett kontrollerat mellanresultat.
    # Nästa del använder samma index, nycklar och datatyper.

    # Artikel och transporttyp per mottagarplats

    dest_group_cols = [
        "FuelID",
        "TransportTypeID",
        "DestPlaceID"
    ]

    feat_df["Dest_Occurrence_Count"] = (
        feat_df
        .groupby(
            dest_group_cols
        )["TransactionID"]
        .transform("size")
    )

    feat_df["Relative_Dest_Frequency"] = (
        spark_percent_rank_pandas(
            feat_df[
                "Dest_Occurrence_Count"
            ]
        )
    )

    feat_df["Relative_Amount_Dest_Segment"] = (
        feat_df
        .groupby(
            dest_group_cols
        )["Log_Amount"]
        .transform(
            spark_percent_rank_pandas
        )
    )


    # 4.3 Beräknar ruttförekomster och ruttranker

    # Blocket genomför den aktuella HEAVY-bearbetningen och lämnar ett kontrollerat mellanresultat.
    # Nästa del använder samma index, nycklar och datatyper.

    # Artikel och transporttyp på fullständig rutt

    route_group_cols = [
        "FuelID",
        "TransportTypeID",
        "SourcePlaceID",
        "DestPlaceID"
    ]

    feat_df["Route_Occurrence_Count"] = (
        feat_df
        .groupby(
            route_group_cols
        )["TransactionID"]
        .transform("size")
    )

    feat_df["Relative_Route_Frequency"] = (
        spark_percent_rank_pandas(
            feat_df[
                "Route_Occurrence_Count"
            ]
        )
    )

    feat_df["Relative_Amount_Route_Segment"] = (
        feat_df
        .groupby(
            route_group_cols
        )["Log_Amount"]
        .transform(
            spark_percent_rank_pandas
        )
    )


    # 4.4 Beräknar payloadavvikelse för HEAVY

    # Tågrader med TransportTypeID 3 använder Amount, WeightIn och WeightOut för att beräkna payloadavvikelse.
    # Fartyg eller båt får grundvärdet noll i denna feature, och tågrader utan giltig WeightIn behandlas på samma sätt.

    # Payloadkontrollen används för tåg:
    # TransportTypeID 3.
    # WeightIn jämförs med registrerad Amount.
    # WeightOut läggs till i avvikelsen enligt befintlig
    # HEAVY-logik.
    # FuelTypeID 0 undantas.
    # Fartyg får grundvärdet 0.
    # Tåg utan giltig WeightIn får grundvärdet 0.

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

    fuel_type_numeric = pd.to_numeric(
        feat_df["FuelTypeID"],
        errors="coerce"
    ).fillna(-1)

    amount_for_payload = (
        amount_numeric
        .fillna(0.0)
    )

    weight_in_for_payload = (
        weight_in_numeric
        .fillna(0.0)
    )

    weight_out_for_payload = (
        weight_out_numeric
        .fillna(0.0)
    )

    is_train = (
        transport_type_numeric
        .eq(3)
    )

    is_not_oil = (
        fuel_type_numeric
        .ne(0)
    )

    has_valid_train_weight = (
        is_train
        & is_not_oil
        & weight_in_numeric.notna()
        & weight_in_numeric.gt(0)
    )

    train_difference = (
        (
            weight_in_for_payload
            - amount_for_payload
        ).abs()
        + weight_out_for_payload
    )

    feat_df[
        "Payload_Mismatch_Score"
    ] = 0.0

    feat_df.loc[
        has_valid_train_weight,
        "Payload_Mismatch_Score"
    ] = (
        train_difference.loc[
            has_valid_train_weight
        ]
        /
        (
            amount_for_payload.loc[
                has_valid_train_weight
            ]
            + 0.01
        )
    )

    feat_df[
        "Relative_Payload_Match_Segment"
    ] = (
        feat_df[
            "Payload_Mismatch_Score"
        ]
        .clip(
            lower=0.0,
            upper=1.0
        )
    )


    # 4.5 Skapar indikator för samma källa och destination

    # Blocket genomför den aktuella HEAVY-bearbetningen och lämnar ett kontrollerat mellanresultat.
    # Nästa del använder samma index, nycklar och datatyper.


    feat_df[
        "Is_Same_Source_Dest"
    ] = (
        feat_df["SourcePlaceID"]
        == feat_df["DestPlaceID"]
    ).astype(int)


    # 4.6 Hanterar saknade relativa features

    # Blocket genomför den aktuella HEAVY-bearbetningen och lämnar ett kontrollerat mellanresultat.
    # Nästa del använder samma index, nycklar och datatyper.


    relative_features = [
        "Relative_Dest_Frequency",
        "Relative_Amount_Dest_Segment",
        "Relative_Route_Frequency",
        "Relative_Amount_Route_Segment",
        "Relative_Payload_Match_Segment"
    ]

    feat_df[
        relative_features
    ] = (
        feat_df[
            relative_features
        ]
        .fillna(0.5)
    )


    # 4.7 Validerar featurekontraktet

    # Modellfeatures kontrolleras mot den fastställda kolumnuppsättningen och ordningen.
    # Samma kontrakt krävs vid träning, SHAP-förklaring och senare HEAVY-scoring.


    features_to_model = (
        FEATURES_TO_MODEL.copy()
    )

    missing_model_features = [
        column
        for column in features_to_model
        if column not in feat_df.columns
    ]

    if missing_model_features:
        raise ValueError(
            "HEAVY-underlaget saknar modellfeatures: "
            f"{missing_model_features}"
        )

    non_numeric_model_features = [
        column
        for column in features_to_model
        if not pd.api.types.is_numeric_dtype(
            feat_df[column]
        )
    ]

    if non_numeric_model_features:
        raise TypeError(
            "Följande HEAVY-features är inte numeriska: "
            f"{non_numeric_model_features}"
        )


    # 4.8 Validerar oändliga värden

    # Blocket genomför den aktuella HEAVY-bearbetningen och lämnar ett kontrollerat mellanresultat.
    # Nästa del använder samma index, nycklar och datatyper.


    infinite_model_features = [
        column
        for column in features_to_model
        if np.isinf(
            pd.to_numeric(
                feat_df[column],
                errors="coerce"
            )
        ).any()
    ]

    if infinite_model_features:
        raise ValueError(
            "Följande HEAVY-features innehåller "
            "oändliga värden: "
            f"{infinite_model_features}"
        )


    # 4.9 Validerar relativa rangfeatures

    # Blocket genomför den aktuella HEAVY-bearbetningen och lämnar ett kontrollerat mellanresultat.
    # Nästa del använder samma index, nycklar och datatyper.


    rank_features = [
        "Relative_Dest_Frequency",
        "Relative_Amount_Dest_Segment",
        "Relative_Route_Frequency",
        "Relative_Amount_Route_Segment",
        "Relative_Payload_Match_Segment"
    ]

    invalid_rank_features = []

    for column in rank_features:
        non_null_values = (
            feat_df[column]
            .dropna()
        )

        if (
            (
                non_null_values
                < 0
            ).any()
            or
            (
                non_null_values
                > 1
            ).any()
        ):
            invalid_rank_features.append(
                column
            )

    if invalid_rank_features:
        raise ValueError(
            "Följande relativa HEAVY-features "
            "innehåller värden utanför intervallet "
            "0 till 1: "
            f"{invalid_rank_features}"
        )


    # 4.10 Validerar payloadberäkningen

    # Tågrader med TransportTypeID 3 använder Amount, WeightIn och WeightOut för att beräkna payloadavvikelse.
    # Fartyg eller båt får grundvärdet noll i denna feature, och tågrader utan giltig WeightIn behandlas på samma sätt.


    negative_payload_scores = int(
        feat_df[
            "Payload_Mismatch_Score"
        ]
        .dropna()
        .lt(0)
        .sum()
    )

    if negative_payload_scores > 0:
        raise ValueError(
            "Payload_Mismatch_Score innehåller "
            f"{negative_payload_scores} negativa värden."
        )


    # 4.11 Validerar HEAVY-populationen

    # Tågrader med TransportTypeID 3 använder Amount, WeightIn och WeightOut för att beräkna payloadavvikelse.
    # Fartyg eller båt får grundvärdet noll i denna feature, och tågrader utan giltig WeightIn behandlas på samma sätt.


    unexpected_transport_types = sorted(
        set(
            feat_df[
                "TransportTypeID"
            ]
            .dropna()
            .astype(int)
            .unique()
            .tolist()
        )
        - set(
            HEAVY_TRANSPORT_TYPE_IDS
        )
    )

    if unexpected_transport_types:
        raise ValueError(
            "Featureunderlaget innehåller oväntade "
            "TransportTypeID: "
            f"{unexpected_transport_types}"
        )


    # 4.12 Visar diagnostiskt kontrollunderlag

    # Blocket genomför den aktuella HEAVY-bearbetningen och lämnar ett kontrollerat mellanresultat.
    # Nästa del använder samma index, nycklar och datatyper.


    print(
        "STEG 4.12 | Feature engineering för HEAVY är klar."
    )

    print(
        "STEG 4.12 | Antal HEAVY-rader:",
        len(feat_df)
    )

    print(
        "STEG 4.12 | Antal destinationer:",
        feat_df[
            "DestPlaceID"
        ].nunique()
    )

    print(
        "STEG 4.12 | Antal fullständiga rutter:",
        feat_df[
            route_group_cols
        ]
        .drop_duplicates()
        .shape[0]
    )

    print(
        "STEG 4.12 | Tågrader där payloadlogiken används:",
        int(
            has_valid_train_weight.sum()
        )
    )

    print(
        "STEG 4.12 | Rader med Payload_Mismatch_Score över 0:",
        int(
            feat_df[
                "Payload_Mismatch_Score"
            ]
            .gt(0)
            .sum()
        )
    )

    print(
        "STEG 4.12 | Featurekontrakt godkänt:",
        len(
            features_to_model
        ),
        "numeriska modellfeatures."
    )

    print(
        "STEG 4.12 | Rangkontroll godkänd."
    )

    return feat_df

# -----------------------------------------------------------------------------
# Notebook cell 22 (code cell 9 of 51)
# -----------------------------------------------------------------------------
# 4.13 Skapar featureunderlaget och verifierar modellkontraktet

# Blocket genomför den aktuella delen av HEAVY-flödet med bevarade index och tydliga kontrollpunkter.
# Resultatet lämnas i den form som nästa kodavsnitt förväntar sig.


pdf_enhanced = (
    apply_heavy_feature_engineering_TRAINING(
        pdf
    )
)


# Variabelnamnet används av senare steg i notebooken.

features_to_model = (
    FEATURES_TO_MODEL.copy()
)


print(
    "STEG 4.13 | Modellfeatures i ordning:"
)

for position, column in enumerate(
    features_to_model
):
    print(
        f"{position}: {column}"
    )

print(
    "STEG 4.13 | Nullvärden i modellfeatures:"
)

print(
    pdf_enhanced[
        features_to_model
    ]
    .isna()
    .sum()
)

# -----------------------------------------------------------------------------
# Notebook cell 24 (code cell 10 of 51)
# -----------------------------------------------------------------------------
# 4.14 Analyserar HEAVY-payload

# Tågrader med TransportTypeID 3 använder Amount, WeightIn och WeightOut för att beräkna payloadavvikelse.
# Fartyg eller båt får grundvärdet noll i denna feature, och tågrader utan giltig WeightIn behandlas på samma sätt.


train_payload_diagnostic = (
    pdf_enhanced[
        pdf_enhanced["TransportTypeID"].eq(3)
        & pdf_enhanced["WeightIn"].notna()
        & pdf_enhanced["WeightIn"].gt(0)
        & pdf_enhanced["FuelTypeID"].ne(0)
    ][
        [
            "TransactionID",
            "Amount",
            "WeightIn",
            "WeightOut",
            "Payload_Mismatch_Score"
        ]
    ]
    .copy()
)

print(
    "STEG 4.14 | Antal tågrader i payloadkontrollen:",
    len(train_payload_diagnostic)
)

print(
    "STEG 4.14 | Sammanfattning av payloadkolumner:"
)

display(
    train_payload_diagnostic[
        [
            "Amount",
            "WeightIn",
            "WeightOut",
            "Payload_Mismatch_Score"
        ]
    ]
    .describe()
)

print(
    "STEG 4.14 | Exempel från payloadkontrollen:"
)

display(
    train_payload_diagnostic.head(
        20
    )
)

# -----------------------------------------------------------------------------
# Notebook cell 27 (code cell 11 of 51)
# -----------------------------------------------------------------------------
# 5.1 Definierar träningsmatris, preprocessning och LOF-pipeline

# De nio HEAVY-features väljs i fast ordning och kopplas till preprocessorn och LOF-modellen.
# Medianimputering hanterar saknade viktvärden och MinMax-skalning gör featurevärdena jämförbara före avståndsberäkningen.


features_to_model = (
    FEATURES_TO_MODEL.copy()
)

X = pdf_enhanced[
    features_to_model
].copy()


if X.empty:
    raise ValueError(
        "Träningsmatrisen X innehåller inga rader."
    )

if list(
    X.columns
) != features_to_model:
    raise ValueError(
        "Kolumnordningen i X matchar inte "
        "features_to_model."
    )

if X.shape[1] != 9:
    raise ValueError(
        "Träningsmatrisen ska innehålla exakt "
        "nio modellfeatures."
    )

non_numeric_features = [
    column
    for column in X.columns
    if not pd.api.types.is_numeric_dtype(
        X[column]
    )
]

if non_numeric_features:
    raise TypeError(
        "Följande modellfeatures är inte numeriska: "
        f"{non_numeric_features}"
    )

infinite_features = [
    column
    for column in X.columns
    if np.isinf(
        pd.to_numeric(
            X[column],
            errors="coerce"
        )
    ).any()
]

if infinite_features:
    raise ValueError(
        "Följande modellfeatures innehåller "
        "oändliga värden: "
        f"{infinite_features}"
    )

allowed_null_features = [
    "Log_WeightIn",
    "Log_WeightOut"
]

unexpected_null_features = [
    column
    for column in X.columns
    if (
        column not in allowed_null_features
        and X[column].isna().any()
    )
]

if unexpected_null_features:
    raise ValueError(
        "Följande modellfeatures innehåller "
        "oväntade nullvärden: "
        f"{unexpected_null_features}"
    )


# PREPROCESSOR

preprocessor = ColumnTransformer(
    transformers=[
        (
            "scale_with_imputer",
            Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median"
                        )
                    ),
                    (
                        "scaler",
                        MinMaxScaler()
                    )
                ]
            ),
            [
                "Log_WeightIn",
                "Log_WeightOut"
            ]
        ),
        (
            "scale",
            MinMaxScaler(),
            [
                "Relative_Payload_Match_Segment",
                "Relative_Amount_Dest_Segment",
                "Relative_Dest_Frequency",
                "Relative_Route_Frequency",
                "Relative_Amount_Route_Segment",
                "Is_Same_Source_Dest",
                "Log_Amount"
            ]
        )
    ],
    remainder="passthrough"
)


full_pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "clf",
            LocalOutlierFactor(
                novelty=True,
                n_jobs=-1
            )
        )
    ]
)


# HYPERPARAMETRAR

hyper_param = {
    "clf__n_neighbors": (
        GRIDSEARCH_NEIGHBORS.copy()
    ),
    "clf__contamination": [
        TARGET_CONTAMINATION
    ]
}


# Preprocessorn anpassas tillfälligt på X för att kontrollera den
# transformerade ordningen. GridSearchCV tränar senare sina egna
# kopior av preprocessorn.

preprocessor_validation = (
    preprocessor.fit(
        X
    )
)

transformed_feature_names = (
    preprocessor_validation
    .get_feature_names_out()
    .tolist()
)

clean_feature_names = [
    feature_name.split(
        "__",
        1
    )[-1]
    for feature_name in transformed_feature_names
]

expected_transformed_features = [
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
    clean_feature_names
    != expected_transformed_features
):
    raise ValueError(
        "Den transformerade featureordningen "
        "matchar inte den förväntade ordningen. "
        f"Faktisk ordning: {clean_feature_names}. "
        f"Förväntad ordning: "
        f"{expected_transformed_features}."
    )


print(
    "STEG 5.1 | Träningsmatrisen är skapad."
)

print(
    "STEG 5.1 | Antal rader:",
    len(X)
)

print(
    "STEG 5.1 | Antal modellfeatures:",
    X.shape[1]
)

print(
    "STEG 5.1 | Nullvärden som hanteras av medianimputering:"
)

print(
    X[
        allowed_null_features
    ]
    .isna()
    .sum()
)

print(
    "STEG 5.1 | Featureordning i träningsmatrisen:"
)

for position, column in enumerate(
    X.columns
):
    print(
        f"{position}: {column}"
    )

print(
    "STEG 5.1 | Transformerad featureordning:"
)

for position, column in enumerate(
    clean_feature_names
):
    print(
        f"{position}: {column}"
    )

print(
    "STEG 5.1 | Hyperparameteruppsättning:"
)

print(
    hyper_param
)

print(
    "STEG 5.1 | Träningsmatris och modellpipeline är validerade."
)

# -----------------------------------------------------------------------------
# Notebook cell 30 (code cell 12 of 51)
# -----------------------------------------------------------------------------
# 6.1 Definierar scorer för GridSearchCV

# En osuperviserad scorer sammanfattar modellens decision_function eftersom träningen saknar facitvariabel.
# Samma scorer används konsekvent när GridSearchCV jämför antalet LOF-grannar.


def anomaly_scorer(
    estimator,
    X_input,
    y_true=None
):
    decision_scores = (
        estimator
        .decision_function(
            X_input
        )
    )

    return float(
        np.mean(
            decision_scores
        )
    )


# 6.2 Genomför parametersökning

# GridSearchCV jämför de konfigurerade grannantalen på ett reproducerbart urval av träningspopulationen.
# Korsvalideringen väljer den pipeline som ger bäst genomsnittlig beslutssignal enligt den anpassade scorern.


grid_search = GridSearchCV(
    estimator=full_pipeline,
    param_grid=hyper_param,
    cv=GRIDSEARCH_CV_FOLDS,
    n_jobs=-1,
    scoring=anomaly_scorer
)

X_sample = X.sample(
    n=min(
        30000,
        len(X)
    ),
    random_state=RANDOM_STATE
)

print(
    "STEG 6.2 | Startar hyperparameteroptimering via "
    f"{GRIDSEARCH_CV_FOLDS}-faldig korsvalidering..."
)

print(
    "STEG 6.2 | Antal rader i GridSearch-underlaget:",
    len(X_sample)
)

grid_search.fit(
    X_sample
)


# 6.3 Hämtar den valda pipelinen

# De nio HEAVY-features väljs i fast ordning och kopplas till preprocessorn och LOF-modellen.
# Medianimputering hanterar saknade viktvärden och MinMax-skalning gör featurevärdena jämförbara före avståndsberäkningen.


best_pipe = (
    grid_search
    .best_estimator_
)

print(
    "STEG 6.3 | Optimala parametrar identifierade:"
)

print(
    grid_search.best_params_
)

print(
    "STEG 6.3 | Bästa CV-poäng:",
    grid_search.best_score_
)


# 6.4 Tränar den slutliga modellen

# Den valda pipelinen tränas om på hela HEAVY-populationen efter parametersökningen.
# Detta modellobjekt används därefter för Risk Score, SHAP och MLflow-registrering.


print(
    "STEG 6.4 | Sluttränar den vinnande modellen på "
    "hela HEAVY-populationen..."
)

best_pipe.fit(
    X
)


# 6.5 Beräknar Risk Score

# LOF:s decision_function inverteras så att ett högre Risk Score motsvarar en mer lokalt avvikande observation.
# Värdet används för anomalitröskel, prioritering och diagnostiska analyser.

# LOF-modellens decision_function ger lägre värden för mer
# avvikande observationer.
# Värdet inverteras så att:
# högre Risk_Score betyder mer avvikande observation.

results_df = pd.DataFrame(
    index=X.index
)

results_df["Risk_Score"] = (
    -best_pipe
    .decision_function(
        X
    )
)


# 6.6 Validerar Risk Score

# LOF:s decision_function inverteras så att ett högre Risk Score motsvarar en mer lokalt avvikande observation.
# Värdet används för anomalitröskel, prioritering och diagnostiska analyser.


if results_df["Risk_Score"].isna().any():
    raise ValueError(
        "Risk_Score innehåller oväntade nullvärden."
    )

if np.isinf(
    results_df["Risk_Score"]
).any():
    raise ValueError(
        "Risk_Score innehåller oändliga värden."
    )

# -----------------------------------------------------------------------------
# Notebook cell 32 (code cell 13 of 51)
# -----------------------------------------------------------------------------
# 6.7 Beräknar dynamisk anomalitröskel

# np.percentile hämtar Risk Score-värdet vid percentil 99,5 i den aktuella träningspopulationen.
# Med contamination 0,005 kan ungefär de 0,5 procent högsta värdena markeras; tröskeln följer scorefördelningen och är inte en fast Risk Score-gräns.

# TARGET_CONTAMINATION 0,005 motsvarar den högsta
# 0,5 procenten av Risk_Score.
# Tröskeln beräknas därför som 99,5-percentilen.

training_threshold = np.percentile(
    results_df["Risk_Score"],
    ANOMALY_PERCENTILE
)


# 6.8 Skapar binär LOF-flagga

# Risk Score jämförs med den dynamiska percentiltröskeln och omvandlas till en binär modellträff.
# Flaggan beskriver LOF-resultatet före hårdregler och brusreducering.

# Rader på eller över tröskelvärdet markeras med 1.
# Övriga rader markeras med 0.

results_df["Potential_Anomaly"] = (
    results_df["Risk_Score"]
    .ge(
        training_threshold
    )
    .astype(int)
)


# 6.9 Beräknar modellstatistik

# Modellträffarnas antal och andel beräknas tillsammans med ett förväntat antal utifrån contamination.
# Måtten används som rimlighetskontroll före verksamhetsreglerna.

# Statistiken avser modellens LOF-träffar före verksamhetsregler.

total_rows = len(
    results_df
)

anomaly_count = int(
    results_df[
        "Potential_Anomaly"
    ]
    .sum()
)

anomaly_rate = (
    anomaly_count
    / total_rows
) * 100

expected_anomaly_count = int(
    np.ceil(
        total_rows
        * TARGET_CONTAMINATION
    )
)


# 6.10 Rimlighetskontrollerar modellstatistiken

# Modellutfallet stoppas om populationen är tom, saknar träffar eller ger ett orimligt högt antal anomalier.
# Kontrollen fångar konfigurations- och scoreproblem innan resultatet efterbearbetas.


if total_rows == 0:
    raise RuntimeError(
        "HEAVY-modellen saknar observationer."
    )

if anomaly_count == 0:
    raise RuntimeError(
        "Inga modellbaserade HEAVY-anomalier "
        "identifierades. Kontrollera Risk_Score "
        "och percentiltröskeln."
    )

if anomaly_count > expected_anomaly_count * 3:
    raise RuntimeError(
        "Antalet modellbaserade anomalier är "
        "oväntat högt i förhållande till "
        "TARGET_CONTAMINATION. "
        f"Förväntat ungefär: {expected_anomaly_count}. "
        f"Faktiskt: {anomaly_count}."
    )

# -----------------------------------------------------------------------------
# Notebook cell 34 (code cell 14 of 51)
# -----------------------------------------------------------------------------
# 6.11 Visar modellstatistik före verksamhetsregler

# Blocket genomför den aktuella delen av HEAVY-flödet med bevarade index och tydliga kontrollpunkter.
# Resultatet lämnas i den form som nästa kodavsnitt förväntar sig.


print(
    "STEG 6.11 | Slutgiltiga modellpoäng och "
    "anomaliflaggor har genererats."
)

print(
    "STEG 6.11 | --------------------------------------------------"
)

print(
    "STEG 6.11 | MODELLSTATISTIK FÖRE VERKSAMHETSREGLER"
)

print(
    "STEG 6.11 | Totalt antal observationer:",
    total_rows
)

print(
    "STEG 6.11 | Antal modellbaserade anomalier:",
    anomaly_count
)

print(
    "STEG 6.11 | Modellbaserad anomaliandel:",
    f"{anomaly_rate:.3f} procent"
)

print(
    "STEG 6.11 | Använd percentil:",
    f"{ANOMALY_PERCENTILE:.1f}"
)

print(
    "STEG 6.11 | Tröskelvärde för Risk_Score:",
    f"{training_threshold:.6f}"
)

print(
    "STEG 6.11 | Förväntat antal vid ungefär "
    f"{TARGET_CONTAMINATION:.3%}:",
    expected_anomaly_count
)

print(
    "STEG 6.11 | Faktiskt antal modellbaserade anomalier:",
    anomaly_count
)

print(
    "STEG 6.11 | Valt antal grannar:",
    best_pipe
    .named_steps["clf"]
    .n_neighbors
)

print(
    "STEG 6.11 | Vald contamination:",
    best_pipe
    .named_steps["clf"]
    .contamination
)

print(
    "STEG 6.11 | --------------------------------------------------"
)

print(
    "STEG 6.11 | LOF-modellen är tränad och modellutfallet är validerat."
)

# -----------------------------------------------------------------------------
# Notebook cell 37 (code cell 15 of 51)
# -----------------------------------------------------------------------------
# 7.1 Kopplar modellresultatet till transaktionerna

# Risk Score och modellflagga kopplas tillbaka till det featureberikade transaktionsunderlaget med bevarat index.
# Radantalet valideras så att ingen transaktion tappas eller dupliceras i sammanfogningen.


final_results = results_df.join(
    pdf_enhanced,
    how="inner"
)

if len(final_results) != len(results_df):
    raise ValueError(
        "Sammanfogningen mellan results_df och pdf_enhanced "
        "ändrade antalet rader."
    )

if "TransportTypeID" not in final_results.columns:
    final_results = final_results.join(
        pdf[
            [
                "TransportTypeID"
            ]
        ],
        how="left"
    )


# 7.2 Återställer ursprungliga nullvärden i viktkolumnerna

# Ursprungligt saknade WeightIn och WeightOut återställs med de flaggor som skapades före modellens imputering.
# Triggerregler och granskningsvyer får därmed inte imputerade värden presenterade som källdata.


if "WeightIn_Missing" in final_results.columns:
    final_results.loc[
        final_results[
            "WeightIn_Missing"
        ].eq(1),
        "WeightIn"
    ] = np.nan

if "WeightOut_Missing" in final_results.columns:
    final_results.loc[
        final_results[
            "WeightOut_Missing"
        ].eq(1),
        "WeightOut"
    ] = np.nan


# 7.3 Validerar HEAVY-populationen

# Antal rader och TransportTypeID kontrolleras i det aktuella populationssteget.
# Valideringen ska förhindra att en tom population eller andra transporttyper än 2 och 3 förs vidare.


unexpected_transport_types = sorted(
    set(
        final_results[
            "TransportTypeID"
        ]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )
    - set(
        HEAVY_TRANSPORT_TYPE_IDS
    )
)

if unexpected_transport_types:
    raise ValueError(
        "final_results innehåller oväntade "
        "TransportTypeID: "
        f"{unexpected_transport_types}"
    )


# 7.4 Förbereder historiska referensdata

# Historiska rutter och destinationer sammanfattas per fastställd gruppnyckel.
# Referenserna används av verksamhetsreglerna och sparas för senare HEAVY-scoring.


print(
    "STEG 7.4 | Modellresultat sammanfogade och historiska gruppnycklar "
    "för HEAVY förberedda."
)


def q02(values):
    return values.quantile(
        0.02
    )


def q50(values):
    return values.quantile(
        0.50
    )


def q98(values):
    return values.quantile(
        0.98
    )


route_group_cols = [
    "FuelID",
    "TransportTypeID",
    "SourcePlaceID",
    "DestPlaceID"
]

dest_group_cols = [
    "FuelID",
    "DestPlaceID"
]


# 7.5 Normaliserar gruppnycklar

# Gruppnycklarna konverteras till samma heltalstyp i både historik och modellresultat.
# Enhetliga datatyper minskar risken för uteblivna baselineanslutningar.


group_key_columns = [
    "FuelID",
    "TransportTypeID",
    "SourcePlaceID",
    "DestPlaceID"
]

for column in group_key_columns:
    pdf[column] = (
        pd.to_numeric(
            pdf[column],
            errors="coerce"
        )
        .fillna(-1)
        .astype(int)
    )

    final_results[column] = (
        pd.to_numeric(
            final_results[column],
            errors="coerce"
        )
        .fillna(-1)
        .astype(int)
    )

# -----------------------------------------------------------------------------
# Notebook cell 39 (code cell 16 of 51)
# -----------------------------------------------------------------------------
# 7.6 Identifierar föregående kalenderår

# Föregående kalenderår identifieras från träningsperiodens slut och markeras på varje historisk rad.
# Markeringen används för den kortare frekvenskontrollen i regeln för sällsynt rutt.


previous_year = (
    end_date.year
    - 1
)

pdf["Is_Prev_Year"] = (
    pdf["StartDate"]
    .dt
    .year
    .eq(
        previous_year
    )
    .astype(int)
)


# 7.7 Skapar historisk ruttbaseline

# Historiska rutter och destinationer sammanfattas per fastställd gruppnyckel.
# Referenserna används av verksamhetsreglerna och sparas för senare HEAVY-scoring.

# En rutt definieras av:
# FuelID
# TransportTypeID
# SourcePlaceID
# DestPlaceID

reference_table = (
    pdf
    .groupby(
        route_group_cols
    )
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


# 7.8 Skapar kompatibilitetskolumn

# Historical_Group_Count speglar treårsantalet för kompatibilitet med äldre diagnostiska delar.
# Kolumnen förändrar inte ruttbaselinens faktiska förekomstberäkning.

# Historical_Group_Count används fortfarande av vissa diagnostiska
# delar i tidigare HEAVY-versioner.

reference_table[
    "Historical_Group_Count"
] = (
    reference_table[
        "Route_Occurrence_Count3Y"
    ]
)


# 7.9 Beräknar genomsnittliga förekomster per år

# Träningsperiodens faktiska längd omvandlas till år och används för att normalisera ruttförekomster.
# Måttet gör grupper med olika observationsperioder lättare att jämföra.


min_date = (
    pdf["StartDate"]
    .min()
)

max_date = (
    pdf["StartDate"]
    .max()
)

total_days = (
    max_date
    - min_date
).days

total_years = max(
    total_days
    / 365.25,
    1.0
)

reference_table[
    "Occurrences_Per_Year"
] = (
    reference_table[
        "Route_Occurrence_Count3Y"
    ]
    / total_years
)

# -----------------------------------------------------------------------------
# Notebook cell 41 (code cell 17 of 51)
# -----------------------------------------------------------------------------
# 7.10 Validerar ruttbaselinen

# Ruttreferensen kontrolleras för unik gruppnyckel, giltiga antal och avsaknad av ogiltiga förekomster.
# Fel stoppas innan baselinen ansluts till modellresultatet.


duplicate_route_count = int(
    reference_table
    .duplicated(
        subset=route_group_cols
    )
    .sum()
)

if duplicate_route_count > 0:
    raise ValueError(
        "Ruttreferensen innehåller "
        f"{duplicate_route_count} duplicerade rutter."
    )

invalid_route_count = int(
    reference_table[
        "Route_Occurrence_Count3Y"
    ]
    .isna()
    .sum()
)

if invalid_route_count > 0:
    raise ValueError(
        "Route_Occurrence_Count3Y innehåller "
        f"{invalid_route_count} nullvärden."
    )

non_positive_route_count = int(
    reference_table[
        "Route_Occurrence_Count3Y"
    ]
    .le(0)
    .sum()
)

if non_positive_route_count > 0:
    raise ValueError(
        "Route_Occurrence_Count3Y innehåller "
        f"{non_positive_route_count} värden "
        "som är mindre än eller lika med noll."
    )


# 7.11 Skapar historisk destinationsbaseline

# Historiska rutter och destinationer sammanfattas per fastställd gruppnyckel.
# Referenserna används av verksamhetsreglerna och sparas för senare HEAVY-scoring.

fuel_dest_ref = (
    pdf
    .groupby(dest_group_cols, dropna=False)
    .agg(
        Fuel_Dest_Historical_Count=("TransactionID", "count"),
        Fuel_Dest_Amount_Median=("Amount", "median")
    )
    .reset_index()
)

duplicate_destination_count = int(
    fuel_dest_ref.duplicated(subset=dest_group_cols).sum()
)
if duplicate_destination_count > 0:
    raise ValueError(
        "Destinationsreferensen innehåller "
        f"{duplicate_destination_count} duplicerade artikel- och destinationskombinationer."
    )

# 7.12 Ansluter historiska baselines till modellresultatet

# Historiska rutter och destinationer sammanfattas per fastställd gruppnyckel.
# Referenserna används av verksamhetsreglerna och sparas för senare HEAVY-scoring.


final_results = (
    final_results
    .reset_index(
        drop=False
    )
)

final_results = (
    final_results
    .merge(
        reference_table,
        on=route_group_cols,
        how="left",
        validate="many_to_one"
    )
)

final_results = (
    final_results
    .merge(
        fuel_dest_ref,
        on=dest_group_cols,
        how="left",
        validate="many_to_one"
    )
)

final_results = (
    final_results
    .set_index(
        "index"
    )
)


# 7.13 Hanterar saknade baselinevärden

# Triggerfunktionen klassificerar varje kandidat enligt en fast prioriteringsordning.
# Den första uppfyllda regeln får företräde, medan SHAP och generell fallback används när historiska eller fasta regler inte räcker.


baseline_count_columns = [
    "Route_Occurrence_Count3Y",
    "Route_Occurrence_CountPrevYear",
    "Historical_Group_Count",
    "Fuel_Dest_Historical_Count"
]

for column in baseline_count_columns:
    final_results[column] = (
        pd.to_numeric(
            final_results[column],
            errors="coerce"
        )
        .fillna(0)
    )


# Medianer är numeriska men får förbli NaN när historik saknas.
for column in ["Amount_Median", "Fuel_Dest_Amount_Median"]:
    final_results[column] = pd.to_numeric(
        final_results[column],
        errors="coerce"
    )

# -----------------------------------------------------------------------------
# Notebook cell 43 (code cell 18 of 51)
# -----------------------------------------------------------------------------
# 7.14 Initierar triggerkolumnen

# Triggerfunktionen klassificerar varje kandidat enligt en fast prioriteringsordning.
# Den första uppfyllda regeln får företräde, medan SHAP och generell fallback används när historiska eller fasta regler inte räcker.


final_results[
    "Trigger"
] = ""


# 7.15 Validerar historiska referenskolumner

# Historiska rutter och destinationer sammanfattas per fastställd gruppnyckel.
# Referenserna används av verksamhetsreglerna och sparas för senare HEAVY-scoring.


required_trigger_baseline_columns = [
    "Route_Occurrence_Count3Y",
    "Route_Occurrence_CountPrevYear",
    "Historical_Group_Count",
    "Amount_Bottom_2_Pct",
    "Amount_Median",
    "Amount_Top_2_Pct",
    "WeightIn_Bottom_2_Pct",
    "WeightIn_Median",
    "WeightIn_Top_2_Pct",
    "Fuel_Dest_Historical_Count",
    "Fuel_Dest_Amount_Median"
]

missing_trigger_baseline_columns = [
    column
    for column in required_trigger_baseline_columns
    if column not in final_results.columns
]

if missing_trigger_baseline_columns:
    raise ValueError(
        "Triggerunderlaget saknar historiska "
        "baselinekolumner: "
        f"{missing_trigger_baseline_columns}"
    )


# 7.16 Visar diagnostiskt kontrollunderlag

# Omfattningen av anslutna rutt- och destinationsreferenser skrivs ut tillsammans med baselineperioden.
# Kontrollpunkten bekräftar att triggerunderlaget är komplett före regler och SHAP.


print(
    "STEG 7.16 | Historiska referensdata har anslutits "
    "till HEAVY-resultatet."
)

print(
    "STEG 7.16 | Antal modellresultat:",
    len(final_results)
)

print(
    "STEG 7.16 | Antal unika HEAVY-rutter:",
    len(reference_table)
)

print(
    "STEG 7.16 | Antal unika artikel- och "
    "destinationskombinationer:",
    len(fuel_dest_ref)
)

print(
    "STEG 7.16 | Föregående kalenderår i ruttregeln:",
    previous_year
)

print(
    "STEG 7.16 | Baselineperiod:",
    min_date.date(),
    "till",
    max_date.date()
)

print(
    "STEG 7.16 | Periodens längd:",
    f"{total_years:.1f}",
    "år"
)

print(
    "STEG 7.16 | Historiska referenser är anslutna och validerade."
)

# -----------------------------------------------------------------------------
# Notebook cell 45 (code cell 19 of 51)
# -----------------------------------------------------------------------------
# 7.17 Definierar deterministiska verksamhetsregler för HEAVY

# Aktiverande hårdregler separeras från regler som endast beskriver triggern.
# Endast payloadavvikelse, samma källa och destination samt HEAVY-mikromängd får bredda anomalipopulationen.

print(
    "STEG 7.17 | Applicerar verifierade verksamhetsregler för HEAVY."
)

# Aktiverande regler. Endast dessa får ingå i Hard_Rule_Triggered.
final_results["Rule_Payload_Hard_Anomaly"] = (
    pd.to_numeric(final_results["Payload_Mismatch_Score"], errors="coerce")
    .ge(RULE_PAYLOAD_HARD_ANOMALY_LIMIT).fillna(False).astype(int)
)
final_results["Rule_Same_Source_Dest"] = (
    pd.to_numeric(final_results["Is_Same_Source_Dest"], errors="coerce")
    .eq(1).fillna(False).astype(int)
)
final_results["Rule_MicroAmount_Heavy"] = (
    final_results["TransportTypeID"].isin(HEAVY_TRANSPORT_TYPE_IDS)
    & pd.to_numeric(final_results["Amount"], errors="coerce").gt(0)
    & pd.to_numeric(final_results["Amount"], errors="coerce").le(RULE_HEAVY_MICRO_LIMIT)
).fillna(False).astype(int)

# Klassificerande regler. De får inte ensamma bredda anomalipopulationen.
final_results["Rule_Nano_Amount"] = (
    pd.to_numeric(final_results["Amount"], errors="coerce").le(RULE_NANO_AMOUNT_LIMIT).fillna(False)
    & pd.to_numeric(final_results["Payload_Mismatch_Score"], errors="coerce")
      .gt(RULE_PAYLOAD_HARD_ANOMALY_LIMIT).fillna(False)
).astype(int)
final_results["Rule_Unusual_Fuel_Destination"] = (
    pd.to_numeric(final_results["Fuel_Dest_Historical_Count"], errors="coerce")
    .fillna(0).le(3).astype(int)
)
final_results["Rule_Rare_Route"] = (
    pd.to_numeric(final_results["Route_Occurrence_Count3Y"], errors="coerce")
      .fillna(0).lt(RULE_RARE_ROUTE_MAX_COUNT_3Y)
    & pd.to_numeric(final_results["Route_Occurrence_CountPrevYear"], errors="coerce")
      .fillna(0).le(RULE_RARE_ROUTE_MAX_COUNT_PREV_YEAR)
).astype(int)

final_results["Hard_Rule_Triggered"] = (
    final_results["Rule_Payload_Hard_Anomaly"].eq(1)
    | final_results["Rule_Same_Source_Dest"].eq(1)
    | final_results["Rule_MicroAmount_Heavy"].eq(1)
)
lof_hits_before_rules = int(final_results["Potential_Anomaly"].eq(1).sum())
final_results.loc[final_results["Hard_Rule_Triggered"], "Potential_Anomaly"] = 1
print("STEG 7.17 | LOF-träffar före hårda regler:", lof_hits_before_rules)
print("STEG 7.17 | Hårdregelträffar:", int(final_results["Hard_Rule_Triggered"].sum()))
print("STEG 7.17 | Potentiella anomalier efter hårda regler:", int(final_results["Potential_Anomaly"].sum()))

# 7.18 Identifierar kandidater för triggerklassificering

# Triggerfunktionen klassificerar varje kandidat enligt en fast prioriteringsordning.
# Den första uppfyllda regeln får företräde, medan SHAP och generell fallback används när historiska eller fasta regler inte räcker.


anomaly_indices = (
    final_results[
        final_results[
            "Potential_Anomaly"
        ]
        .eq(1)
    ]
    .index
)

if len(
    anomaly_indices
) == 0:
    raise RuntimeError(
        "Det finns inga potentiella HEAVY-anomalier "
        "att klassificera."
    )

print(
    "STEG 7.18 | Antal potentiella anomalier före SHAP:",
    len(
        anomaly_indices
    )
)


# 7.19 Transformerar modellunderlaget för SHAP

# KernelExplainer uppskattar hur transformerade features påverkar LOF-modellens decision_function för kandidaterna.
# Bakgrundsurvalet ger en referensnivå och featureordningen måste matcha preprocessorns transformerade utdata.


fitted_preprocessor = (
    best_pipe
    .named_steps[
        "preprocessor"
    ]
)

lof_model = (
    best_pipe
    .named_steps[
        "clf"
    ]
)

X_transformed_all = (
    fitted_preprocessor
    .transform(
        X
    )
)

X_anomalies_transformed = (
    fitted_preprocessor
    .transform(
        X.loc[
            anomaly_indices
        ]
    )
)

# -----------------------------------------------------------------------------
# Notebook cell 47 (code cell 20 of 51)
# -----------------------------------------------------------------------------
# 7.20 Hämtar transformerad featureordning

# Modellfeatures kontrolleras mot den fastställda kolumnuppsättningen och ordningen.
# Samma kontrakt krävs vid träning, SHAP-förklaring och senare HEAVY-scoring.


transformed_feature_names = (
    fitted_preprocessor
    .get_feature_names_out()
    .tolist()
)

clean_feature_names = [
    feature_name.split(
        "__",
        1
    )[-1]
    for feature_name in transformed_feature_names
]

expected_transformed_features = [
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
    clean_feature_names
    != expected_transformed_features
):
    raise ValueError(
        "Den transformerade featureordningen "
        "matchar inte förväntad ordning. "
        f"Faktisk ordning: {clean_feature_names}. "
        f"Förväntad ordning: "
        f"{expected_transformed_features}."
    )

if (
    X_anomalies_transformed.shape[1]
    != len(
        clean_feature_names
    )
):
    raise ValueError(
        "Antalet transformerade kolumner matchar "
        "inte antalet transformerade featurenamn."
    )

print(
    "STEG 7.20 | Transformerad featureordning för SHAP:"
)

for position, column in enumerate(
    clean_feature_names
):
    print(
        f"{position}: {column}"
    )


# 7.21 Beräknar SHAP med KernelExplainer

# KernelExplainer uppskattar hur transformerade features påverkar LOF-modellens decision_function för kandidaterna.
# Bakgrundsurvalet ger en referensnivå och featureordningen måste matcha preprocessorns transformerade utdata.

# HEAVY-populationen och antalet anomalier är litet.
# Därför behålls 15 bakgrundsrader och 400 samplingar.

background_sample_size = min(
    15,
    len(
        X_transformed_all
    )
)

X_sample_transformed = shap.sample(
    X_transformed_all,
    background_sample_size,
    random_state=RANDOM_STATE
)

explainer = shap.KernelExplainer(
    lof_model.decision_function,
    X_sample_transformed
)

shap_values = explainer.shap_values(
    X_anomalies_transformed,
    nsamples=400
)

shap_values = np.asarray(
    shap_values
)

if shap_values.ndim == 3:
    shap_values = shap_values[
        0
    ]

if shap_values.shape[0] != len(
    anomaly_indices
):
    raise ValueError(
        "Antalet SHAP-rader matchar inte antalet "
        "potentiella anomalier."
    )

if shap_values.shape[1] != len(
    clean_feature_names
):
    raise ValueError(
        "Antalet SHAP-kolumner matchar inte "
        "den transformerade featureordningen."
    )

print(
    "STEG 7.21 | SHAP-beräkningen är klar."
)

# -----------------------------------------------------------------------------
# Notebook cell 49 (code cell 21 of 51)
# -----------------------------------------------------------------------------


# Synkroniserad med scoringbokens HEAVY-triggerlogik.

# 7.22 Definierar triggerfunktion för HEAVY

def get_top_triggers(
    position
):
    actual_idx = anomaly_indices[
        position
    ]

    row_values = shap_values[
        position
    ]

    shap_dict = {
        clean_feature_names[i]: row_values[i]
        for i in range(
            len(
                clean_feature_names
            )
        )
    }


    # Grundvärden från transaktionen

    amount = final_results.loc[
        actual_idx,
        "Amount"
    ]

    weight_in = final_results.loc[
        actual_idx,
        "WeightIn"
    ]

    weight_out = final_results.loc[
        actual_idx,
        "WeightOut"
    ]

    transport_type_id = int(
        final_results.loc[
            actual_idx,
            "TransportTypeID"
        ]
    )

    fuel_id = int(
        final_results.loc[
            actual_idx,
            "FuelID"
        ]
    )

    dest_place_id = int(
        final_results.loc[
            actual_idx,
            "DestPlaceID"
        ]
    )

    is_same_source_dest = int(
        final_results.loc[
            actual_idx,
            "Is_Same_Source_Dest"
        ]
    )

    payload_mismatch_score = (
        final_results.loc[
            actual_idx,
            "Payload_Mismatch_Score"
        ]
    )


    # Historiska referensvärden

    route_count_3y = int(
        final_results.loc[
            actual_idx,
            "Route_Occurrence_Count3Y"
        ]
    )

    route_count_prev_year = int(
        final_results.loc[
            actual_idx,
            "Route_Occurrence_CountPrevYear"
        ]
    )

    fuel_dest_historical_count = int(
        final_results.loc[
            actual_idx,
            "Fuel_Dest_Historical_Count"
        ]
    )

    fuel_dest_amount_median = (
        final_results.loc[
            actual_idx,
            "Fuel_Dest_Amount_Median"
        ]
    )

    amount_median = final_results.loc[
        actual_idx,
        "Amount_Median"
    ]


    # Specialfall i scoringens triggerlogik

    is_special = (
        fuel_id == 1264
        or dest_place_id in [
            683,
            684
        ]
    )


    # Kontrollera om mängden är normal för samma artikel
    # på samma mottagarplats.
    # Samma villkor används i scoringen:
    # - fler än tre historiska transaktioner,
    # - giltig destinationsmedian större än noll,
    # - mängd inom median / 4 till median * 4.

    amount_is_normal_for_fuel_destination = False

    if (
        pd.notna(
            amount
        )
        and pd.notna(
            fuel_dest_amount_median
        )
        and fuel_dest_amount_median > 0
        and fuel_dest_historical_count > 3
    ):
        amount_is_normal_for_fuel_destination = (
            fuel_dest_amount_median / 4
            <= amount
            <= fuel_dest_amount_median * 4
        )


    # 7.23 Prioritet 1: klassificerar samma källa och destination

    if is_same_source_dest == 1:
        return "Samma LevPlats som MotPlats"


    if (
        pd.notna(
            amount
        )

        and amount <= RULE_NANO_AMOUNT_LIMIT
        and pd.notna(
            payload_mismatch_score
        )
        and payload_mismatch_score
        > RULE_PAYLOAD_HARD_ANOMALY_LIMIT
    ):
        return "Mängd lika med 0"


    # 7.25 Prioritet 3: klassificerar mikromängd

    # Specialfallen kontrolleras före den generella HEAVY-gränsen.

    if (

        dest_place_id == 683
        and pd.notna(
            amount
        )
        and amount <= RULE_DEST_683_MICRO_LIMIT
    ):
        return "Mikromängd"

    if (
        dest_place_id == 684
        and pd.notna(
            amount
        )
        and amount <= RULE_DEST_684_MICRO_LIMIT
    ):
        return "Mikromängd"

    if (
        fuel_id == 1264
        and pd.notna(
            amount
        )
        and amount <= RULE_FUEL_1264_MICRO_LIMIT
    ):
        return "Mikromängd"

    if (
        pd.notna(
            amount
        )
        and amount > 0
        and amount <= RULE_HEAVY_MICRO_LIMIT
        and not is_special
    ):
        return "Mikromängd"


    # 7.26 Prioritet 4: klassificerar ovanlig mängd

    # Specialfallen använder fasta maxgränser.
    # Övriga HEAVY-rader jämförs mot ruttmedianen enligt scoringens
    # befintliga 4x-princip.

    if (
        dest_place_id == 683
        and pd.notna(
            amount
        )

        and amount > RULE_DEST_683_MAX_LIMIT
    ):
        return "Ovanlig Mängd på MotPlats"

    if (
        dest_place_id == 684
        and pd.notna(
            amount
        )
        and amount > RULE_DEST_684_MAX_LIMIT
    ):
        return "Ovanlig Mängd på MotPlats"

    if (
        fuel_id == 1264
        and pd.notna(
            amount
        )
        and amount > RULE_FUEL_1264_MAX_LIMIT
    ):
        return "Ovanlig Mängd på MotPlats"

    if (
        not is_special
        and pd.notna(
            amount
        )
        and pd.notna(
            amount_median
        )
        and amount_median > 0
        and (
            amount > amount_median * 4
            or amount < amount_median / 4
        )
    ):
        return "Ovanlig Mängd på MotPlats"


    # 7.27 Prioritet 5: klassificerar vikt- och payloadavvikelse

    if (
        pd.notna(
            payload_mismatch_score
        )
        and payload_mismatch_score

        > RULE_WEIGHT_DIFF_LIMIT
    ):
        return "Diff. i Vikt och Mängd"


    # 7.28 Prioritet 6: klassificerar ovanlig artikel på mottagarplats

    # Artikeln har förekommit högst tre gånger på mottagarplatsen
    # i den treåriga HEAVY-historiken.

    if fuel_dest_historical_count <= 3:
        return "Ovanlig Artikel på MotPlats"


    if (
        route_count_3y

        < RULE_RARE_ROUTE_MAX_COUNT_3Y
        and route_count_prev_year
        <= RULE_RARE_ROUTE_MAX_COUNT_PREV_YEAR
    ):
        return "Sällsynt rutt för Artikel"


    # LOF decision_function ger lägre värden för mer avvikande
    # observationer. Därför används den mest negativa SHAP-featuren.
    # Om ingen feature har ett negativt SHAP-värde lämnas
    # top_feature tom och funktionen går till generell fallback.

    features_to_ignore = [
        "Amount",
        "WeightIn",
        "WeightOut",
        "Payload_Mismatch_Score"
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


    if top_feature in [
        "Relative_Amount_Dest_Segment",
        "Relative_Amount_Route_Segment",
        "Log_Amount"
    ]:
        # Ta bort träffen om mängden är normal för samma artikel
        # på samma mottagarplats.
        if amount_is_normal_for_fuel_destination:
            return (
                "RADERAS: AI-Brus "
                "(Normal mängd för Artikel på MotPlats)"
            )

        # Specialfallen får endast skapa mängdlarm när deras fasta
        # mikro- eller maxgränser ovan har träffat.
        if is_special:
            return "RADERAS: Normal Specialmängd"

        # Reservkontroll mot medianen för den fullständiga rutten.
        if (
            pd.notna(
                amount
            )
            and pd.notna(
                amount_median
            )
            and amount_median > 0
            and amount_median / 4
            <= amount
            <= amount_median * 4
        ):
            return "RADERAS: AI-Brus (Inom 4x)"

        return "Ovanlig Mängd på MotPlats"


    if top_feature == "Relative_Route_Frequency":
        if fuel_dest_historical_count <= 3:
            return "Ovanlig Artikel på MotPlats"

        if (
            route_count_3y
            < RULE_RARE_ROUTE_MAX_COUNT_3Y
            and route_count_prev_year
            <= RULE_RARE_ROUTE_MAX_COUNT_PREV_YEAR
        ):
            return "Sällsynt rutt för Artikel"

        return "RADERAS: AI-Frekvens Brus"


    if top_feature == "Relative_Dest_Frequency":
        if fuel_dest_historical_count <= 3:
            return "Ovanlig Artikel på MotPlats"

        return "RADERAS: AI-Frekvens Brus"


    # En verifierad HEAVY-payloadavvikelse har redan fångats före
    # SHAP-logiken. En kvarvarande modellbaserad viktförklaring
    # behandlas därför som brus.

    if top_feature in [
        "Relative_Payload_Match_Segment",
        "Log_WeightIn",
        "Log_WeightOut"
    ]:
        if (
            pd.notna(
                payload_mismatch_score
            )
            and payload_mismatch_score
            >= RULE_WEIGHT_DIFF_LIMIT
        ):
            return "Diff. i Vikt och Mängd"

        return "RADERAS: AI-Vikt Brus"


    return "Ovanlig profil"

# -----------------------------------------------------------------------------
# Notebook cell 51 (code cell 22 of 51)
# -----------------------------------------------------------------------------
# 7.30 Applicerar triggerklassificeringen

# Triggerfunktionen klassificerar varje kandidat enligt en fast prioriteringsordning.
# Den första uppfyllda regeln får företräde, medan SHAP och generell fallback används när historiska eller fasta regler inte räcker.


trigger_list = [
    get_top_triggers(
        position
    )
    for position in range(
        len(
            anomaly_indices
        )
    )
]

final_results.loc[
    anomaly_indices,
    "Trigger"
] = trigger_list

print(
    "STEG 7.30 | Triggerfunktionen har applicerats på "
    f"{len(anomaly_indices)} potentiella anomalier."
)

print(
    "STEG 7.30 | Triggerklassificeringen är genomförd."
)

# -----------------------------------------------------------------------------
# Notebook cell 53 (code cell 23 of 51)
# -----------------------------------------------------------------------------
# 7.31 Avaktiverar interna brustriggers

# Triggerfunktionen klassificerar varje kandidat enligt en fast prioriteringsordning.
# Den första uppfyllda regeln får företräde, medan SHAP och generell fallback används när historiska eller fasta regler inte räcker.

# Synkroniserad med scoringbokens noise_triggers.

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

potential_anomalies_before_cleanup = int(
    final_results[
        "Potential_Anomaly"
    ]
    .eq(1)
    .sum()
)

noise_mask = (
    final_results[
        "Potential_Anomaly"
    ]
    .eq(1)
    &
    final_results[
        "Trigger"
    ]
    .isin(
        noise_triggers
    )
)

removed_as_noise_count = int(
    noise_mask.sum()
)

noise_distribution = (
    final_results.loc[
        noise_mask,
        "Trigger"
    ]
    .value_counts()
)

final_results.loc[
    noise_mask,
    "Potential_Anomaly"
] = 0

final_results.loc[
    noise_mask,
    "Trigger"
] = ""

print(
    "STEG 7.31 | Brusreduceringen är genomförd."
)

print(
    "STEG 7.31 | Potentiella anomalier före brusreducering:",
    potential_anomalies_before_cleanup
)

print(
    "STEG 7.31 | Borttagna via interna brustriggers:",
    removed_as_noise_count
)

if removed_as_noise_count > 0:
    print(
        "STEG 7.31 | Fördelning av borttagna brustriggers:"
    )

    print(
        noise_distribution
    )

# -----------------------------------------------------------------------------
# Notebook cell 55 (code cell 24 of 51)
# -----------------------------------------------------------------------------
# 7.32 Uppdaterar aktiva anomalier och verifierar brusreduceringen

# Fördefinierade brustriggers identifierar kandidater som saknar tillräckligt stöd i regler eller historik.
# Dessa rader avaktiveras innan slutliga anomalier och triggerfördelningar sammanställs.

# Synkroniserad med scoringbokens brusreducering.

anomaly_indices = (
    final_results[
        final_results[
            "Potential_Anomaly"
        ]
        .eq(1)
    ]
    .index
)

active_anomaly_count = int(
    len(
        anomaly_indices
    )
)

expected_active_anomaly_count = (
    potential_anomalies_before_cleanup
    - removed_as_noise_count
)

if (
    active_anomaly_count
    != expected_active_anomaly_count
):
    raise ValueError(
        "Antalet aktiva anomalier efter brusreduceringen "
        "stämmer inte med förväntat antal. "
        f"Före brusreducering: "
        f"{potential_anomalies_before_cleanup}. "
        f"Borttagna via interna brustriggers: "
        f"{removed_as_noise_count}. "
        f"Förväntat antal aktiva: "
        f"{expected_active_anomaly_count}. "
        f"Faktiskt antal aktiva: "
        f"{active_anomaly_count}."
    )


# 7.33 Validerar triggertext för aktiva anomalier

# Triggerfunktionen klassificerar varje kandidat enligt en fast prioriteringsordning.
# Den första uppfyllda regeln får företräde, medan SHAP och generell fallback används när historiska eller fasta regler inte räcker.


active_trigger_series = (
    final_results.loc[
        anomaly_indices,
        "Trigger"
    ]
)

missing_active_trigger_count = int(
    active_trigger_series
    .isna()
    .sum()
)

empty_active_trigger_count = int(
    active_trigger_series
    .eq("")
    .sum()
)

if missing_active_trigger_count > 0:
    raise ValueError(
        "Aktiva HEAVY-anomalier innehåller "
        f"{missing_active_trigger_count} nullvärden "
        "i Trigger."
    )

if empty_active_trigger_count > 0:
    raise ValueError(
        "Aktiva HEAVY-anomalier innehåller "
        f"{empty_active_trigger_count} tomma "
        "triggertexter."
    )


# 7.34 Validerar att interna brustriggers inte är aktiva

# Triggerfunktionen klassificerar varje kandidat enligt en fast prioriteringsordning.
# Den första uppfyllda regeln får företräde, medan SHAP och generell fallback används när historiska eller fasta regler inte räcker.


active_noise_trigger_count = int(
    active_trigger_series
    .isin(
        noise_triggers
    )
    .sum()
)

if active_noise_trigger_count > 0:
    raise ValueError(
        "Brusreduceringen har lämnat kvar "
        f"{active_noise_trigger_count} aktiva anomalier "
        "med interna brustriggers."
    )


# 7.35 Validerar att inaktiva rader inte behåller brustriggers

# Triggerfunktionen klassificerar varje kandidat enligt en fast prioriteringsordning.
# Den första uppfyllda regeln får företräde, medan SHAP och generell fallback används när historiska eller fasta regler inte räcker.


inactive_internal_trigger_count = int(
    (
        final_results[
            "Potential_Anomaly"
        ]
        .eq(0)
        &
        final_results[
            "Trigger"
        ]
        .fillna("")
        .str
        .startswith(
            "RADERAS:"
        )
    )
    .sum()
)

if inactive_internal_trigger_count > 0:
    raise ValueError(
        "Inaktiva rader innehåller fortfarande "
        f"{inactive_internal_trigger_count} interna "
        "RADERAS-triggertexter."
    )


# 7.36 Beräknar slutlig anomaliandel

# Den slutliga anomaliandelen beräknas efter att interna brustriggers har avaktiverats.
# Måttet används i sammanställning och MLflow-loggning.


final_anomaly_rate = (
    active_anomaly_count
    / len(
        final_results
    )
) * 100

anomaly_rate = (
    final_anomaly_rate
)


# 7.37 Visar kontrollunderlag

# Brusreduceringens ingång, borttagna rader och kvarvarande aktiva anomalier sammanfattas.
# Utskriften fungerar som kontrollpunkt före slutligt anomaliunderlag.


print(
    "STEG 7.37 | Brusreduceringen är verifierad."
)

print(
    "STEG 7.37 | Potentiella anomalier före brusreducering:",
    potential_anomalies_before_cleanup
)

print(
    "STEG 7.37 | Borttagna via interna brustriggers:",
    removed_as_noise_count
)

print(
    "STEG 7.37 | Aktiva anomalier efter brusreducering:",
    active_anomaly_count
)

print(
    "STEG 7.37 | Triggerkontroll godkänd: samtliga aktiva "
    "HEAVY-anomalier har en triggertext."
)

print(
    "STEG 7.37 | Slutlig anomaliandel för HEAVY:",
    f"{final_anomaly_rate:.3f}",
    "procent"
)

# -----------------------------------------------------------------------------
# Notebook cell 57 (code cell 25 of 51)
# -----------------------------------------------------------------------------
# 7.38 Validerar slutlig triggerfördelning

# Fördefinierade brustriggers identifierar kandidater som saknar tillräckligt stöd i regler eller historik.
# Dessa rader avaktiveras innan slutliga anomalier och triggerfördelningar sammanställs.


active_trigger_distribution = (
    final_results.loc[
        final_results[
            "Potential_Anomaly"
        ]
        .eq(1),
        "Trigger"
    ]
    .value_counts(
        dropna=False
    )
)

print(
    "STEG 7.38 | Slutlig triggerfördelning efter brusreducering:"
)

print(
    active_trigger_distribution
)

print(
    "STEG 7.38 | Totalt antal aktiva anomalier:",
    int(
        active_trigger_distribution.sum()
    )
)

if int(
    active_trigger_distribution.sum()
) != active_anomaly_count:
    raise ValueError(
        "Triggerfördelningens summa matchar inte "
        "antalet aktiva anomalier."
    )

unexpected_noise_triggers = [
    trigger
    for trigger in active_trigger_distribution.index
    if (
        pd.notna(trigger)
        and str(trigger).startswith("RADERAS:")
    )
]

if unexpected_noise_triggers:
    raise ValueError(
        "Slutunderlaget innehåller aktiva interna "
        f"brustriggers: {unexpected_noise_triggers}"
    )

print(
    "STEG 7.38 | Slutlig triggerfördelning är validerad."
)

# -----------------------------------------------------------------------------
# Notebook cell 59 (code cell 26 of 51)
# -----------------------------------------------------------------------------
# 7.39 Skapar slutligt anomaliunderlag

# Endast aktiva anomalier kopieras till det slutliga granskningsunderlaget.
# En separat Priority-kolumn förbereds utan att ändra den fullständiga resultatpopulationen.


top_anomalies_only = (
    final_results[
        final_results[
            "Potential_Anomaly"
        ]
        .eq(1)
    ]
    .copy()
)

top_anomalies_only[
    "Priority"
] = 0


# 7.40 Prioriterar verksamhetsnära triggers

# Triggerfunktionen klassificerar varje kandidat enligt en fast prioriteringsordning.
# Den första uppfyllda regeln får företräde, medan SHAP och generell fallback används när historiska eller fasta regler inte räcker.


priority_triggers = [
    "Samma LevPlats som MotPlats",
    "Mängd lika med 0",
    "Diff. i Vikt och Mängd",
    "Ovanlig Artikel på MotPlats",
    "Sällsynt rutt för Artikel",
    "Ovanlig Mängd på MotPlats"
]

top_anomalies_only.loc[
    top_anomalies_only[
        "Trigger"
    ]
    .isin(
        priority_triggers
    ),
    "Priority"
] = 1


# 7.41 Sorterar slutligt anomaliunderlag

# Slutunderlaget sorteras först på verksamhetsprioritet och därefter på Risk Score.
# Ordningen lyfter fram de mest relevanta träffarna i kommande granskning.


top_anomalies_only = (
    top_anomalies_only
    .sort_values(
        by=[
            "Priority",
            "Risk_Score"
        ],
        ascending=[
            False,
            False
        ]
    )
)


# 7.42 Beräknar triggerfördelning

# Triggerfunktionen klassificerar varje kandidat enligt en fast prioriteringsordning.
# Den första uppfyllda regeln får företräde, medan SHAP och generell fallback används när historiska eller fasta regler inte räcker.


trigger_counts = (
    top_anomalies_only[
        "Trigger"
    ]
    .value_counts()
)

trigger_shares = (
    top_anomalies_only[
        "Trigger"
    ]
    .value_counts(
        normalize=True
    )
    .mul(100)
    .round(1)
)

distribution_df = (
    pd.DataFrame(
        {
            "Antal": trigger_counts,
            "Andel (%)": trigger_shares
        }
    )
    .rename_axis(
        "Typ av Anomali (Trigger)"
    )
    .reset_index()
)


# 7.43 Validerar slutligt anomaliunderlag

# Triggerfördelningens totalsumma och HEAVY-population valideras mot det aktiva anomaliantalet.
# Kontrollen hindrar att interna brustriggers eller oväntade transporttyper går vidare.


distribution_total = int(
    distribution_df[
        "Antal"
    ]
    .sum()
) if not distribution_df.empty else 0

if distribution_total != active_anomaly_count:
    raise ValueError(
        "Summan i triggerfördelningen matchar inte "
        "antalet aktiva HEAVY-anomalier. "
        f"Triggerfördelning: {distribution_total}. "
        f"Aktiva anomalier: {active_anomaly_count}."
    )

unexpected_transport_types_in_anomalies = sorted(
    set(
        top_anomalies_only[
            "TransportTypeID"
        ]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )
    - set(
        HEAVY_TRANSPORT_TYPE_IDS
    )
)

if unexpected_transport_types_in_anomalies:
    raise ValueError(
        "Det slutliga HEAVY-underlaget innehåller "
        "oväntade TransportTypeID: "
        f"{unexpected_transport_types_in_anomalies}"
    )

# -----------------------------------------------------------------------------
# Notebook cell 61 (code cell 27 of 51)
# -----------------------------------------------------------------------------
# 7.44 Visa slutlig triggerfördelning och sammanställning

print(
    "STEG 7.44 | TRIGGERFÖRDELNING I HEAVY-TRÄNINGSDATAN"
)

display(
    distribution_df
)

print(
    "STEG 7.44 | Slutlig sammanställning:"
)

print(
    "STEG 7.44 | Totalt antal HEAVY-rader:",
    len(
        final_results
    )
)

print(
    "STEG 7.44 | Modellbaserade anomalier före verksamhetsregler:",
    anomaly_count
)

print(
    "STEG 7.44 | Potentiella anomalier före brusreducering:",
    potential_anomalies_before_cleanup
)

print(
    "STEG 7.44 | Aktiva anomalier efter brusreducering:",
    active_anomaly_count
)

print(
    "STEG 7.44 | Slutlig anomaliandel:",
    f"{anomaly_rate:.3f} procent"
)

print(
    "STEG 7.44 | Det slutliga anomaliunderlaget är validerat."
)

# -----------------------------------------------------------------------------
# Notebook cell 64 (code cell 28 of 51)
# -----------------------------------------------------------------------------
# 8.1 Transformerar modellunderlaget för SHAP

# KernelExplainer uppskattar hur transformerade features påverkar LOF-modellens decision_function för kandidaterna.
# Bakgrundsurvalet ger en referensnivå och featureordningen måste matcha preprocessorns transformerade utdata.


X_transformed = (
    best_pipe
    .named_steps["preprocessor"]
    .transform(X)
)

if (
    X_transformed.shape[1]
    != len(clean_feature_names)
):
    raise ValueError(
        "Antalet transformerade kolumner matchar inte "
        "antalet transformerade featurenamn."
    )

X_transformed_df = pd.DataFrame(
    X_transformed,
    columns=clean_feature_names,
    index=X.index
)


# 8.2 Analyserar skalning och featurevarians

# Variansen beräknas efter imputering och skalning för att visa hur mycket information varje transformerad feature bidrar med.
# Resultatet används som diagnostik och förändrar inte modellträningen.


variances = np.var(
    X_transformed,
    axis=0
)

variance_df = (
    pd.DataFrame(
        {
            "Feature": clean_feature_names,
            "Variance_After_Scaling": variances
        }
    )
    .sort_values(
        by="Variance_After_Scaling",
        ascending=False
    )
    .reset_index(
        drop=True
    )
)

if variance_df[
    "Variance_After_Scaling"
].isna().any():
    raise ValueError(
        "Variansdiagnosen innehåller nullvärden."
    )

if np.isinf(
    variance_df[
        "Variance_After_Scaling"
    ]
).any():
    raise ValueError(
        "Variansdiagnosen innehåller oändliga värden."
    )

print(
    "STEG 8.2 | --------------------------------------------------"
)

print(
    "STEG 8.2 | SKALNINGSDIAGNOS FÖR HEAVY"
)

print(
    "STEG 8.2 | --------------------------------------------------"
)

print(
    "STEG 8.2 | Kontrollerar variansfördelningen efter "
    "imputering och MinMax-skalning."
)

print(
    "STEG 8.2 | Ingen feature ska få ett felaktigt namn på grund "
    "av preprocessorns transformerade kolumnordning."
)

print(
    "STEG 8.2 | --------------------------------------------------"
)

display(
    variance_df
)


# 8.3 Identifierar features utan variation

# Features med exakt noll varians identifieras eftersom de inte kan bidra till avståndsberäkningen i den aktuella populationen.
# Flödet stoppas endast om samtliga transformerade features saknar variation.


zero_variance_features = (
    variance_df.loc[
        variance_df[
            "Variance_After_Scaling"
        ].eq(0),
        "Feature"
    ]
    .tolist()
)

print(
    "STEG 8.3 | Features utan variation:",
    zero_variance_features
)

if len(
    zero_variance_features
) == len(
    clean_feature_names
):
    raise ValueError(
        "Samtliga transformerade modellfeatures "
        "saknar variation."
    )

# -----------------------------------------------------------------------------
# Notebook cell 66 (code cell 29 of 51)
# -----------------------------------------------------------------------------
# 8.4 Genomför dimensionsreduktion med PCA

# PCA sammanfattar transformerade features i två komponenter för diagnostisk visualisering.
# Analysen ändrar inte LOF-modellen, Risk Score eller den slutliga anomaliflaggan.


mlflow.sklearn.autolog(
    disable=True
)

pca = PCA(
    n_components=2
)

X_pca = pca.fit_transform(
    X_transformed
)

var_exp = (
    pca
    .explained_variance_ratio_
)

if len(var_exp) != 2:
    raise ValueError(
        "PCA returnerade inte två komponenter."
    )

if np.isnan(
    X_pca
).any():
    raise ValueError(
        "PCA-resultatet innehåller nullvärden."
    )

if np.isinf(
    X_pca
).any():
    raise ValueError(
        "PCA-resultatet innehåller oändliga värden."
    )


# 8.5 Skapar visualiseringsunderlag

# PCA-komponenter, Risk Score och slutlig anomaliflagga samlas i ett gemensamt visualiseringsunderlag.
# Indexet bevaras så att varje punkt motsvarar rätt träningsrad.


plot_df = pd.DataFrame(
    data=X_pca,
    columns=[
        "PC1",
        "PC2"
    ],
    index=X.index
)

plot_df[
    "Risk_Score"
] = (
    results_df[
        "Risk_Score"
    ]
)

plot_df[
    "Potential_Anomaly"
] = (
    final_results[
        "Potential_Anomaly"
    ]
)


# 8.6 Skapar dynamisk färgskala för Risk Score

# LOF:s decision_function inverteras så att ett högre Risk Score motsvarar en mer lokalt avvikande observation.
# Värdet används för anomalitröskel, prioritering och diagnostiska analyser.

# Risk_Score är ett rått LOF-baserat värde och ligger inte
# automatiskt inom intervallet 0 till 100.

risk_min = float(
    plot_df[
        "Risk_Score"
    ]
    .min()
)

risk_max = float(
    plot_df[
        "Risk_Score"
    ]
    .max()
)

if risk_min == risk_max:
    risk_max = (
        risk_min
        + 1.0
    )

norm = Normalize(
    vmin=risk_min,
    vmax=risk_max
)

# -----------------------------------------------------------------------------
# Notebook cell 68 (code cell 30 of 51)
# -----------------------------------------------------------------------------
# 8.7 Visualiserar global PCA-översikt

# PCA sammanfattar transformerade features i två komponenter för diagnostisk visualisering.
# Analysen ändrar inte LOF-modellen, Risk Score eller den slutliga anomaliflaggan.


plt.figure(
    figsize=(
        12,
        6
    )
)

scatter_global = plt.scatter(
    plot_df["PC1"],
    plot_df["PC2"],
    c=plot_df["Risk_Score"],
    cmap="YlOrRd",
    alpha=0.5,
    s=20,
    norm=norm
)

plt.colorbar(
    scatter_global,
    label="Risk Score"
)

plt.xlabel(
    f"PC1 ({var_exp[0] * 100:.1f}% förklarad varians)",
    fontsize=10
)

plt.ylabel(
    f"PC2 ({var_exp[1] * 100:.1f}% förklarad varians)",
    fontsize=10
)

plt.title(
    "GLOBAL ÖVERSIKT: Riskfördelning i HEAVY-populationen",
    fontsize=14
)

plt.tight_layout()

plt.show()


# 8.8 Visualiserar PCA med aktiva anomalier markerade

# PCA sammanfattar transformerade features i två komponenter för diagnostisk visualisering.
# Analysen ändrar inte LOF-modellen, Risk Score eller den slutliga anomaliflaggan.


normal_mask = (
    plot_df[
        "Potential_Anomaly"
    ]
    .eq(0)
)

anomaly_mask = (
    plot_df[
        "Potential_Anomaly"
    ]
    .eq(1)
)

plt.figure(
    figsize=(
        12,
        6
    )
)

plt.scatter(
    plot_df.loc[
        normal_mask,
        "PC1"
    ],
    plot_df.loc[
        normal_mask,
        "PC2"
    ],
    color="lightgray",
    alpha=0.5,
    s=20,
    label="Normal observation"
)

plt.scatter(
    plot_df.loc[
        anomaly_mask,
        "PC1"
    ],
    plot_df.loc[
        anomaly_mask,
        "PC2"
    ],
    c=plot_df.loc[
        anomaly_mask,
        "Risk_Score"
    ],
    cmap="YlOrRd",
    norm=norm,
    edgecolors="black",
    linewidths=0.8,
    alpha=0.9,
    s=70,
    label="Aktiv anomali"
)

plt.xlabel(
    f"PC1 ({var_exp[0] * 100:.1f}% förklarad varians)",
    fontsize=10
)

plt.ylabel(
    f"PC2 ({var_exp[1] * 100:.1f}% förklarad varians)",
    fontsize=10
)

plt.title(
    "PCA-ÖVERSIKT: Aktiva anomalier i HEAVY-populationen",
    fontsize=14
)

plt.legend()

plt.tight_layout()

plt.show()

# -----------------------------------------------------------------------------
# Notebook cell 70 (code cell 31 of 51)
# -----------------------------------------------------------------------------
# 8.9 Sammanfattar PCA, Risk Score och aktiva anomalier

# LOF:s decision_function inverteras så att ett högre Risk Score motsvarar en mer lokalt avvikande observation.
# Värdet används för anomalitröskel, prioritering och diagnostiska analyser.


explained_variance_total = float(
    var_exp.sum()
    * 100
)

print(
    "STEG 8.9 | PCA-diagnostik:"
)

print(
    "STEG 8.9 | Förklarad varians i PC1:",
    f"{var_exp[0] * 100:.2f} procent"
)

print(
    "STEG 8.9 | Förklarad varians i PC2:",
    f"{var_exp[1] * 100:.2f} procent"
)

print(
    "STEG 8.9 | Sammanlagd förklarad varians:",
    f"{explained_variance_total:.2f} procent"
)

print(
    "STEG 8.9 | Risk Score, minimum:",
    f"{risk_min:.6f}"
)

print(
    "STEG 8.9 | Risk Score, maximum:",
    f"{plot_df['Risk_Score'].max():.6f}"
)

print(
    "STEG 8.9 | Antal aktiva anomalier i PCA-underlaget:",
    int(
        anomaly_mask.sum()
    )
)

print(
    "STEG 8.9 | PCA- och variansdiagnostiken är slutförd."
)

# -----------------------------------------------------------------------------
# Notebook cell 73 (code cell 32 of 51)
# -----------------------------------------------------------------------------
# 9.1 Jämför processade viktvärden med källdata



if "TransactionID" not in top_anomalies_only.columns:
    raise ValueError(
        "top_anomalies_only saknar TransactionID."
    )

anomaly_ids = (
    top_anomalies_only[
        "TransactionID"
    ]
    .dropna()
    .astype(int)
    .unique()
    .tolist()
)

if len(anomaly_ids) == 0:
    raise ValueError(
        "Det finns inga aktiva HEAVY-anomalier "
        "att kontrollera mot källdatan."
    )

result_df_mapped = (
    top_anomalies_only
    .set_index(
        "TransactionID"
    )[
        [
            "WeightIn",
            "WeightOut"
        ]
    ]
    .copy()
)


# 9.2 Läser motsvarande rader från källan

# Källtabellen läses på nytt och begränsas till de TransactionID som ingår i slutligt HEAVY-underlag.
# Endast viktkolumnerna hämtas eftersom kontrollen jämför källdata mot bearbetat resultat.


df_raw_source = (
    spark.read
    .format("delta")
    .load(
        "Tables/core/t_fl_transactions"
    )
)

raw_anomalies_df = (
    df_raw_source
    .filter(
        F.col(
            "TransactionID"
        )
        .isin(
            anomaly_ids
        )
    )
    .select(
        "TransactionID",
        "WeightIn",
        "WeightOut"
    )
    .toPandas()
)

if len(raw_anomalies_df) != len(anomaly_ids):
    raise ValueError(
        "Antalet hämtade källrader matchar inte "
        "antalet unika HEAVY-anomalier. "
        f"Förväntat: {len(anomaly_ids)}. "
        f"Hämtat: {len(raw_anomalies_df)}."
    )


# 9.3 Konverterar råvikter till numeriskt format

# Råvikternas textmarkörer, decimaltecken och ogiltiga värden normaliseras på samma sätt som i träningsflödet.
# Resultatet indexeras per TransactionID för en entydig jämförelse.


for column in [
    "WeightIn",
    "WeightOut"
]:
    raw_anomalies_df[column] = (
        raw_anomalies_df[column]
        .astype("string")
        .str
        .strip()
        .str
        .lower()
        .replace(
            {
                "null": pd.NA,
                "none": pd.NA,
                "": pd.NA
            }
        )
        .str
        .replace(
            ",",
            ".",
            regex=False
        )
    )

    raw_anomalies_df[column] = (
        pd.to_numeric(
            raw_anomalies_df[column],
            errors="coerce"
        )
    )

raw_df_mapped = (
    raw_anomalies_df
    .set_index(
        "TransactionID"
    )
)

print(
    "STEG 9.3 | Källdata för viktkontrollen har hämtats och förberetts."
)

print(
    "STEG 9.3 | Antal aktiva HEAVY-anomalier:",
    len(anomaly_ids)
)

print(
    "STEG 9.3 | Antal matchande källrader:",
    len(raw_anomalies_df)
)

print(
    "STEG 9.3 | WeightIn och WeightOut jämförs mot resultatet i nästa cell."
)

# -----------------------------------------------------------------------------
# Notebook cell 75 (code cell 33 of 51)
# -----------------------------------------------------------------------------
# 9.4 Sammanfogar källdata och resultat

# Källdata och slutresultat ansluts per TransactionID med separata suffix för råa och bearbetade vikter.
# Radantalet måste motsvara samtliga aktiva anomalier.


comparison_df = (
    raw_df_mapped
    .join(
        result_df_mapped,
        how="inner",
        lsuffix="_raw",
        rsuffix="_result"
    )
)

if len(comparison_df) != len(anomaly_ids):
    raise ValueError(
        "Jämförelseunderlaget innehåller fel antal rader. "
        f"Förväntat: {len(anomaly_ids)}. "
        f"Faktiskt: {len(comparison_df)}."
    )


# 9.5 Validerar nullvärden och ghost-rader

# Nullvärden, nollor och befintliga vikter jämförs mellan källa och resultat med numerisk tolerans.
# Kontrollen stoppar både ghost-nollor och oväntade förändringar av faktiska viktvärden.


print(
    "STEG 9.5 | ================================================="
)

print(
    "STEG 9.5 | MATEMATISK INTEGRITETSKONTROLL FÖR HEAVY"
)

print(
    "STEG 9.5 | ================================================="
)

integrity_summary = []

for column_name in [
    "WeightIn",
    "WeightOut"
]:
    raw_column = f"{column_name}_raw"
    result_column = f"{column_name}_result"

    raw_is_null = (
        comparison_df[raw_column]
        .isna()
    )

    result_is_zero = (
        comparison_df[result_column]
        .eq(0)
    )

    result_is_null = (
        comparison_df[result_column]
        .isna()
    )

    ghost_row_count = int(
        (
            raw_is_null
            & result_is_zero
        )
        .sum()
    )

    correctly_preserved_count = int(
        (
            raw_is_null
            & result_is_null
        )
        .sum()
    )

    raw_numeric = pd.to_numeric(
        comparison_df[raw_column],
        errors="coerce"
    ).astype(float)

    result_numeric = pd.to_numeric(
        comparison_df[result_column],
        errors="coerce"
    ).astype(float)

    both_values_exist = (
        raw_numeric.notna()
        & result_numeric.notna()
    )

    non_null_match_mask = pd.Series(
        False,
        index=comparison_df.index,
        dtype=bool
    )

    non_null_match_mask.loc[
        both_values_exist
    ] = np.isclose(
        raw_numeric.loc[
            both_values_exist
        ].to_numpy(
            dtype=float
        ),
        result_numeric.loc[
            both_values_exist
        ].to_numpy(
            dtype=float
        ),
        rtol=1e-9,
        atol=1e-9
    )

    expected_non_null_count = int(
        raw_numeric
        .notna()
        .sum()
    )

    matching_non_null_count = int(
        non_null_match_mask
        .sum()
    )

    integrity_summary.append(
        {
            "Variabel": column_name,
            "Bevarade_nullvärden": correctly_preserved_count,
            "Ghost_rader": ghost_row_count,
            "Matchande_icke_nullvärden": matching_non_null_count,
            "Förväntade_icke_nullvärden": expected_non_null_count
        }
    )
integrity_summary_df = pd.DataFrame(
    integrity_summary
)

display(
    integrity_summary_df
)

total_ghost_rows = int(
    integrity_summary_df[
        "Ghost_rader"
    ]
    .sum()
)

if total_ghost_rows > 0:
    raise ValueError(
        "Integritetskontrollen hittade "
        f"{total_ghost_rows} ghost-rader där "
        "ett nullvärde har blivit noll."
    )

mismatching_non_null_count = int(
    (
        integrity_summary_df[
            "Förväntade_icke_nullvärden"
        ]
        - integrity_summary_df[
            "Matchande_icke_nullvärden"
        ]
    )
    .sum()
)

if mismatching_non_null_count > 0:
    raise ValueError(
        "Integritetskontrollen hittade "
        f"{mismatching_non_null_count} viktvärden "
        "som skiljer sig mellan källa och resultat."
    )

print(
    "STEG 9.5 | Integritetskontroll godkänd."
)

print(
    "STEG 9.5 | Inga nullvärden har transformerats till noll."
)

print(
    "STEG 9.5 | Befintliga viktvärden matchar källdatan."
)

# -----------------------------------------------------------------------------
# Notebook cell 77 (code cell 34 of 51)
# -----------------------------------------------------------------------------
# 9.6 Visar stickprov på bevarade nullvärden i viktkolumnerna

# Blocket genomför den aktuella delen av HEAVY-flödet med bevarade index och tydliga kontrollpunkter.
# Resultatet lämnas i den form som nästa kodavsnitt förväntar sig.


null_sample = (
    comparison_df[
        comparison_df[
            "WeightIn_raw"
        ]
        .isna()
        |
        comparison_df[
            "WeightOut_raw"
        ]
        .isna()
    ]
    .head(5)
)

print(
    "STEG 9.6 | Stickprov på rader med saknad vikt:"
)

display(
    null_sample[
        [
            "WeightIn_raw",
            "WeightIn_result",
            "WeightOut_raw",
            "WeightOut_result"
        ]
    ]
)

print(
    "STEG 9.6 | Viktvärden och bevarade nullvärden är verifierade."
)

# -----------------------------------------------------------------------------
# Notebook cell 79 (code cell 35 of 51)
# -----------------------------------------------------------------------------
# 9.7 Analyserar anomalier över tid

# Blocket genomför den aktuella delen av HEAVY-flödet med bevarade index och tydliga kontrollpunkter.
# Resultatet lämnas i den form som nästa kodavsnitt förväntar sig.


def plot_anomaly_time_distribution(
    dataframe
):
    plot_data = dataframe.copy()

    plot_data[
        "StartDate"
    ] = pd.to_datetime(
        plot_data[
            "StartDate"
        ],
        errors="coerce"
    )

    plot_data = (
        plot_data
        .dropna(
            subset=[
                "StartDate"
            ]
        )
    )

    anomalies = (
        plot_data[
            plot_data[
                "Potential_Anomaly"
            ]
            .eq(1)
        ]
        .copy()
    )

    if anomalies.empty:
        print(
            "STEG 9.7 | Inga aktiva HEAVY-anomalier finns "
            "för tidsvisualisering."
        )

        return

    monthly_anomalies = (
        anomalies
        .set_index(
            "StartDate"
        )
        .resample(
            "M"
        )
        .size()
    )

    plt.figure(
        figsize=(
            14,
            6
        )
    )

    monthly_anomalies.plot(
        kind="line",
        marker="o",
        color="red",
        label="Antal aktiva anomalier"
    )

    plt.title(
        "Aktiva HEAVY-anomalier per månad",
        fontsize=15
    )

    plt.xlabel(
        "Månad",
        fontsize=11
    )

    plt.ylabel(
        "Antal anomalier",
        fontsize=11
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()

    plt.show()


plot_anomaly_time_distribution(
    final_results
)

# -----------------------------------------------------------------------------
# Notebook cell 81 (code cell 36 of 51)
# -----------------------------------------------------------------------------
# 9.8 Visar fördelningen av Risk Score och anomalitröskeln

# Numeriska fördelningar visas för att synliggöra spridning, skevhet och extrema värden.
# Analysen ger ett diagnostiskt underlag för logtransformering, skalning och tolkning av LOF-avstånd.


def plot_risk_distribution(
    dataframe,
    threshold
):
    risk_values = (
        dataframe[
            "Risk_Score"
        ]
        .dropna()
    )

    if risk_values.empty:
        print(
            "STEG 9.8 | Risk_Score saknar värden."
        )

        return

    plt.figure(
        figsize=(
            12,
            6
        )
    )

    sns.histplot(
        risk_values,
        bins=100,
        kde=True,
        color="teal"
    )

    plt.axvline(
        threshold,
        color="red",
        linestyle="--",
        label=(
            f"{ANOMALY_PERCENTILE:.1f}-percentilen "
            f"({threshold:.6f})"
        )
    )

    plt.title(
        "Fördelning av Risk Score i HEAVY-populationen",
        fontsize=14
    )

    plt.xlabel(
        "Risk Score",
        fontsize=12
    )

    plt.ylabel(
        "Antal observationer",
        fontsize=12
    )

    plt.yscale(
        "log"
    )

    plt.legend()

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.show()


print(
    "STEG 9.8 | Genererar fördelningsanalys för Risk Score..."
)

plot_risk_distribution(
    results_df,
    training_threshold
)

# -----------------------------------------------------------------------------
# Notebook cell 83 (code cell 37 of 51)
# -----------------------------------------------------------------------------
# 9.9 Analyserar featurekorrelationer

# Korrelationer visar linjära samband mellan transformerade features och Risk Score.
# Resultatet används som diagnostik och ska inte tolkas som att en feature orsakar anomalier.


correlation_data = (
    X_transformed_df
    .copy()
)

correlation_data[
    "Risk_Score"
] = (
    results_df[
        "Risk_Score"
    ]
)

correlation_columns = [
    column
    for column in clean_feature_names
    if (
        column in correlation_data.columns
        and correlation_data[
            column
        ]
        .nunique(
            dropna=True
        )
        > 1
    )
]

correlation_columns.append(
    "Risk_Score"
)

correlation_matrix = (
    correlation_data[
        correlation_columns
    ]
    .corr()
)

plt.figure(
    figsize=(
        12,
        10
    )
)

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    linewidths=0.5
)

plt.title(
    "Korrelationsanalys för transformerade HEAVY-features "
    "och Risk Score",
    fontsize=15
)

plt.tight_layout()

plt.show()

print(
    "STEG 9.9 | Features med variation i korrelationsanalysen:"
)

for column in correlation_columns:
    print(
        column
    )

print(
    "STEG 9.9 | Korrelationsanalysen är slutförd."
)

# -----------------------------------------------------------------------------
# Notebook cell 85 (code cell 38 of 51)
# -----------------------------------------------------------------------------
# 9.10 Skapar slutlig granskningslista

# Aktiva anomalier sammanställs med transaktionsuppgifter, Risk Score, trigger och historiska referensmått.
# Listan ger ett avgränsat underlag för manuell granskning utan att ändra den fullständiga resultatpopulationen.


columns_for_review = [
    "TransactionID",
    "StartDate",
    "Trigger",
    "Risk_Score",
    "Priority",
    "Amount",
    "Volume",
    "WeightIn",
    "WeightOut",
    "Payload_Mismatch_Score",
    "TransportTypeID",
    "SourcePlaceID",
    "DestPlaceID",
    "FuelID",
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

missing_review_columns = [
    column
    for column in columns_for_review
    if column not in top_anomalies_only.columns
]

if missing_review_columns:
    raise ValueError(
        "Granskningsunderlaget saknar följande "
        "kolumner: "
        f"{missing_review_columns}"
    )

review_list_df = (
    top_anomalies_only[
        columns_for_review
    ]
    .sort_values(
        by=[
            "Priority",
            "Risk_Score"
        ],
        ascending=[
            False,
            False
        ]
    )
    .head(
        1000
    )
    .reset_index(
        drop=True
    )
)


# 9.11 Formaterar granskningslistan

# Aktiva anomalier sammanställs med transaktionsuppgifter, Risk Score, trigger och historiska referensmått.
# Listan ger ett avgränsat underlag för manuell granskning utan att ändra den fullständiga resultatpopulationen.


rounding_rules = {
    "Risk_Score": 6,
    "Amount": 3,
    "Volume": 3,
    "WeightIn": 3,
    "WeightOut": 3,
    "Payload_Mismatch_Score": 4,
    "Occurrences_Per_Year": 3,
    "Fuel_Dest_Amount_Median": 3,
    "Amount_Bottom_2_Pct": 3,
    "Amount_Median": 3,
    "Amount_Top_2_Pct": 3,
    "WeightIn_Bottom_2_Pct": 3,
    "WeightIn_Median": 3,
    "WeightIn_Top_2_Pct": 3
}

for column, decimals in rounding_rules.items():
    review_list_df[column] = (
        pd.to_numeric(
            review_list_df[column],
            errors="coerce"
        )
        .round(
            decimals
        )
    )


# 9.12 Validerar granskningslistan

# Aktiva anomalier sammanställs med transaktionsuppgifter, Risk Score, trigger och historiska referensmått.
# Listan ger ett avgränsat underlag för manuell granskning utan att ändra den fullständiga resultatpopulationen.


if len(
    review_list_df
) != min(
    1000,
    active_anomaly_count
):
    raise ValueError(
        "Granskningslistan innehåller oväntat antal rader. "
        f"Förväntat: {min(1000, active_anomaly_count)}. "
        f"Faktiskt: {len(review_list_df)}."
    )

if review_list_df[
    "TransactionID"
].duplicated().any():
    raise ValueError(
        "Granskningslistan innehåller duplicerade "
        "TransactionID."
    )

if review_list_df[
    "Trigger"
].isna().any():
    raise ValueError(
        "Granskningslistan innehåller rader "
        "utan triggertext."
    )

if review_list_df[
    "Trigger"
].eq("").any():
    raise ValueError(
        "Granskningslistan innehåller tomma "
        "triggertexter."
    )

required_review_medians = [
    "Amount_Median",
    "Fuel_Dest_Amount_Median"
]

missing_review_medians = [
    column
    for column in required_review_medians
    if column not in review_list_df.columns
]

if missing_review_medians:
    raise ValueError(
        "Granskningslistan saknar obligatoriska historiska medianer: "
        f"{missing_review_medians}"
    )

print(
    "STEG 9.12 | Granskningslistan för HEAVY är skapad och validerad."
)

print(
    "STEG 9.12 | Antal transaktioner i granskningslistan:",
    len(review_list_df)
)

# -----------------------------------------------------------------------------
# Notebook cell 87 (code cell 39 of 51)
# -----------------------------------------------------------------------------
# 9.13 Visar slutlig granskningslista och triggerfördelning

print(
    "STEG 9.13 | Granskningslistan är skapad."
)

print(
    "STEG 9.13 | Antal transaktioner:",
    len(
        review_list_df
    )
)

print(
    "STEG 9.13 | Triggerfördelning i granskningslistan:"
)

print(
    review_list_df[
        "Trigger"
    ]
    .value_counts()
)

display(
    review_list_df
)

print(
    "STEG 9.13 | Granskningslistan är validerad."
)

# -----------------------------------------------------------------------------
# Notebook cell 90 (code cell 40 of 51)
# -----------------------------------------------------------------------------
# 10.1 Definierar MLflow-experiment

# Träningsparametrar, regelgränser och vald LOF-konfiguration loggas för reproducerbarhet.


mlflow.set_experiment(
    MLFLOW_EXPERIMENT_NAME
)


# 10.2 Startar MLflow-körning

# Modellutfall, populationens omfattning och baselineantal loggas som jämförbara mätvärden.


with mlflow.start_run(
    run_name="Fuel_Anomaly_LOF_HEAVY_V1"
) as run:
    current_run_id = (
        run.info.run_id
    )



    # MLflow-körningen loggar modell, parametrar, mätvärden och featurekontrakt för samma träningstillfälle.
    # Den registrerade modellversionen kopplas till körningens Run ID och pekas ut som Production enligt notebookens befintliga flöde.


    mlflow.log_params(
        {
            "clf__n_neighbors": (
                best_pipe
                .named_steps["clf"]
                .n_neighbors
            ),
            "clf__contamination": (
                best_pipe
                .named_steps["clf"]
                .contamination
            ),
            "lookback_years": LOOKBACK_YEARS,
            "anomaly_percentile": ANOMALY_PERCENTILE,
            "gridsearch_cv_folds": GRIDSEARCH_CV_FOLDS,
            "heavy_transport_type_ids": (
                ",".join(
                    str(value)
                    for value in HEAVY_TRANSPORT_TYPE_IDS
                )
            ),
            "rule_nano_amount_limit": (
                RULE_NANO_AMOUNT_LIMIT
            ),
            "rule_heavy_micro_limit": (
                RULE_HEAVY_MICRO_LIMIT
            ),

            "rule_payload_hard_anomaly_limit": (
                RULE_PAYLOAD_HARD_ANOMALY_LIMIT
            ),
            "rule_weight_diff_limit": (
                RULE_WEIGHT_DIFF_LIMIT
            ),
            "rule_min_group_count": (
                RULE_MIN_GROUP_COUNT
            ),
            "rule_amount_rank_min": (
                RULE_AMOUNT_RANK_MIN
            ),
            "rule_amount_rank_max": (
                RULE_AMOUNT_RANK_MAX
            ),
            "rule_rare_route_max_count_3y": (
                RULE_RARE_ROUTE_MAX_COUNT_3Y
            ),
            "rule_rare_route_max_count_prev_year": (
                RULE_RARE_ROUTE_MAX_COUNT_PREV_YEAR
            ),
            "rule_min_volume_deviation_pct": (
                RULE_MIN_VOLUME_DEVIATION_PCT
            )
        }
    )



    # MLflow-körningen loggar modell, parametrar, mätvärden och featurekontrakt för samma träningstillfälle.
    # Den registrerade modellversionen kopplas till körningens Run ID och pekas ut som Production enligt notebookens befintliga flöde.

    # anomaly_rate avser den slutliga andelen aktiva anomalier
    # efter verksamhetsregler och brusreducering.

    mlflow.log_metrics(
        {
            "anomaly_rate_percentage": float(
                anomaly_rate
            ),
            "threshold_99_5_percentile": float(
                training_threshold
            ),
            "model_anomaly_count": int(
                anomaly_count
            ),
            "active_anomaly_count": int(
                active_anomaly_count
            ),
            "training_row_count": int(
                len(X)
            ),
            "route_baseline_count": int(
                len(reference_table)
            ),
            "destination_baseline_count": int(
                len(fuel_dest_ref)
            ),
            "best_cv_score": float(
                grid_search.best_score_
            )
        }
    )



    # MLflow-körningen loggar modell, parametrar, mätvärden och featurekontrakt för samma träningstillfälle.
    # Den registrerade modellversionen kopplas till körningens Run ID och pekas ut som Production enligt notebookens befintliga flöde.


    schema_dict = {
        "expected_columns": (
            features_to_model
        ),
        "transformed_columns": (
            clean_feature_names
        ),
        "population": "HEAVY",
        "transport_type_ids": (
            HEAVY_TRANSPORT_TYPE_IDS
        ),
        "lookback_years": (
            LOOKBACK_YEARS
        ),
        "anomaly_percentile": (
            ANOMALY_PERCENTILE
        )
    }

    mlflow.log_dict(
        schema_dict,
        "feature_schema/features.json"
    )



    # MLflow-körningen loggar modell, parametrar, mätvärden och featurekontrakt för samma träningstillfälle.
    # Den registrerade modellversionen kopplas till körningens Run ID och pekas ut som Production enligt notebookens befintliga flöde.


    trigger_distribution_dict = {
        str(row["Typ av Anomali (Trigger)"]): {
            "count": int(
                row["Antal"]
            ),
            "share_percentage": float(
                row["Andel (%)"]
            )
        }
        for _, row in distribution_df.iterrows()
    }

    mlflow.log_dict(
        trigger_distribution_dict,
        "diagnostics/trigger_distribution.json"
    )


    mlflow.sklearn.log_model(
        sk_model=best_pipe,
        artifact_path="lof_model",
        registered_model_name=MODEL_NAME
    )

# -----------------------------------------------------------------------------
# Notebook cell 92 (code cell 41 of 51)
# -----------------------------------------------------------------------------
# MLflow-körningen loggar modell, parametrar, mätvärden och featurekontrakt för samma träningstillfälle.
## MLflow-körningen loggar modell, parametrar, mätvärden och featurekontrakt
# för samma träningstillfälle.
#
# Den registrerade modellversionen kopplas till körningens Run ID.
# Production-promovering genomförs endast när PROD-miljön har valts och
# promoveringen uttryckligen har aktiverats.


# =============================================================================
# 10.3 Hämtar modellversionen från den aktuella körningen
# =============================================================================

client = MlflowClient()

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

if not matching_versions:
    raise RuntimeError(
        "STEG 10.3 | Ingen registrerad modellversion hittades "
        "för den aktuella MLflow-körningen. "
        f"Modell={MODEL_NAME}, "
        f"run_id={current_run_id}."
    )

latest_version = max(
    int(
        model_version.version
    )
    for model_version in matching_versions
)

print(
    "STEG 10.3 | Registrerad modellversion har identifierats."
)

print(
    "STEG 10.3 | Modell:",
    MODEL_NAME
)

print(
    "STEG 10.3 | Version:",
    latest_version
)

print(
    "STEG 10.3 | Run ID:",
    current_run_id
)


# =============================================================================
# 10.4 Hanterar eventuell Production-promovering
# =============================================================================
# Modellen får endast flyttas till Production när produktionsmiljön har valts
# och Production-promoveringen uttryckligen har aktiverats.
#
# En DEV-körning registrerar modellen under DEV_MODEL_NAME men lämnar
# modellversionens stage och den ordinarie produktionsmodellen oförändrade.
# =============================================================================

should_promote_to_production = (
    MODEL_REGISTRATION_ENVIRONMENT == "PROD"
    and ALLOW_PRODUCTION_PROMOTION is True
    and MODEL_NAME == PRODUCTION_MODEL_NAME
)

if should_promote_to_production:
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=latest_version,
        stage="Production",
        archive_existing_versions=True
    )

    promotion_performed = True

    print(
        "STEG 10.4 | Modellversionen har flyttats till Production."
    )

    print(
        "STEG 10.4 | Modell:",
        MODEL_NAME
    )

    print(
        "STEG 10.4 | Version:",
        latest_version
    )

else:
    promotion_performed = False

    print(
        "STEG 10.4 | Ingen Production-promovering genomfördes."
    )

    print(
        "STEG 10.4 | Registreringsmiljö:",
        MODEL_REGISTRATION_ENVIRONMENT
    )

    print(
        "STEG 10.4 | Registrerad modell:",
        MODEL_NAME
    )

    print(
        "STEG 10.4 | Registrerad version:",
        latest_version
    )

    print(
        "STEG 10.4 | ALLOW_PRODUCTION_PROMOTION:",
        ALLOW_PRODUCTION_PROMOTION
    )

    print(
        "STEG 10.4 | Befintlig produktionsmodell har inte ändrats."
    )

# =============================================================================
# 10.5 Verifierar registrerad modellversion
# =============================================================================
# Modellversionen ska vara kopplad till aktuell MLflow-körning och registrerad
# under det modellnamn som styrs av vald registreringsmiljö.
#
# En DEV-version får inte ligga i Production. Om en Production-promovering har
# genomförts ska versionen ligga under produktionsmodellens namn och ha stage
# Production.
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
)

registration_status = str(
    registered_model_version.status
).upper()


# -----------------------------------------------------------------------------
# Verifierar modellnamn och Run ID
# -----------------------------------------------------------------------------

if registered_model_name != MODEL_NAME:
    raise RuntimeError(
        "STEG 10.5 | Den registrerade modellversionen har ett oväntat "
        "modellnamn. "
        f"Förväntat={MODEL_NAME}, "
        f"registrerat={registered_model_name}."
    )

if registered_run_id != str(current_run_id):
    raise RuntimeError(
        "STEG 10.5 | Den registrerade modellversionen är inte kopplad till "
        "den aktuella MLflow-körningen. "
        f"Förväntat run_id={current_run_id}, "
        f"registrerat run_id={registered_run_id}."
    )


# -----------------------------------------------------------------------------
# Verifierar registreringsstatus
# -----------------------------------------------------------------------------

if registration_status != "READY":
    raise RuntimeError(
        "STEG 10.5 | Modellversionen är inte färdigregistrerad. "
        f"Modell={MODEL_NAME}, "
        f"version={latest_version}, "
        f"status={registration_status!r}."
    )


# -----------------------------------------------------------------------------
# Verifierar DEV-körningen
# -----------------------------------------------------------------------------

if MODEL_REGISTRATION_ENVIRONMENT == "DEV":
    if MODEL_NAME != DEV_MODEL_NAME:
        raise RuntimeError(
            "STEG 10.5 | DEV-körningen använder inte DEV_MODEL_NAME. "
            f"Förväntat={DEV_MODEL_NAME}, "
            f"aktivt={MODEL_NAME}."
        )

    if promotion_performed:
        raise RuntimeError(
            "STEG 10.5 | Production-promovering har genomförts trots att "
            "registreringsmiljön är DEV."
        )

    if registered_stage.strip().lower() == "production":
        raise RuntimeError(
            "STEG 10.5 | DEV-versionen ligger felaktigt i Production."
        )


# -----------------------------------------------------------------------------
# Verifierar genomförd Production-promovering
# -----------------------------------------------------------------------------

if promotion_performed:
    if MODEL_REGISTRATION_ENVIRONMENT != "PROD":
        raise RuntimeError(
            "STEG 10.5 | Production-promovering har genomförts utanför "
            "PROD-miljön."
        )

    if MODEL_NAME != PRODUCTION_MODEL_NAME:
        raise RuntimeError(
            "STEG 10.5 | Production-promovering har genomförts för fel "
            "modellnamn. "
            f"Förväntat={PRODUCTION_MODEL_NAME}, "
            f"aktivt={MODEL_NAME}."
        )

    if registered_stage.strip().lower() != "production":
        raise RuntimeError(
            "STEG 10.5 | Modellversionen skulle ligga i Production, "
            f"men aktuell stage är {registered_stage!r}."
        )


# -----------------------------------------------------------------------------
# Verifierar registrering under produktionsnamnet utan promovering
# -----------------------------------------------------------------------------

if (
    MODEL_REGISTRATION_ENVIRONMENT == "PROD"
    and not promotion_performed
    and registered_stage.strip().lower() == "production"
):
    raise RuntimeError(
        "STEG 10.5 | Den nya versionen ligger i Production trots att "
        "Production-promovering inte genomfördes."
    )


# -----------------------------------------------------------------------------
# Skriver ut registreringsresultatet
# -----------------------------------------------------------------------------

print(
    "STEG 10.5 | Den registrerade modellversionen är verifierad."
)

print(
    "STEG 10.5 | Registreringsmiljö:",
    MODEL_REGISTRATION_ENVIRONMENT
)

print(
    "STEG 10.5 | Run ID:",
    registered_run_id
)

print(
    "STEG 10.5 | Modellnamn:",
    registered_model_name
)

print(
    "STEG 10.5 | Registrerad modellversion:",
    latest_version
)

print(
    "STEG 10.5 | Registreringsstatus:",
    registration_status
)

print(
    "STEG 10.5 | Aktuell stage:",
    registered_stage
)

print(
    "STEG 10.5 | Production-promovering genomförd:",
    promotion_performed
)

print(
    "STEG 10.5 | Antal träningsrader:",
    len(X)
)

print(
    "STEG 10.5 | Antal modellbaserade anomalier:",
    anomaly_count
)

print(
    "STEG 10.5 | Antal slutliga aktiva anomalier:",
    active_anomaly_count
)

print(
    "STEG 10.5 | Slutlig anomaliandel:",
    f"{anomaly_rate:.3f} procent"
)

print(
    "STEG 10.5 | Loggad anomalipercentil:"
)

# -----------------------------------------------------------------------------
# Notebook cell 94 (code cell 42 of 51)
# -----------------------------------------------------------------------------
# =============================================================================
# 10.6 Verifierar MLflow-körningen och slutlig registerstatus
# =============================================================================
# MLflow-körningen ska vara avslutad med status FINISHED.
#
# Modellversionen läses därefter tillbaka för att verifiera att modellnamn,
# Run ID, registerstatus och stage är stabila efter registreringen.
#
# Denna cell läser och verifierar MLflow-status men ändrar ingenting i
# Model Registry.
# =============================================================================

registered_run = mlflow.get_run(
    current_run_id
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
# Läser tillbaka modellversionen
# -----------------------------------------------------------------------------

verified_model_version = client.get_model_version(
    name=MODEL_NAME,
    version=latest_version
)

verified_model_name = str(
    verified_model_version.name
)

verified_run_id = str(
    verified_model_version.run_id
)

verified_stage = str(
    verified_model_version.current_stage
).strip()

verified_registration_status = str(
    verified_model_version.status
).strip().upper()

# -----------------------------------------------------------------------------
# Verifierar registerstatus
# -----------------------------------------------------------------------------

if verified_registration_status != "READY":
    raise RuntimeError(
        "STEG 10.6 | Modellversionen har inte registerstatus READY. "
        f"Modell={verified_model_name}, "
        f"version={latest_version}, "
        f"status={verified_registration_status!r}."
    )

# -----------------------------------------------------------------------------
# Verifierar att registreringen är oförändrad
# -----------------------------------------------------------------------------

if verified_model_name != MODEL_NAME:
    raise RuntimeError(
        "STEG 10.6 | Modellnamnet ändrades mellan registrering och "
        "slutverifiering. "
        f"Förväntat modellnamn={MODEL_NAME}, "
        f"verifierat modellnamn={verified_model_name}."
    )

if verified_run_id != str(current_run_id):
    raise RuntimeError(
        "STEG 10.6 | Modellversionens run_id ändrades mellan registrering "
        "och slutverifiering. "
        f"Förväntat run_id={current_run_id}, "
        f"verifierat run_id={verified_run_id}."
    )

if verified_stage != registered_stage:
    raise RuntimeError(
        "STEG 10.6 | Modellversionens stage ändrades mellan registrering "
        "och slutverifiering. "
        f"Stage i steg 10.5={registered_stage!r}, "
        f"stage i steg 10.6={verified_stage!r}."
    )


# -----------------------------------------------------------------------------
# Slutlig kontroll av DEV-körningen
# -----------------------------------------------------------------------------

if MODEL_REGISTRATION_ENVIRONMENT == "DEV":
    if verified_model_name != DEV_MODEL_NAME:
        raise RuntimeError(
            "STEG 10.6 | DEV-versionen är registrerad under fel modellnamn. "
            f"Förväntat={DEV_MODEL_NAME}, "
            f"verifierat={verified_model_name}."
        )

    if promotion_performed:
        raise RuntimeError(
            "STEG 10.6 | Säkerhetskontrollen misslyckades. "
            "Production-promovering har genomförts i DEV-miljön."
        )

    if verified_stage.strip().lower() == "production":
        raise RuntimeError(
            "STEG 10.6 | Säkerhetskontrollen misslyckades. "
            "DEV-versionen ligger i Production."
        )

# -----------------------------------------------------------------------------
# Slutlig kontroll av genomförd Production-promovering
# -----------------------------------------------------------------------------

if promotion_performed:
    if MODEL_REGISTRATION_ENVIRONMENT != "PROD":
        raise RuntimeError(
            "STEG 10.6 | Production-promovering har genomförts utanför "
            "PROD-miljön."
        )

    if verified_model_name != PRODUCTION_MODEL_NAME:
        raise RuntimeError(
            "STEG 10.6 | Den promoverade versionen är registrerad under "
            "fel modellnamn. "
            f"Förväntat={PRODUCTION_MODEL_NAME}, "
            f"verifierat={verified_model_name}."
        )

    if verified_stage.strip().lower() != "production":
        raise RuntimeError(
            "STEG 10.6 | Den promoverade versionen ligger inte i Production. "
            f"Aktuell stage={verified_stage!r}."
        )

# -----------------------------------------------------------------------------
# Slutlig kontroll av PROD-körning utan promovering
# -----------------------------------------------------------------------------

if (
    MODEL_REGISTRATION_ENVIRONMENT == "PROD"
    and not promotion_performed
):
    if verified_model_name != PRODUCTION_MODEL_NAME:
        raise RuntimeError(
            "STEG 10.6 | PROD-körningen är registrerad under fel "
            "modellnamn. "
            f"Förväntat={PRODUCTION_MODEL_NAME}, "
            f"verifierat={verified_model_name}."
        )

    if verified_stage.strip().lower() == "production":
        raise RuntimeError(
            "STEG 10.6 | Modellversionen ligger i Production trots att "
            "Production-promovering inte genomfördes."
        )

# -----------------------------------------------------------------------------
# Sammanfattar slutverifieringen
# -----------------------------------------------------------------------------

print(
    "STEG 10.6 | MLflow-registreringen är slutverifierad."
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
    verified_model_name
)

print(
    "STEG 10.6 | Modellversion:",
    latest_version
)

print(
    "STEG 10.6 | Registerstatus:",
    verified_registration_status
)

print(
    "STEG 10.6 | Aktuell stage:",
    verified_stage
)

print(
    "STEG 10.6 | Run ID-matchning:",
    verified_run_id == str(current_run_id)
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
# Notebook cell 97 (code cell 43 of 51)
# -----------------------------------------------------------------------------

# 11.1 Definierar percentilfunktioner

# Percentilfunktionerna kapslar de tre nivåer som används i ruttbaselinens mängd- och viktintervall.
# Samma funktioner återanvänds konsekvent i gruppaggregeringen.


def q02(values):
    return values.quantile(
        0.02
    )


def q50(values):
    return values.quantile(
        0.50
    )


def q98(values):
    return values.quantile(
        0.98
    )


# 11.2 Validerar datumkolumn och baselineperiod

# Historiska rutter och destinationer sammanfattas per fastställd gruppnyckel.
# Referenserna används av verksamhetsreglerna och sparas för senare HEAVY-scoring.


pdf["StartDate"] = pd.to_datetime(
    pdf["StartDate"],
    errors="coerce"
)

invalid_start_date_count = int(
    pdf["StartDate"]
    .isna()
    .sum()
)

if invalid_start_date_count > 0:
    raise ValueError(
        "StartDate innehåller "
        f"{invalid_start_date_count} ogiltiga värden."
    )

min_date = (
    pdf["StartDate"]
    .min()
)

max_date = (
    pdf["StartDate"]
    .max()
)

total_days = (
    max_date
    - min_date
).days

total_years = max(
    total_days
    / 365.25,
    1.0
)

previous_year = (
    end_date.year
    - 1
)

pdf["Is_Prev_Year"] = (
    pdf["StartDate"]
    .dt
    .year
    .eq(
        previous_year
    )
    .astype(int)
)


# 11.3 Normaliserar gruppnycklar

# Rutt- och destinationsnycklar definieras och normaliseras till heltal före gruppering.
# Reservvärdet minus ett gör saknade nycklar synliga för den efterföljande valideringen.


route_group_cols = [
    "FuelID",
    "TransportTypeID",
    "SourcePlaceID",
    "DestPlaceID"
]

destination_group_cols = [
    "FuelID",
    "DestPlaceID"
]

for column in route_group_cols:
    pdf[column] = (
        pd.to_numeric(
            pdf[column],
            errors="coerce"
        )
        .fillna(-1)
        .astype(int)
    )

print(
    "STEG 11.3 | Underlaget för HEAVYs scoringbaselines är förberett."
)

print(
    "STEG 11.3 | Baselineperiod:",
    min_date.date(),
    "till",
    max_date.date()
)

print(
    "STEG 11.3 | Periodens längd:",
    f"{total_years:.1f}",
    "år"
)

print(
    "STEG 11.3 | Föregående kalenderår:",
    previous_year
)

# -----------------------------------------------------------------------------
# Notebook cell 99 (code cell 44 of 51)
# -----------------------------------------------------------------------------
# 11.4 Skapar historisk ruttbaseline

# Historiska rutter och destinationer sammanfattas per fastställd gruppnyckel.
# Referenserna används av verksamhetsreglerna och sparas för senare HEAVY-scoring.


route_baseline_pd = (
    pdf
    .groupby(
        route_group_cols
    )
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

route_baseline_pd[
    "Occurrences_Per_Year"
] = (
    route_baseline_pd[
        "Route_Occurrence_Count3Y"
    ]
    / total_years
)


# 11.5 Konverterar baselinekolumner till tydliga datatyper

# Historiska rutter och destinationer sammanfattas per fastställd gruppnyckel.
# Referenserna används av verksamhetsreglerna och sparas för senare HEAVY-scoring.


integer_route_columns = [
    "FuelID",
    "TransportTypeID",
    "SourcePlaceID",
    "DestPlaceID",
    "Route_Occurrence_Count3Y",
    "Route_Occurrence_CountPrevYear"
]

required_decimal_route_columns = [
    "Amount_Bottom_2_Pct",
    "Amount_Median",
    "Amount_Top_2_Pct",
    "Occurrences_Per_Year"
]

nullable_weight_route_columns = [
    "WeightIn_Bottom_2_Pct",
    "WeightIn_Median",
    "WeightIn_Top_2_Pct"
]

for column in required_decimal_route_columns:
    route_baseline_pd[column] = (
        pd.to_numeric(
            route_baseline_pd[column],
            errors="coerce"
        )
        .astype(float)
    )

for column in nullable_weight_route_columns:
    route_baseline_pd[column] = (
        pd.to_numeric(
            route_baseline_pd[column],
            errors="coerce"
        )
        .astype(float)
    )

# -----------------------------------------------------------------------------
# Notebook cell 101 (code cell 45 of 51)
# -----------------------------------------------------------------------------
# 11.6 Validerar ruttbaselinen

# Historiska rutter och destinationer sammanfattas per fastställd gruppnyckel.
# Referenserna används av verksamhetsreglerna och sparas för senare HEAVY-scoring.


expected_route_columns = [
    "FuelID",
    "TransportTypeID",
    "SourcePlaceID",
    "DestPlaceID",
    "Route_Occurrence_Count3Y",
    "Route_Occurrence_CountPrevYear",
    "Amount_Bottom_2_Pct",
    "Amount_Median",
    "Amount_Top_2_Pct",
    "WeightIn_Bottom_2_Pct",
    "WeightIn_Median",
    "WeightIn_Top_2_Pct",
    "Occurrences_Per_Year"
]

if (
    route_baseline_pd.columns.tolist()
    != expected_route_columns
):
    raise ValueError(
        "Ruttreferensens kolumner matchar inte "
        "det förväntade scoringkontraktet. "
        f"Faktiska kolumner: "
        f"{route_baseline_pd.columns.tolist()}"
    )

duplicate_route_count = int(
    route_baseline_pd
    .duplicated(
        subset=route_group_cols
    )
    .sum()
)

if duplicate_route_count > 0:
    raise ValueError(
        "Ruttreferensen innehåller "
        f"{duplicate_route_count} duplicerade rutter."
    )

unexpected_route_transport_types = sorted(
    set(
        route_baseline_pd[
            "TransportTypeID"
        ]
        .unique()
        .tolist()
    )
    - set(
        HEAVY_TRANSPORT_TYPE_IDS
    )
)

if unexpected_route_transport_types:
    raise ValueError(
        "Ruttreferensen innehåller oväntade "
        "TransportTypeID: "
        f"{unexpected_route_transport_types}"
    )

invalid_route_counts = int(
    route_baseline_pd[
        "Route_Occurrence_Count3Y"
    ]
    .le(0)
    .sum()
)

if invalid_route_counts > 0:
    raise ValueError(
        "Route_Occurrence_Count3Y innehåller "
        f"{invalid_route_counts} icke-positiva värden."
    )

nullable_route_baseline_columns = [
    "WeightIn_Bottom_2_Pct",
    "WeightIn_Median",
    "WeightIn_Top_2_Pct"
]

required_non_null_route_columns = [
    column
    for column in expected_route_columns
    if column not in nullable_route_baseline_columns
]

unexpected_route_null_counts = {
    column: int(
        route_baseline_pd[column]
        .isna()
        .sum()
    )
    for column in required_non_null_route_columns
    if route_baseline_pd[column].isna().any()
}

if unexpected_route_null_counts:
    raise ValueError(
        "Ruttreferensen innehåller oväntade nullvärden "
        "i obligatoriska kolumner: "
        f"{unexpected_route_null_counts}"
    )

print(
    "STEG 11.6 | Rutter utan giltig WeightIn-historik:",
    int(
        route_baseline_pd[
            "WeightIn_Median"
        ]
        .isna()
        .sum()
    )
)

print(
    "STEG 11.6 | Ruttreferensen är validerad."
)

print(
    "STEG 11.6 | Antal unika HEAVY-rutter:",
    len(
        route_baseline_pd
    )
)

invalid_route_key_counts = {
    column: int(
        route_baseline_pd[column]
        .eq(-1)
        .sum()
    )
    for column in route_group_cols
    if route_baseline_pd[column].eq(-1).any()
}

if invalid_route_key_counts:
    raise ValueError(
        "Ruttreferensen innehåller ogiltiga reservnycklar: "
        f"{invalid_route_key_counts}"
    )

# -----------------------------------------------------------------------------
# Verifierar ruttbaselinens skrivmål
# -----------------------------------------------------------------------------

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
        "STEG 11.7 | Skrivningen stoppades eftersom den aktiva "
        "ruttbaselinetabellen inte motsvarar vald miljö. "
        f"Miljö={MODEL_REGISTRATION_ENVIRONMENT}, "
        f"förväntad tabell={expected_route_baseline_table_name}, "
        f"aktiv tabell={ROUTE_BASELINE_TABLE_NAME}."
    )

# 11.7 Sparar ruttbaselinen

# Historiska rutter och destinationer sammanfattas per fastställd gruppnyckel.
# Referenserna används av verksamhetsreglerna och sparas för senare HEAVY-scoring.


spark_route_baseline = (
    spark.createDataFrame(
        route_baseline_pd
    )
)

(
    spark_route_baseline
    .write
    .format("delta")
    .mode("overwrite")
    .option(
        "overwriteSchema",
        "true"
    )
    .saveAsTable(
        ROUTE_BASELINE_TABLE_NAME
    )
)

print(
    "STEG 11.7 | HEAVY-ruttreferensen är sparad i:",
    ROUTE_BASELINE_TABLE_NAME
)

# -----------------------------------------------------------------------------
# Notebook cell 103 (code cell 46 of 51)
# -----------------------------------------------------------------------------
# 11.8 Läser tillbaka och kontrollerar sparad ruttbaseline

# Historiska rutter och destinationer sammanfattas per fastställd gruppnyckel.
# Referenserna används av verksamhetsreglerna och sparas för senare HEAVY-scoring.

# Denna cell ändrar inte tabellen.

if not spark.catalog.tableExists(
    ROUTE_BASELINE_TABLE_NAME
):
    raise RuntimeError(
        "Den sparade HEAVY-ruttbaselinen kunde inte hittas: "
        f"{ROUTE_BASELINE_TABLE_NAME}"
    )

saved_route_baseline_check = (
    spark.read
    .table(
        ROUTE_BASELINE_TABLE_NAME
    )
)

saved_route_row_count = (
    saved_route_baseline_check
    .count()
)

print(
    "STEG 11.8 | Sparad ruttbaseline har lästs tillbaka."
)

print(
    "STEG 11.8 | Tabellnamn:",
    ROUTE_BASELINE_TABLE_NAME
)

print(
    "STEG 11.8 | Antal sparade rutter:",
    saved_route_row_count
)

print(
    "STEG 11.8 | Sparade kolumner:",
    saved_route_baseline_check.columns
)

# -----------------------------------------------------------------------------
# Notebook cell 105 (code cell 47 of 51)
# -----------------------------------------------------------------------------
# 11.9 Skapar destinationsbaseline och ange datatyper

# Historiska rutter och destinationer sammanfattas per fastställd gruppnyckel.
# Referenserna används av verksamhetsreglerna och sparas för senare HEAVY-scoring.


destination_baseline_pd = (
    pdf
    .groupby(
        destination_group_cols
    )
    .agg(
        Fuel_Dest_Historical_Count=(
            "TransactionID",
            "count"
        ),
        Fuel_Dest_Amount_Median=(
            "Amount",
            q50
        )
    )
    .reset_index()
)

destination_integer_columns = [
    "FuelID",
    "DestPlaceID",
    "Fuel_Dest_Historical_Count"
]

for column in destination_integer_columns:
    destination_baseline_pd[column] = (
        pd.to_numeric(
            destination_baseline_pd[column],
            errors="coerce"
        )
        .fillna(0)
        .astype("int64")
    )

destination_baseline_pd[
    "Fuel_Dest_Amount_Median"
] = (
    pd.to_numeric(
        destination_baseline_pd[
            "Fuel_Dest_Amount_Median"
        ],
        errors="coerce"
    )
    .astype(float)
)

# -----------------------------------------------------------------------------
# Notebook cell 107 (code cell 48 of 51)
# -----------------------------------------------------------------------------
# 11.10 Validerar destinationsbaselinen

# Historiska rutter och destinationer sammanfattas per fastställd gruppnyckel.
# Referenserna används av verksamhetsreglerna och sparas för senare HEAVY-scoring.


expected_destination_columns = [
    "FuelID",
    "DestPlaceID",
    "Fuel_Dest_Historical_Count",
    "Fuel_Dest_Amount_Median"
]

if (
    destination_baseline_pd.columns.tolist()
    != expected_destination_columns
):
    raise ValueError(
        "Destinationsreferensens kolumner matchar "
        "inte det förväntade scoringkontraktet. "
        f"Faktiska kolumner: "
        f"{destination_baseline_pd.columns.tolist()}"
    )

duplicate_destination_count = int(
    destination_baseline_pd
    .duplicated(
        subset=destination_group_cols
    )
    .sum()
)

if duplicate_destination_count > 0:
    raise ValueError(
        "Destinationsreferensen innehåller "
        f"{duplicate_destination_count} duplicerade "
        "artikel- och mottagarplatskombinationer."
    )

invalid_destination_counts = int(
    destination_baseline_pd[
        "Fuel_Dest_Historical_Count"
    ]
    .le(0)
    .sum()
)

if invalid_destination_counts > 0:
    raise ValueError(
        "Fuel_Dest_Historical_Count innehåller "
        f"{invalid_destination_counts} icke-positiva värden."
    )

missing_destination_median_count = int(
    destination_baseline_pd[
        "Fuel_Dest_Amount_Median"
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
    destination_baseline_pd[
        "Fuel_Dest_Amount_Median"
    ]
    .lt(0)
    .sum()
)

if invalid_destination_median_count > 0:
    raise ValueError(
        "Fuel_Dest_Amount_Median innehåller "
        f"{invalid_destination_median_count} negativa värden."
    )

if destination_baseline_pd.isna().any().any():
    null_columns = (
        destination_baseline_pd
        .columns[
            destination_baseline_pd
            .isna()
            .any()
        ]
        .tolist()
    )

    raise ValueError(
        "Destinationsreferensen innehåller "
        "oväntade nullvärden i följande kolumner: "
        f"{null_columns}"
    )

print(
    "STEG 11.10 | Destinationsreferensen är validerad."
)

print(
    "STEG 11.10 | Antal unika artikel- och "
    "mottagarplatskombinationer:",
    len(
        destination_baseline_pd
    )
)

# -----------------------------------------------------------------------------
# Verifierar destinationsbaselinens skrivmål
# -----------------------------------------------------------------------------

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

# 11.11 Sparar destinationsbaselinen

# Historiska rutter och destinationer sammanfattas per fastställd gruppnyckel.
# Referenserna används av verksamhetsreglerna och sparas för senare HEAVY-scoring.


spark_destination_baseline = (
    spark.createDataFrame(
        destination_baseline_pd
    )
)

(
    spark_destination_baseline
    .write
    .format("delta")
    .mode("overwrite")
    .option(
        "overwriteSchema",
        "true"
    )
    .saveAsTable(
        DESTINATION_BASELINE_TABLE_NAME
    )
)

print(
    "STEG 11.11 | HEAVY-destinationsreferensen är sparad i:",
    DESTINATION_BASELINE_TABLE_NAME
)

# -----------------------------------------------------------------------------
# Notebook cell 109 (code cell 49 of 51)
# -----------------------------------------------------------------------------
# 11.12 Läser tillbaka och verifierar sparade tabeller

# De sparade Delta-tabellerna läses tillbaka och jämförs med de beräknade schema- och radantalskontrakten.
# Återläsningen verifierar att skrivningen gav de tabeller som scoringen förväntar sig.


saved_route_baseline = (
    spark.read.table(
        ROUTE_BASELINE_TABLE_NAME
    )
)

saved_destination_baseline = (
    spark.read.table(
        DESTINATION_BASELINE_TABLE_NAME
    )
)

saved_route_columns = (
    saved_route_baseline
    .columns
)

saved_destination_columns = (
    saved_destination_baseline
    .columns
)

if saved_route_columns != expected_route_columns:
    raise ValueError(
        "Det sparade ruttschemat matchar inte "
        "scoringkontraktet. "
        f"Sparade kolumner: {saved_route_columns}"
    )

if (
    saved_destination_columns
    != expected_destination_columns
):
    raise ValueError(
        "Det sparade destinationsschemat matchar "
        "scoringkontraktet. "
        f"Sparade kolumner: "
        f"{saved_destination_columns}"
    )

saved_route_count = (
    saved_route_baseline
    .count()
)

saved_destination_count = (
    saved_destination_baseline
    .count()
)

if saved_route_count != len(
    route_baseline_pd
):
    raise ValueError(
        "Antalet sparade ruttrader matchar inte "
        "det beräknade antalet. "
        f"Beräknat: {len(route_baseline_pd)}. "
        f"Sparat: {saved_route_count}."
    )

if saved_destination_count != len(
    destination_baseline_pd
):
    raise ValueError(
        "Antalet sparade destinationsrader matchar "
        "inte det beräknade antalet. "
        f"Beräknat: {len(destination_baseline_pd)}. "
        f"Sparat: {saved_destination_count}."
    )


# 11.13 Visar slutlig sammanställning

# Scheman, tabellnamn och radantal sammanfattas efter återläsningen.
# Utskriften ger en sista teknisk kontroll av båda HEAVY-referenstabellerna.


print(
    "STEG 11.13 | Sparat schema för HEAVY-ruttreferensen:"
)

saved_route_baseline.printSchema()

print(
    "STEG 11.13 | Sparat schema för HEAVY-destinationsreferensen:"
)

saved_destination_baseline.printSchema()

print(
    "STEG 11.13 | HEAVY-baselines är sparade och verifierade."
)

print(
    "STEG 11.13 | Rutttabell:",
    ROUTE_BASELINE_TABLE_NAME
)

print(
    "STEG 11.13 | Antal sparade rutter:",
    saved_route_count
)

print(
    "STEG 11.13 | Destinationstabell:",
    DESTINATION_BASELINE_TABLE_NAME
)

print(
    "STEG 11.13 | Antal sparade artikel- och "
    "mottagarplatskombinationer:",
    saved_destination_count
)

print(
    "STEG 11.13 | Baselinetabellerna är återlästa och verifierade."
)

# -----------------------------------------------------------------------------
# Notebook cell 111 (code cell 50 of 51)
# -----------------------------------------------------------------------------
# =============================================================================
# 11.14 Verifierar de aktiva baselinetabellerna
# =============================================================================
# Tabellen som verifieras styrs av samma miljökonfiguration som modellnamnet
# och baselineskrivningen.
#
# DEV verifierar:
#   fuel_baseline_metrics_HEAVY_DEV
#   fuel_dest_baseline_HEAVY_DEV
#
# PROD verifierar:
#   fuel_baseline_metrics_HEAVY
#   fuel_dest_baseline_HEAVY
#
# Inga tabellnamn hårdkodas i detta steg.
# =============================================================================

scoring_route_table_name = (
    ROUTE_BASELINE_TABLE_NAME
)

scoring_destination_table_name = (
    DESTINATION_BASELINE_TABLE_NAME
)


# -----------------------------------------------------------------------------
# Verifierar att de aktiva tabellerna finns
# -----------------------------------------------------------------------------

if not spark.catalog.tableExists(
    scoring_route_table_name
):
    raise RuntimeError(
        "STEG 11.14 | Den aktiva ruttbaselinetabellen saknas. "
        f"Miljö={MODEL_REGISTRATION_ENVIRONMENT}, "
        f"tabell={scoring_route_table_name}."
    )

if not spark.catalog.tableExists(
    scoring_destination_table_name
):
    raise RuntimeError(
        "STEG 11.14 | Den aktiva destinationsbaselinetabellen saknas. "
        f"Miljö={MODEL_REGISTRATION_ENVIRONMENT}, "
        f"tabell={scoring_destination_table_name}."
    )


# -----------------------------------------------------------------------------
# Läser de aktiva baselinetabellerna
# -----------------------------------------------------------------------------

scoring_route_table = (
    spark.read
    .table(
        scoring_route_table_name
    )
)

scoring_destination_table = (
    spark.read
    .table(
        scoring_destination_table_name
    )
)


# -----------------------------------------------------------------------------
# Verifierar att tabellerna innehåller data
# -----------------------------------------------------------------------------

scoring_route_table_row_count = (
    scoring_route_table.count()
)

scoring_destination_table_row_count = (
    scoring_destination_table.count()
)

if scoring_route_table_row_count <= 0:
    raise RuntimeError(
        "STEG 11.14 | Den aktiva ruttbaselinetabellen är tom. "
        f"Tabell={scoring_route_table_name}."
    )

if scoring_destination_table_row_count <= 0:
    raise RuntimeError(
        "STEG 11.14 | Den aktiva destinationsbaselinetabellen är tom. "
        f"Tabell={scoring_destination_table_name}."
    )


# -----------------------------------------------------------------------------
# Sammanfattar verifieringen
# -----------------------------------------------------------------------------

print(
    "STEG 11.14 | De aktiva baselinetabellerna kan läsas."
)

print(
    "STEG 11.14 | Miljö:",
    MODEL_REGISTRATION_ENVIRONMENT
)

print(
    "STEG 11.14 | Ruttabell:",
    scoring_route_table_name,
    "| antal rader:",
    scoring_route_table_row_count
)

print(
    "STEG 11.14 | Destinationstabell:",
    scoring_destination_table_name,
    "| antal rader:",
    scoring_destination_table_row_count
)

# -----------------------------------------------------------------------------
# Notebook cell 113 (code cell 51 of 51)
# -----------------------------------------------------------------------------
# =============================================================================
# 11.15 Läser och visar aktiv destinationsbaseline
# =============================================================================
# Destinationsbaselinen läses från den tabell som hör till den aktiva miljön.
#
# DEV läser:
#   fuel_dest_baseline_HEAVY_DEV
#
# PROD läser:
#   fuel_dest_baseline_HEAVY
# =============================================================================

if not spark.catalog.tableExists(
    DESTINATION_BASELINE_TABLE_NAME
):
    raise RuntimeError(
        "STEG 11.15 | Destinationsbaselinetabellen saknas. "
        f"Miljö={MODEL_REGISTRATION_ENVIRONMENT}, "
        f"tabell={DESTINATION_BASELINE_TABLE_NAME}."
    )

heavy_destination_baseline = (
    spark.read
    .table(
        DESTINATION_BASELINE_TABLE_NAME
    )
)

print(
    "STEG 11.15 | Aktiv miljö:",
    MODEL_REGISTRATION_ENVIRONMENT
)

print(
    "STEG 11.15 | Läser destinationsbaseline:",
    DESTINATION_BASELINE_TABLE_NAME
)

heavy_destination_baseline.printSchema()

display(
    heavy_destination_baseline
    .orderBy(
        "FuelID",
        "DestPlaceID"
    )
)
