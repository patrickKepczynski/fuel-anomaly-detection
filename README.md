# Fuel Transaction Anomaly Detection

**End-to-end industrial anomaly detection with Microsoft Fabric, PySpark, unsupervised machine learning, SHAP and Power BI.**

[![Python](https://img.shields.io/badge/Python-Data%20%26%20AI-3776AB)](https://www.python.org/)
[![Microsoft Fabric](https://img.shields.io/badge/Microsoft%20Fabric-Data%20Engineering-117865)](https://learn.microsoft.com/fabric/)
[![PySpark](https://img.shields.io/badge/PySpark-Distributed%20Processing-E25A1C)](https://spark.apache.org/docs/latest/api/python/)
[![Delta Lake](https://img.shields.io/badge/Delta%20Lake-Lakehouse-00ADD8)](https://delta.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E)](https://scikit-learn.org/)
[![MLflow](https://img.shields.io/badge/MLflow-MLOps-0194E2)](https://mlflow.org/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-8B5CF6)](https://shap.readthedocs.io/)
[![Power BI](https://img.shields.io/badge/Power%20BI-Business%20Intelligence-F2C811)](https://www.microsoft.com/power-platform/products/power-bi)
[![Deployment](https://img.shields.io/badge/Deployment-Production-2E8B57)](#business-impact)

> [!IMPORTANT]
> **Deployment status — delivered to production.** This solution was developed during my industry placement (LIA) and degree project at Söderenergi AB and is used by the fuel department. The production environment is internal and is not publicly accessible. This repository presents the architecture, implementation approach and historical evidence, rather than a live demo.

**English** · [Svenska](#svenska)

## Overview

The fuel department needs to identify unusual deliveries and internal fuel movements amongst thousands of transactions. Manual investigation is particularly difficult when a quantity that is entirely normal for a train or ship may be very unusual for a truck, or when anomalies depend on the combination of route, fuel, destination and registered weight.

I designed and delivered a production solution that turns this manual, reactive process into **automated, explainable and proactive anomaly detection**. The project integrates data engineering, unsupervised machine learning, business rules, MLOps and business intelligence in Microsoft Fabric, while keeping the final decision with the fuel department.

## Business impact

| Metric | Before | After |
| --- | ---: | ---: |
| Approximate annual anomaly findings / review candidates | ~30 manually discovered | ~400 automatically flagged |
| Monitoring | Manual investigation | Daily automated scoring |
| Investigation | Ad hoc checks | Prioritised and explained findings in Power BI |
| Delivery | Manual follow-up | Automated twice-weekly emails with Copilot summaries |

**Approximately 13× as many potential findings for investigation annually.** The system is used in operational follow-up, allowing the fuel department to investigate transactions that may previously have gone unnoticed.

*The manual baseline is an approximate operational estimate. The automated figure is annualised from the scoring notebook's roughly two-year reporting window, not a measured calendar-year total or a count of confirmed errors. The comparison describes the scale of automated review candidates, not a validated increase in precision, recall or detection of actual errors.*

## Power BI report screenshots

The production Power BI report combines anomaly KPIs, interactive filters, trends, contextual tooltips and transaction-level investigation.

![Power BI fuel anomaly report — overview and prioritised findings](docs/screenshots/report-overview.webp)

*Original production report. Supplier, source and destination names have been redacted for confidentiality.*

## Tech stack

| Area | Technologies |
| --- | --- |
| Data engineering | Microsoft Fabric, Lakehouse, shortcuts, PySpark, SQL, Delta Lake |
| Machine learning | Python, pandas, NumPy, scikit-learn, Local Outlier Factor |
| Explainability and MLOps | SHAP, MLflow, scheduled Fabric pipelines |
| Business intelligence | Power BI, semantic modelling, DAX, Copilot summaries |

## Features

- **Context-aware anomaly detection:** separate Local Outlier Factor (LOF) models for heavy transport (train and ship) and other transport categories.
- **Hybrid detection:** combine model-based findings with domain-specific controls and historical route, destination and fuel patterns.
- **Explainable AI:** use SHAP feature contributions and rule-based trigger classification to explain and prioritise flagged transactions.
- **Automated model lifecycle:** monthly training, model version registration in MLflow and daily scoring with the registered production versions.
- **Efficient classification:** reuse earlier explanations when relevant transaction inputs and model version have not changed; calculate SHAP again when required.
- **Operational reporting:** Power BI semantic model, anomaly trends and counts relative to transaction volume, adjustable weight tolerance, prioritisation and transaction-level investigation.
- **Human-in-the-loop delivery:** twice-weekly emails with Copilot-generated report summaries and a link to the internal app. Users can inspect the original records and decide if a correction is necessary.

## Architecture

The solution starts with an existing Silver Lakehouse. Fabric shortcuts provide access to the data without making another full copy of the source tables. I built the feature preparation, model training, scoring, reporting data and Power BI delivery; the upstream ingestion into the shared Silver layer was outside the project scope.

```mermaid
flowchart TD
    S["Existing fuel management data<br/>Fabric Silver Lakehouse"] --> F["Lakehouse shortcuts<br/>PySpark data preparation"]
    F --> T["Monthly model training<br/>Three-year historical window"]
    T --> H["LOF · Heavy transport"]
    T --> V["LOF · Other transport"]
    H --> M["MLflow model registry<br/>Versioned production models"]
    V --> M
    F --> D["Daily scoring<br/>Previous and current calendar years"]
    M --> D
    D --> C["Hybrid classification<br/>Rules + historical baselines + SHAP"]
    C --> A["Delta · Anomaly results"]
    F --> R["Delta · Date and transaction reference data"]
    A --> P["Power BI semantic model"]
    R --> P
    P --> B["Power BI app<br/>Interactive investigation"]
    P --> E["Twice-weekly Copilot email summaries"]
    B --> U["Fuel department<br/>Human review"]
    E --> U
```

### Microsoft Fabric pipelines

**Monthly model training** — the two transport groups are trained separately and the resulting models are tracked and registered in MLflow.

![Original Fabric training pipeline with sequential heavy and varied transport notebooks](docs/architecture/training-pipeline.png)

**Daily scoring and reporting data preparation** — scoring starts at 05:30, followed by the date dimension and transaction reference notebooks. The Power BI semantic model refresh is separately scheduled at 06:00.

![Original Fabric daily scoring pipeline with scoring, calendar and transaction reference activities](docs/architecture/scoring-pipeline.png)

### Machine learning and engineering decisions

| Component | Implementation |
| --- | --- |
| Algorithm selection | Compared Isolation Forest, One-Class SVM and LOF during development. Replaced the initial Isolation Forest production model with two transport-specific LOF models. |
| Feature engineering | Nine common inputs: log-transformed weights and amounts, relative payload mismatch, destination/route frequency and amount context, and identical source/destination indicator. |
| Preprocessing | Median imputation, MinMaxScaler and separate handling of missing weight measurements versus true zero values. |
| Training | Three-year historical window, excluding the most recent month; parameter search using three-fold cross-validation and group-specific selection criteria. |
| Scoring | LOF in novelty mode, with percentile-based candidate selection plus independent domain-specific controls. Scores express relative unusualness, not probability of an error. |
| Explainability | SHAP KernelExplainer for candidates needing new explanations; historical reference values and ordered business-rule triggers provide additional context. |
| State and validation | Reuse unchanged classifications by source hash and model version. Validate uniqueness, trigger availability and model variants before writing the current results to Delta Lake. |
| Model lifecycle | MLflow versioning and separate test/production configuration. The scheduled scoring notebook loads the registered production model for each transport group without retraining. |

### Power BI semantic model

The reporting model uses a **fact constellation** with a fact table for active anomalies and a separate fact table for all reporting transactions. Shared date and fuel-type dimensions support meaningful comparisons across periods and fuel categories.

![Original Power BI semantic model showing the separate anomaly and transaction facts and supporting dimensions](docs/architecture/semantic-model.png)

- DAX measures report anomalies per 1,000 transactions, rather than relying solely on counts.
- Date and fuel type filter both fact tables. Other dimensions shown in the anomaly report filter only the anomaly fact, so the measure must not be interpreted as a subgroup-specific rate for those dimensions.
- A reporting parameter adjusts the overweight tolerance without changing the saved anomaly classifications.
- The report supports prioritised investigation, including a mobile layout and an internal link to the relevant source transaction.

### Power BI report implementation

The report uses a dedicated DAX measure layer for current- and prior-year comparisons, anomalies per 1,000 transactions, period-aware tooltips and transaction totals. Bookmarks, selection groups and dedicated controls switch between weekly and monthly views, support drill-down and drill-up navigation, and reset the relevant period.

<details>
<summary>View DAX measures and report navigation configuration</summary>

**DAX measure inventory** — reusable measures for relative anomaly rates, time comparisons, KPI values and contextual tooltips.

![Power BI DAX measure inventory for anomaly metrics, transaction volume, year comparisons and tooltip measures](docs/architecture/dax-measures.png)

**Report bookmarks and selection groups** — configured weekly and monthly views for current and previous years, layer visibility and drill-navigation controls.

![Power BI report bookmarks and selection groups showing period switching and drill-navigation controls](docs/architecture/selection-bookmarks.png)

</details>

## Project structure

The original implementation consists of five Fabric notebooks, alongside the architectural evidence and reporting captures. The intended portfolio layout is:

```text
fuel-anomaly-detection/
├── README.md
├── .gitignore
├── notebooks/
│   ├── A_fuel_risk_training_HEAVY_LOF.ipynb
│   ├── B_fuel_risk_training_VARIED_LOF.ipynb
│   ├── C_fuel_risk_scoring_LOF.ipynb
│   ├── D_dim_date.ipynb
│   └── E_tx_reference_table.ipynb
└── docs/
    ├── architecture/
    │   ├── training-pipeline.png
    │   ├── scoring-pipeline.png
    │   ├── semantic-model.png
    │   ├── dax-measures.png
    │   └── selection-bookmarks.png
    └── screenshots/
        └── report-overview.webp
```

Notebook source and report captures may be included where authorised for portfolio publication.

### Implementation notebooks

| Notebook | Responsibility |
| --- | --- |
| `A_fuel_risk_training_HEAVY_LOF.ipynb` | Historical features, training and MLflow registration for train/ship transport. |
| `B_fuel_risk_training_VARIED_LOF.ipynb` | Feature preparation, hyperparameter selection, training and registration for other transport groups. |
| `C_fuel_risk_scoring_LOF.ipynb` | Daily scoring of both populations, hybrid detection, SHAP explanations, classification reuse and validated Delta export. |
| `D_dim_date.ipynb` | Reporting calendar dimension. |
| `E_tx_reference_table.ipynb` | Transaction-volume reference fact for relative Power BI measures. |

The notebooks were developed for Microsoft Fabric and depend on the original Lakehouse, production model registry and business configuration. They are not a standalone runnable reproduction.

## Scope, evaluation and lessons learned

- **I developed:** exploratory data analysis, model comparison, feature engineering, training and scoring notebooks, historical baselines, trigger logic, scheduled pipelines, reporting tables, Power BI semantic model/report and system documentation.
- **Operational boundary:** the source ingestion was already provided by the organisation. The anomaly detection solution does not change, approve or reject source transactions.
- **Evaluation limitation:** no labelled ground truth or review-outcome tracking was available. Confirmed error counts, precision, recall, false-positive rate and time savings were not measured. The saved reporting period also overlaps training history.
- **Next steps:** capture review outcomes for flagged and unflagged transactions, evaluate on a later time-based holdout with historical features computed as of that period, monitor model drift and trigger changes, and make the Power BI refresh dependent on successful scoring completion.

**Author:** Patrick Kepczynski · BI Analyst with AI competence · Industry placement and degree project, 2026.

## License and availability

This repository is a portfolio case study. No open-source licence is granted. Company-specific implementation material is subject to the respective rights holders' permission. The internal production environment and underlying datasets are not distributed.

---

## Svenska

**Automatiserad avvikelsedetektering för bränsletransaktioner med Microsoft Fabric, PySpark, maskininlärning, förklarbar AI och Power BI.**

> [!IMPORTANT]
> **Driftsstatus — levererad till produktion.** Lösningen utvecklades under min LIA och mitt examensarbete på Söderenergi AB och används av bränsleavdelningen. Produktionsmiljön är intern och inte publikt tillgänglig. Detta är ett tekniskt portfolioprojekt, inte en publik livedemo.

### Översikt och verksamhetsnytta

Bränsleavdelningen behöver hitta ovanliga leveranser och interna bränsleförflyttningar bland stora mängder transaktioner. Vad som är normalt beror bland annat på transportslag, bränsle, rutt, destination och förhållandet mellan vikt och registrerad mängd.

Jag utvecklade och levererade en produktionslösning som ersätter delar av den manuella, reaktiva uppföljningen med automatiserad, förklarbar och proaktiv avvikelsedetektering.

| Nyckeltal | Före | Efter |
| --- | ---: | ---: |
| Ungefärliga fynd / kandidater för granskning per år | ~30 manuellt upptäckta | ~400 automatiskt flaggade |
| Uppföljning | Manuell granskning | Daglig automatiserad scoring |
| Utredning | Ad hoc-kontroller | Prioriterade och förklarade avvikelser i Power BI |
| Information | Manuell uppföljning | Automatiska mejl två gånger i veckan med Copilot-sammanfattningar |

**Cirka 13 gånger så många potentiella avvikelser för granskning per år.** Den manuella nivån är en ungefärlig verksamhetsuppskattning. Den automatiserade nivån är en annualisering av scoringens cirka tvååriga rapportperiod, inte ett uppmätt årsutfall eller antal bekräftade fel. Jämförelsen visar omfattningen av granskningsunderlaget, inte en validerad förbättring av modellens träffsäkerhet.

### Funktioner och arkitektur

- Fabric-genvägar till befintligt Silver Lakehouse, PySpark-baserad databearbetning och Delta-tabeller.
- Jämförelse av Isolation Forest, One-Class SVM och LOF. Två slutliga LOF-modeller för tåg/fartyg respektive övriga transportslag.
- Nio gemensamma modellvariabler, medianimputering, logtransformering och skalning.
- Månatlig modellträning och versionshantering i MLflow samt daglig scoring.
- Hybridmetod med maskininlärning, verksamhetsregler, historiska referensvärden och SHAP.
- Återanvändning av tidigare triggerklassificering när relevanta värden och modellversion är oförändrade.
- Semantisk modell i Power BI med två faktatabeller, relativa mått per 1 000 transaktioner, justerbar överviktstolerans och transaktionsbaserad utredning.
- Automatiserad återkoppling med Copilot-sammanfattningar. Verksamheten bedömer själv om en transaktion behöver korrigeras.

Se [arkitektur och Fabric-pipelines](#architecture), [Power BI:s semantiska modell](#power-bi-semantic-model), [DAX-mått och rapportnavigering](#power-bi-report-implementation) och [skärmbilder](#power-bi-report-screenshots).

### Implementation och avgränsningar

[Notebook-översikten](#implementation-notebooks) beskriver de fem ursprungliga notebookarnas ansvar. Jag utvecklade analys, modellering, feature engineering, scoring, rapporteringsunderlag, pipelines, Power BI-lösning och systemdokumentation. Den befintliga källdataöverföringen till Silver låg utanför projektets omfattning.

Utan dokumenterade granskningsutfall för flaggade och ej flaggade transaktioner kan precision, recall, antal bekräftade fel och tidsbesparing inte fastställas. Rekommenderade nästa steg är systematisk återkoppling från verksamheten, tidsbaserad modellutvärdering och uppföljning av modell- och datadrift.

**Patrick Kepczynski** · BI-analytiker med AI-kompetens · LIA och examensarbete, 2026.

Den interna produktionsmiljön och underliggande datamängder distribueras inte. Ingen öppen källkodslicens har beviljats. Publicering av organisationsspecifikt material förutsätter rättighetshavarnas godkännande.
