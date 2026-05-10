# CS-404 Big Data Analytics — Assignment 3
## ETL Pipeline, Analytics & Optimizations — REWD-P Dataset

**Group Members (both CS13B):**
- Dawud Khan - 474577
- Shahzil Asif - 481491

---

## Prerequisites

```bash
# Python 3.9+, Java 11+, Apache Spark 3.4+, Hadoop with HDFS
pip install -r requirements.txt
```

---

## Dataset

Residential Energy & Weather Data — Pakistan (REWD-P), same dataset approved in A2.

| Path (HDFS) | Contents |
|-------------|----------|
| `/warehouse/raw/rewd/energy/` | Per-minute energy CSVs per house, organised by city |
| `/warehouse/raw/rewd/weather/` | Hourly weather CSVs per city |
| `/warehouse/raw/rewd/metadata/metadata.csv` | House attributes — one row per house |

---

## Task 1 — ETL Pipeline (`etl.py`)

Reads raw CSVs from HDFS, applies all A2 data-quality fixes, and writes three
Parquet tables back to HDFS.

### A2 issues addressed

| Issue | Fix applied |
|-------|-------------|
| Duplicate Peshawar files | `house_id` extracted from filename via `regexp_extract` |
| City not in raw data | Derived from `house_id` ranges (1–10 Lahore, 11–20 Multan, …) |
| Inconsistent datetime formats | `to_timestamp` with `LEGACY` parser policy |
| `usage` stored as string + NA values | `try_cast` + NULL filter |
| Negative / daytime-zero readings | Filtered negatives; forward-filled daytime zeros per house |
| Duplicate ingestion batches | `dropDuplicates` on `(datetime, house_id, city)` |
| Sensor spikes | Capped at p99 via `percentile_approx` |
| Boolean metadata stored as strings | `UPPER(col) = 'TRUE'` cast to `BooleanType` |
| Duplicate metadata rows | `dropDuplicates(["house_id"])` |
| Humidity out of physical range | Clamped to `[0, 100]` |

### Output tables

| Table | HDFS path | Partitioned by |
|-------|-----------|----------------|
| `fact_energy` | `/warehouse/processed/fact_energy/` | `year`, `city` |
| `dim_house` | `/warehouse/processed/dim_house/` | — |
| `dim_weather` | `/warehouse/processed/dim_weather/` | `year`, `city` |

### Feature columns added during ETL

**fact_energy** — `hour`, `weekday`, `time_of_day` (morning/daytime/evening/night),
`season` (winter/spring/summer/autumn), `usage_kwh` (kWh per minute interval)

### Run

```bash
python etl.py
```

Logs written to `etl.log`.

---

## Task 2 — Analytical Queries & Visualizations (`analytics.py`)

Reads the Parquet warehouse, runs 5 Spark SQL queries, prints business
interpretations, and saves 4 charts to `outputs_analytics/`.

### Business questions answered

| Query | Business question | Window functions used |
|-------|-------------------|-----------------------|
| Q1 | How does monthly energy demand evolve per city, and which months spike most? | `LAG` — month-over-month absolute and % change |
| Q2 | Which houses consume the most energy globally and within their city? | `RANK` (global), `RANK PARTITION BY city` |
| Q3 | At which hours does demand peak, and how does the pattern differ by city? | `ROW_NUMBER` (peak hour per city), `RANK` (global) |
| Q4 | How strongly does outdoor temperature drive energy consumption? | — (aggregation join; temp_category derived in-query) |
| Q5 | Do newer or more-occupied homes consume disproportionately more energy? | `RANK` (efficiency within occupancy tier), `LAG` (age-bucket delta) |

### Schema notes

`dim_house` stores city as one-hot columns (`city_lahore = 'True'`). A
`dim_house_clean` CTE in Q2 and Q5 reconstructs a single `city` string and
derives `house_age_bucket` (from `build_year_of_house`) and `occupancy_tier`
(from `total_no_of_people`) inline — no changes to the ETL output are needed.

### Charts produced

| File | Chart type | What it shows |
|------|------------|---------------|
| `chart1_monthly_trend.png` | Line chart | Monthly kWh per city with seasonal trend |
| `chart2_time_of_day.png` | Grouped bar chart | Avg kW by time-of-day segment per city |
| `chart3_temp_scatter.png` | Scatter + trend line | Outdoor temperature vs hourly avg kW |
| `chart4_dashboard.png` | Dashboard (6 subplots) | City totals, top 10 houses, city×hour heatmap, MoM % change, house-age bucket, kWh per person |

Each chart has a title, labeled axes, and a 2-line interpretation caption
rendered directly on the image.

### Run

```bash
python analytics.py
```

Logs written to `analytics.log`. Charts saved to `outputs_analytics/`.

---

## Task 2 — Optimizations (`optimization.md`)

Four techniques are documented with code snippets and performance explanations.

| # | Technique | File | Summary |
|---|-----------|------|---------|
| 1 | Parquet partitioning | `etl.py` | `partitionBy("year","city")` enables predicate pushdown, reducing scans from ~1.2 GB to ~100 MB per city-year slice |
| 2 | Caching | both | `fact_energy` cached before 5 queries; `dim_house`/`dim_weather` cached during ETL write; all unpersisted after use |
| 3 | Broadcast join (AQE) | `analytics.py` | AQE auto-broadcasts the aggregated `dim_weather` side in Q4; confirmed by `BroadcastHashJoin BuildRight` in `explain(True)` output |
| 4 | Shuffle partition tuning | both | `spark.sql.shuffle.partitions=64` matches single-node parallelism, reducing task overhead vs the 200 default |

See `optimization.md` for full code snippets, the captured physical plan, and
a line-by-line interpretation of the `explain(True)` output.

---

## Submission Files

```
a3/
├── etl.py              # Task 1 — ETL pipeline
├── analytics.py        # Task 2 — Spark SQL queries + visualizations
├── optimization.md     # Task 2 — optimization techniques documented
├── requirements.txt
└── README.md
```
