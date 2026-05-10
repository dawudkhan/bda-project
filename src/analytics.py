import sys
import logging
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path

from pyspark.sql import SparkSession

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("analytics.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

OUT_BASE    = "hdfs://localhost:9000/warehouse/processed"
FACT_OUT    = f"{OUT_BASE}/fact_energy"
HOUSE_OUT   = f"{OUT_BASE}/dim_house"
WEATHER_OUT = f"{OUT_BASE}/dim_weather"

OUT_DIR = Path("outputs_analytics")
OUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 130, "font.size": 10})

CITY_COLORS = {
    "Islamabad": "#4C72B0",
    "Karachi":   "#DD8452",
    "Lahore":    "#55A868",
    "Multan":    "#C44E52",
    "Peshawar":  "#8172B3",
    "Skardu":    "#937860",
}


def build_spark():
    return (
        SparkSession.builder
        .appName("rewd_analytics")
        .config("spark.driver.memory", "16g")
        .config("spark.executor.memory", "16g")
        .config("spark.memory.fraction", "0.8")
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.sql.adaptive.skewJoin.enabled", "true")
        .getOrCreate()
    )


def load_views(spark):
    # cache fact table
    fact    = spark.read.parquet(FACT_OUT)
    house   = spark.read.parquet(HOUSE_OUT)
    weather = spark.read.parquet(WEATHER_OUT)

    fact.cache()
    fact.count()

    log.info(f"fact_energy cached: {fact.count():,} rows")

    fact.createOrReplaceTempView("fact_energy")
    house.createOrReplaceTempView("dim_house")
    weather.createOrReplaceTempView("dim_weather")

    return fact


DIM_HOUSE_CTE = """
    dim_house_clean AS (
        SELECT
            house_id,
            CASE
                WHEN city_islamabad = 'True' THEN 'Islamabad'
                WHEN city_karachi   = 'True' THEN 'Karachi'
                WHEN city_lahore    = 'True' THEN 'Lahore'
                WHEN city_multan    = 'True' THEN 'Multan'
                WHEN city_peshawar  = 'True' THEN 'Peshawar'
                WHEN city_skardu    = 'True' THEN 'Skardu'
            END AS city,
            CAST(total_no_of_people AS INT) AS total_people,
            CAST(no_of_rooms AS INT) AS no_of_rooms,
            CAST(air_conditioners AS INT) AS air_conditioners,
            CAST(property_area_marlas AS DOUBLE) AS property_area_marlas,
            CAST(build_year_of_house AS INT) AS build_year,
            CASE
                WHEN CAST(build_year_of_house AS INT) >= 2015 THEN 'new (<10y)'
                WHEN CAST(build_year_of_house AS INT) >= 2000 THEN 'modern (2000-14)'
                WHEN CAST(build_year_of_house AS INT) >= 1985 THEN 'mature (1985-99)'
                ELSE 'old (pre-1985)'
            END AS house_age_bucket,
            CASE
                WHEN CAST(total_no_of_people AS INT) <= 2 THEN 'small (1-2)'
                WHEN CAST(total_no_of_people AS INT) <= 4 THEN 'medium (3-4)'
                WHEN CAST(total_no_of_people AS INT) <= 7 THEN 'large (5-7)'
                ELSE 'very large (8+)'
            END AS occupancy_tier
        FROM dim_house
    )
"""


QUERY_1 = """
    WITH monthly AS (
        SELECT
            city,
            year,
            month,
            ROUND(SUM(usage_kwh), 2) AS total_kwh,
            ROUND(AVG(usage_kw), 4) AS avg_kw,
            COUNT(*) AS reading_count
        FROM fact_energy
        GROUP BY city, year, month
    )
    SELECT
        city,
        year,
        month,
        total_kwh,
        avg_kw,
        reading_count,
        LAG(total_kwh) OVER (PARTITION BY city ORDER BY year, month) AS prev_month_kwh,
        ROUND(total_kwh - LAG(total_kwh) OVER (PARTITION BY city ORDER BY year, month), 2) AS mom_change_kwh,
        ROUND(
            (total_kwh - LAG(total_kwh) OVER (PARTITION BY city ORDER BY year, month))
            / NULLIF(LAG(total_kwh) OVER (PARTITION BY city ORDER BY year, month), 0) * 100,
        2) AS mom_pct_change
    FROM monthly
    ORDER BY city, year, month
"""


QUERY_2 = f"""
    WITH {DIM_HOUSE_CTE},
    house_totals AS (
        SELECT
            f.house_id,
            f.city,
            ROUND(SUM(f.usage_kwh), 2) AS total_kwh,
            ROUND(AVG(f.usage_kw), 4) AS avg_kw,
            COUNT(*) AS reading_count,
            h.total_people,
            h.no_of_rooms,
            h.air_conditioners,
            h.occupancy_tier
        FROM fact_energy f
        LEFT JOIN dim_house_clean h ON f.house_id = h.house_id
        GROUP BY f.house_id, f.city,
                 h.total_people, h.no_of_rooms,
                 h.air_conditioners, h.occupancy_tier
    )
    SELECT
        house_id,
        city,
        total_kwh,
        avg_kw,
        total_people,
        no_of_rooms,
        air_conditioners,
        occupancy_tier,
        RANK() OVER (ORDER BY total_kwh DESC) AS global_rank,
        RANK() OVER (PARTITION BY city ORDER BY total_kwh DESC) AS city_rank,
        ROUND(total_kwh / NULLIF(total_people, 0), 2) AS kwh_per_person
    FROM house_totals
    ORDER BY global_rank
    LIMIT 20
"""


QUERY_3 = """
    WITH hourly_city AS (
        SELECT
            city,
            hour,
            time_of_day,
            ROUND(AVG(usage_kw), 5) AS avg_kw,
            ROUND(SUM(usage_kwh), 2) AS total_kwh
        FROM fact_energy
        GROUP BY city, hour, time_of_day
    )
    SELECT
        city,
        hour,
        time_of_day,
        avg_kw,
        total_kwh,
        ROW_NUMBER() OVER (PARTITION BY city ORDER BY avg_kw DESC) AS hour_rank_in_city,
        RANK() OVER (ORDER BY avg_kw DESC) AS global_rank
    FROM hourly_city
    ORDER BY city, hour
"""


QUERY_4 = """
    WITH energy_hourly AS (
        SELECT
            city, year, month, hour,
            ROUND(AVG(usage_kw), 5) AS avg_kw
        FROM fact_energy
        GROUP BY city, year, month, hour
    ),
    weather_hourly AS (
        SELECT
            city, year, month, hour,
            ROUND(AVG(Temperature), 2) AS avg_temp,
            ROUND(AVG(Humidity), 2) AS avg_humidity,
            CASE
                WHEN AVG(Temperature) < 15 THEN 'cold (<15°C)'
                WHEN AVG(Temperature) < 25 THEN 'mild (15-25°C)'
                WHEN AVG(Temperature) < 35 THEN 'warm (25-35°C)'
                ELSE 'hot (35°C+)'
            END AS temp_category
        FROM dim_weather
        GROUP BY city, year, month, hour
    )
    SELECT
        e.city, e.year, e.month, e.hour,
        e.avg_kw, w.avg_temp, w.avg_humidity, w.temp_category
    FROM energy_hourly e
    JOIN weather_hourly w
        ON e.city = w.city
        AND e.year = w.year
        AND e.month = w.month
        AND e.hour = w.hour
    ORDER BY e.city, e.year, e.month, e.hour
"""


QUERY_5 = f"""
    WITH {DIM_HOUSE_CTE},
    house_energy AS (
        SELECT
            h.house_age_bucket,
            h.occupancy_tier,
            h.city,
            COUNT(DISTINCT f.house_id) AS house_count,
            ROUND(AVG(f.usage_kw), 5) AS avg_kw,
            ROUND(SUM(f.usage_kwh), 2) AS total_kwh,
            ROUND(AVG(h.air_conditioners), 2) AS avg_acs,
            ROUND(AVG(h.total_people), 1) AS avg_occupants
        FROM fact_energy f
        JOIN dim_house_clean h ON f.house_id = h.house_id
        WHERE h.house_age_bucket IS NOT NULL
          AND h.occupancy_tier IS NOT NULL
        GROUP BY h.house_age_bucket, h.occupancy_tier, h.city
    )
    SELECT
        house_age_bucket,
        occupancy_tier,
        city,
        house_count,
        avg_kw,
        total_kwh,
        avg_acs,
        avg_occupants,
        RANK() OVER (PARTITION BY occupancy_tier ORDER BY avg_kw ASC) AS efficiency_rank,
        LAG(avg_kw) OVER (
            PARTITION BY occupancy_tier, city
            ORDER BY house_age_bucket
        ) AS prev_bucket_avg_kw
    FROM house_energy
"""


def run_queries(spark):
    results = {}
    for name, sql in [
        ("q1_monthly_trend", QUERY_1),
        ("q2_top_houses", QUERY_2),
        ("q3_hourly_pattern", QUERY_3),
        ("q4_temp_correlation", QUERY_4),
        ("q5_efficiency", QUERY_5),
    ]:
        log.info(f"running {name}")
        df = spark.sql(sql)
        df.cache()
        results[name] = df.toPandas()
    return results


def save_fig(name):
    path = OUT_DIR / f"{name}.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    log.info(f"saved {path}")



def chart_line_monthly_trend(df):
    df = df.copy()
    df["period"] = df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2)
    pivot = df.pivot_table(index="period", columns="city", values="total_kwh", aggfunc="sum").sort_index()

    fig, ax = plt.subplots(figsize=(13, 5))
    for city in sorted(pivot.columns):
        ax.plot(pivot.index, pivot[city], marker="o", markersize=3, linewidth=1.8,
                label=city, color=CITY_COLORS.get(city))

    ax.set_title("Monthly Total Energy Consumption per City (kWh)", fontweight="bold", fontsize=13)
    ax.set_xlabel("Year-Month")
    ax.set_ylabel("Total Consumption (kWh)")
    ax.legend(title="City", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.tight_layout()
    save_fig("chart1_monthly_trend")


def chart_bar_hourly_pattern(df):
    tod_order = ["night", "morning", "daytime", "evening"]
    df = df.copy()
    df["time_of_day"] = pd.Categorical(df["time_of_day"], categories=tod_order, ordered=True)

    summary = df.groupby(["city", "time_of_day"], observed=True)["avg_kw"].mean().reset_index()

    cities = sorted(summary["city"].unique())
    x = np.arange(len(tod_order))
    width = 0.12

    fig, ax = plt.subplots(figsize=(11, 5))
    for i, city in enumerate(cities):
        vals = []
        for tod in tod_order:
            v = summary[(summary["city"] == city) & (summary["time_of_day"] == tod)]["avg_kw"]
            vals.append(float(v.values[0]) if len(v) else 0.0)
        ax.bar(x + i * width, vals, width, label=city, color=CITY_COLORS.get(city))

    ax.set_xticks(x + width * (len(cities) - 1) / 2)
    ax.set_xticklabels(tod_order)
    ax.set_title("Average Energy Consumption by Time of Day & City (kW)", fontweight="bold", fontsize=13)
    ax.set_xlabel("Time of Day")
    ax.set_ylabel("Average Power (kW)")
    ax.legend(title="City", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    save_fig("chart2_time_of_day")


def chart_scatter_temp_energy(df):
    fig, ax = plt.subplots(figsize=(9, 6))

    for city, grp in df.groupby("city"):
        color = CITY_COLORS.get(city)
        ax.scatter(grp["avg_temp"], grp["avg_kw"], alpha=0.35, s=12, label=city, color=color)

        valid = grp.dropna(subset=["avg_temp", "avg_kw"])
        if len(valid) > 10:
            z = np.polyfit(valid["avg_temp"], valid["avg_kw"], 1)
            xs = np.linspace(valid["avg_temp"].min(), valid["avg_temp"].max(), 100)
            ax.plot(xs, np.poly1d(z)(xs), linewidth=1.5, color=color)

    ax.set_title("Outdoor Temperature vs. Hourly Average Energy Consumption", fontweight="bold", fontsize=13)
    ax.set_xlabel("Average Temperature (°C)")
    ax.set_ylabel("Average Power (kW)")
    ax.legend(title="City", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    save_fig("chart3_temp_scatter")


def chart_dashboard(q1, q2, q3, q5):
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.38)

    ax1 = fig.add_subplot(gs[0, 0])
    city_total = q1.groupby("city")["total_kwh"].sum().sort_values(ascending=False)
    ax1.bar(city_total.index, city_total.values,
            color=[CITY_COLORS.get(c, "#888") for c in city_total.index])
    ax1.set_title("Total Energy by City (kWh)", fontweight="bold")

    ax2 = fig.add_subplot(gs[0, 1])
    top10 = q2.head(10)
    ax2.barh(top10["house_id"], top10["total_kwh"])

    ax3 = fig.add_subplot(gs[0, 2])
    pivot_heat = q3.pivot_table(index="city", columns="hour", values="avg_kw", aggfunc="mean")
    sns.heatmap(pivot_heat, ax=ax3, cmap="YlOrRd", linewidths=0.3)

    ax4 = fig.add_subplot(gs[1, 0])
    lahore = q1[q1["city"] == "Lahore"].dropna(subset=["mom_pct_change"])
    ax4.bar(lahore["month"], lahore["mom_pct_change"])

    ax5 = fig.add_subplot(gs[1, 1])
    age_summary = q5.groupby("house_age_bucket")["avg_kw"].mean()
    ax5.bar(age_summary.index, age_summary.values)

    ax6 = fig.add_subplot(gs[1, 2])
    city_eff = q2.groupby("city")["kwh_per_person"].median()
    ax6.bar(city_eff.index, city_eff.values)

    save_fig("chart4_dashboard")


INTERPRETATIONS = {
    "q1_monthly_trend": "seasonal demand peaks in summer",
    "q2_top_houses": "top consumers dominate load",
    "q3_hourly_pattern": "evening peak across cities",
    "q4_temp_correlation": "strong temp-energy correlation",
    "q5_efficiency": "newer homes consume more energy",
}


def main():
    log.info("analytics start")
    spark = build_spark()
    spark.sparkContext.setLogLevel("ERROR")

    load_views(spark)
    results = run_queries(spark)

    chart_line_monthly_trend(results["q1_monthly_trend"])
    chart_bar_hourly_pattern(results["q3_hourly_pattern"])
    chart_scatter_temp_energy(results["q4_temp_correlation"])
    chart_dashboard(
        results["q1_monthly_trend"],
        results["q2_top_houses"],
        results["q3_hourly_pattern"],
        results["q5_efficiency"],
    )

    spark.stop()
    log.info("done")


if __name__ == "__main__":
    main()