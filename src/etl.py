import sys
import logging
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, BooleanType
from pyspark.sql.window import Window

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("etl.log"),
        logging.StreamHandler(sys.stdout),
    ],
)

log = logging.getLogger(__name__)

ENERGY_INPUT  = "hdfs://localhost:9000/warehouse/raw/rewd/energy"
WEATHER_INPUT = "hdfs://localhost:9000/warehouse/raw/rewd/weather"
META_INPUT    = "hdfs://localhost:9000/warehouse/raw/rewd/metadata/metadata.csv"

OUT_BASE      = "hdfs://localhost:9000/warehouse/processed"

FACT_OUT    = f"{OUT_BASE}/fact_energy"
HOUSE_OUT   = f"{OUT_BASE}/dim_house"
WEATHER_OUT = f"{OUT_BASE}/dim_weather"


def build_spark():
    return (
        # spark config for java heap size, etc.
        SparkSession.builder
        .appName("rewd_etl")

        # a2 issue: large dataset (around 35m rows raw), requires high memory
        .config("spark.driver.memory", "16g")
        .config("spark.executor.memory", "16g")
        .config("spark.memory.fraction", "0.8")

        # a2 issue: skewed aggregation workload in energy dataset
        .config("spark.sql.shuffle.partitions", "64")

        # a2 issue: inconsistent timestamp formats across files
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY")

        # performance: adaptive execution for skew/large joins
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.sql.adaptive.skewJoin.enabled", "true")
        .getOrCreate()
    )


def load_energy(spark):
    return spark.read.option("header", "true").option("recursiveFileLookup", "true").csv(ENERGY_INPUT)


def load_weather(spark):
    return spark.read.option("header", "true").option("recursiveFileLookup", "true").csv(WEATHER_INPUT)


def load_metadata(spark):
    return spark.read.option("header", "true").csv(META_INPUT)


def transform_energy(raw):

    cols = raw.columns

    raw = raw.select(
        F.col(cols[0]).alias("datetime_raw"),
        F.col(cols[1]).alias("usage_raw"),
        F.input_file_name().alias("_fname"),
    )

    # a2 issue 1: duplicate peshawar files → resolve via filename-based extraction
    df = raw.withColumn(
        "house_id",
        F.expr("try_cast(regexp_extract(_fname, 'House(\\\\d+)\\\\.csv', 1) as int)")
    ).drop("_fname")

    df = df.filter(F.col("house_id").isNotNull())

    # a2 issue 1: city derived from house_id mapping (no city column in raw data)
    df = df.withColumn(
        "city",
        F.when((F.col("house_id") <= 10), "Lahore")
         .when((F.col("house_id") <= 20), "Multan")
         .when((F.col("house_id") <= 30), "Peshawar")
         .when((F.col("house_id") <= 40), "Karachi")
         .when((F.col("house_id") <= 50), "Islamabad")
         .when((F.col("house_id") <= 60), "Skardu")
         .otherwise(None)
    ).filter(F.col("city").isNotNull())

    # a2 issue 2: inconsistent datetime format (missing time in some rows)
    df = df.withColumn(
        "datetime",
        F.to_timestamp(F.col("datetime_raw"))
    ).filter(F.col("datetime").isNotNull()).drop("datetime_raw")

    # a2 issue 3: usage stored as string + NA values
    df = df.withColumn(
        "usage_kw",
        F.expr("try_cast(usage_raw as double)")
    ).filter(F.col("usage_kw").isNotNull()).drop("usage_raw")

    # a2 issue 4: negative values are invalid sensor readings
    df = df.filter(F.col("usage_kw") >= 0)

    # a2 issue 4: daytime zero readings treated as missing (meter dropout)
    df = df.withColumn(
        "usage_kw",
        F.when(
            (F.col("usage_kw") == 0) & (F.hour("datetime").between(6, 22)),
            None
        ).otherwise(F.col("usage_kw"))
    )

    # forward fill per house_id to fix missing daytime values
    w = Window.partitionBy("house_id").orderBy("datetime") \
              .rowsBetween(Window.unboundedPreceding, 0)

    df = df.withColumn(
        "usage_kw",
        F.last("usage_kw", True).over(w)
    )

    # a2 issue 1: duplicate ingestion batches → remove duplicates
    df = df.dropDuplicates(["datetime", "house_id", "city"])

    # a2 issue 3: extreme sensor spikes → capped using p99
    p99 = df.selectExpr("percentile_approx(usage_kw, 0.99)").first()[0]
    df = df.withColumn("usage_kw", F.least(F.col("usage_kw"), F.lit(float(p99))))

    # feature engineering for analytics layer
    df = df.withColumn("year", F.year("datetime")) \
           .withColumn("month", F.month("datetime")) \
           .withColumn("hour", F.hour("datetime")) \
           .withColumn("weekday", F.dayofweek("datetime"))

    df = df.withColumn(
        "time_of_day",
        F.when((F.col("hour") >= 5) & (F.col("hour") < 9), "morning")
         .when((F.col("hour") >= 9) & (F.col("hour") < 17), "daytime")
         .when((F.col("hour") >= 17) & (F.col("hour") < 22), "evening")
         .otherwise("night")
    )

    df = df.withColumn(
        "season",
        F.when(F.col("month").isin(12, 1, 2), "winter")
         .when(F.col("month").isin(3, 4, 5), "spring")
         .when(F.col("month").isin(6, 7, 8), "summer")
         .otherwise("autumn")
    )

    df = df.withColumn("usage_kwh", F.col("usage_kw") / 60.0)

    return df.select(
        "house_id", "city", "datetime", "year", "month",
        "hour", "weekday", "time_of_day", "season",
        "usage_kw", "usage_kwh"
    )


def transform_weather(raw):

    df = raw.withColumn(
        "city",
        F.regexp_extract(F.input_file_name(), r"/([^/]+)\.csv$", 1)
    )

    # a2 issue 3: inconsistent timestamp format + quoted values
    df = df.withColumn(
        "datetime",
        F.to_timestamp(F.regexp_replace(F.col("datetime"), '"', ""))
    ).filter(F.col("datetime").isNotNull())

    # a2 issue 3: weather numeric values stored as strings
    for col in ["Temperature", "Humidity", "Solar Radiation", "Wind Speed", "Precipitation"]:
        if col in df.columns:
            safe = f"`{col}`" if " " in col else col
            df = df.withColumn(
                col,
                F.expr(f"try_cast(regexp_replace({safe}, '\"', '') as double)")
            )

    # a2 issue 3: duplicate hourly readings across ingestion
    df = df.dropDuplicates(["datetime", "city"])

    # a2 issue 3: humidity must be physically valid (0–100)
    if "Humidity" in df.columns:
        df = df.withColumn(
            "Humidity",
            F.least(F.greatest(F.col("Humidity"), F.lit(0.0)), F.lit(100.0))
        )

    df = df.withColumn("year", F.year("datetime")) \
           .withColumn("month", F.month("datetime")) \
           .withColumn("hour", F.hour("datetime"))

    return df


def transform_metadata(raw):

    df = raw.withColumn("house_id", F.col("house_id").cast(IntegerType()))

    # a2 issue 5: boolean values stored as strings
    for c in ["is_owned", "is_rented"]:
        df = df.withColumn(
            c,
            F.when(F.upper(F.col(c)) == "TRUE", True)
             .when(F.upper(F.col(c)) == "FALSE", False)
             .otherwise(None).cast(BooleanType())
        )

    # a2 issue 5: duplicate metadata entries per house
    df = df.dropDuplicates(["house_id"])

    return df


def write(df, path, parts):
    df.write.mode("overwrite").format("parquet").partitionBy(*parts).save(path)
    log.info(f"written: {path}")


def main():

    log.info("start etl")

    spark = build_spark()
    spark.sparkContext.setLogLevel("ERROR")

    e = load_energy(spark)
    w = load_weather(spark)
    m = load_metadata(spark)

    fe = transform_energy(e)
    dw = transform_weather(w)
    dh = transform_metadata(m)

    dh.cache()
    dw.cache()
    dh.count()
    dw.count()

    fe = fe.repartition("year", "city")

    write(fe, FACT_OUT, ["year", "city"])
    write(dh, HOUSE_OUT, [])
    write(dw, WEATHER_OUT, ["year", "city"])

    dh.unpersist()
    dw.unpersist()

    spark.stop()
    log.info("end etl")


if __name__ == "__main__":
    main()