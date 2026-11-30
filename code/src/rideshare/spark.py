"""One place to build the SparkSession so every notebook uses the same settings."""
import os
from pyspark.sql import SparkSession


def get_spark(app_name="rideshare", driver_memory="8g", shuffle_partitions=16, master="local[*]"):
    """Local-mode Spark sized for a standard Colab runtime (12.7 GB RAM).

    session.timeZone is pinned to UTC so that the naive local timestamps in the
    TLC files are read back with the same wall-clock digits and never shifted.
    """
    os.makedirs("/content/work/spark-tmp", exist_ok=True)
    for k in ("SPARK_REMOTE", "SPARK_CONNECT_MODE_ENABLED"):   # force classic local mode on pyspark 4.x
        os.environ.pop(k, None)
    spark = (
        SparkSession.builder.master(master).appName(app_name)
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.parquet.inferTimestampNTZ.enabled", "false")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.sql.ansi.enabled", "false")           # Spark 4 defaults to ANSI; keep 3.x cast/arith semantics
        .config("spark.local.dir", "/content/work/spark-tmp")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def describe_spark(spark):
    sc = spark.sparkContext
    return {
        "version": spark.version,
        "master": sc.master,
        "default_parallelism": sc.defaultParallelism,
        "driver_memory": sc.getConf().get("spark.driver.memory"),
        "shuffle_partitions": spark.conf.get("spark.sql.shuffle.partitions"),
        "session_timezone": spark.conf.get("spark.sql.session.timeZone"),
    }
