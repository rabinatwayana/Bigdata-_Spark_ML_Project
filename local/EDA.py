# =========================================
# EXPLORATORY DATA ANALYSIS
# =========================================

# ------------------------------------
# Import Libraries-
# ------------------------------------
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, isnan, when, lit, round as spark_round, min as spark_min, max as spark_max, avg as spark_avg
from pyspark.ml import Transformer, Pipeline
from pyspark.sql.types import StructType, StructField
import time
import logging
from contextlib import contextmanager
from pathlib import Path
import sys
import argparse
from pyspark.sql.functions import udf, col
from pyspark.sql.types import DoubleType
from sparkmeasure import TaskMetrics


def main(args):
    # ------------------------------------
    # Spark Session Setting
    # ------------------------------------
    # spark = (
    #     SparkSession.builder.appName("Project1")
    #     .config(
    #         "spark.hadoop.fs.s3a.aws.credentials.provider",
    #         "com.amazonaws.auth.DefaultAWSCredentialsProviderChain",
    #     )
    #     .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
    #     .config("spark.jars.packages", "org.apache.hadoop:hadoop-aws:3.3.1")
    #     .getOrCreate()
    # )

    #local machine
    # spark = SparkSession.builder.appName("ParquetExample").master("local[*]").getOrCreate()

    # docker machine
    spark = SparkSession.builder \
    .appName("WordCountTest") \
    .master("spark://spark-master:7077") \
    .getOrCreate()


    spark.sparkContext.setLogLevel("WARN")
    executor_mem= args.executor_mem
    driver_mem= args.driver_mem
    taskmetrics = TaskMetrics(spark)

    print("\n==============< Program parameters >=============== ")
    # print("- input files= {}".format(input_files))
    print("- executor memory= {}".format(executor_mem))
    print("- driver memory= {}".format(driver_mem))
    print("================================================= ")

    # ------------------------------------
    # File Paths Settings
    # ------------------------------------
    s3_train_parquet = args.s3_train_parquet
    s3_test_parquet= args.s3_test_parquet
    s3_val_parquet= args.s3_val_parquet


    # ------------------------------------
    # Configure logging
    # ------------------------------------
    # Create log directory
    # log_dir = Path("logs")
    log_dir=Path(args.log_dir)
    log_dir.mkdir(exist_ok=True)

    project_log_file = log_dir / "project_logs.log"

    # ====Logger for selective project logs====
    project_logger = logging.getLogger("project_logger")
    project_logger.setLevel(logging.INFO)

    # File handler
    file_handler = logging.FileHandler(project_log_file, mode="w")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
    project_logger.addHandler(file_handler)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
    project_logger.addHandler(console_handler)

    # Prevent propagation to root logger
    project_logger.propagate = False

    # # --- redirect print + stderr ---
    class StreamToLogger(object):
        def __init__(self, logger, level):
            self.logger = logger
            self.level = level

        def write(self, message):
            if message.strip():
                self.logger.log(self.level, message.strip())

        def flush(self):
            pass

    sys.stdout = StreamToLogger(project_logger, logging.INFO)
    sys.stderr = StreamToLogger(project_logger, logging.ERROR)

    # ------------------------------------
    # Context manager to measure and log execution time of code blocks for performance monitoring
    # ------------------------------------
    @contextmanager
    def log_time(task_name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            end = time.perf_counter()
            project_logger.info(f"{task_name} completed in {end - start:.3f} seconds")



    # ------------------------------------
    # READ PARQUET FILES and print schema
    # ------------------------------------
    train_psdf = spark.read.parquet(s3_train_parquet)
    test_psdf = spark.read.parquet(s3_test_parquet)
    val_psdf = spark.read.parquet(s3_val_parquet)

    schema_str = train_psdf._jdf.schema().treeString()
    project_logger.info(f"DATAFRAME SCHEMA:\n{schema_str}")
    print(train_psdf.show())

    # ------------------------------------
    # Data Quality Check: Check Null Values
    # ------------------------------------
    def null_handler(df):
        exprs = [
                count(
                    when(
                        col(c).isNull()
                        | (isnan(col(c)) if t.lower() in ["double", "short", "integer", "float"] else lit(False)),
                        c
                    )
                ).alias(c)
                for c, t in df.dtypes
            ]

        with log_time("NULL/NaN count computation"):
            null_counts = df.select(*exprs).collect()[0].asDict()

        table_str = "Column Name         Null Count\n" + "-" * 30 + "\n"
        for col_name, nulls in null_counts.items():
            table_str += f"{col_name:<20} {nulls:>5}\n"

        project_logger.info("Table of NULL/NaN count in datasets:\n%s", table_str)

        df2 = df.dropna(how="any")
        project_logger.info(f"Dropped {df.count() - df2.count()} rows")

        new_schema = StructType([
            StructField(f.name, f.dataType, nullable=False) for f in df2.schema
        ])

        df3 = spark.createDataFrame(df2.rdd, schema=new_schema)
        schema_str = df3._jdf.schema().treeString()
        project_logger.info(f"Dataframe schema after checking null values:\n{schema_str}")
        return df2
    
    _ = null_handler(train_psdf)

    # =========================================
    # TARGET VARIABLE DATA ANALYSIS
    # =========================================
    # Function to analyze classification distribution
    def analyze_distribution(df, col_name):
        """Analyze and print distribution of classification column"""
        with log_time(f"Analyszing Distribution of Target Variable: {col_name}"):
            taskmetrics.begin()
            # Check if classification column exists
            if col_name not in df.columns:
                print(f"\n Column '{col_name}' not found in dataset!")
                print(f"Available columns: {df.columns}")
                return None
            # Get distribution
            total_records = df.count()
            distribution = df.groupBy(col_name) \
                .agg(count("*").alias("count")) \
                .withColumn("percentage", spark_round((col("count") / lit(total_records)) * 100, 2)) \
                .orderBy(col(col_name))
            print(f"\nDistribution by '{col_name}':")
            distribution.show(100, truncate=False)
            taskmetrics.end()
            print("\n============< Analyze Distribution >============\n")
            taskmetrics.print_report()
            print("\n=====================================================\n")
            return distribution
        
    print("\n============< Train Classification Distribution >============\n")
    _ = analyze_distribution(train_psdf, "Classification")

    print("\n============< Test Classification Distribution >============\n")
    _ = analyze_distribution(test_psdf, "Classification")
    print("\n============< Validation Classification Distribution >============\n")
    _ = analyze_distribution(val_psdf, "Classification")

    spark.stop()


if __name__ == "__main__":
    default_executor_mem= "4g"
    default_driver_mem= "4g"
    # parse command line arguments
    parser = argparse.ArgumentParser(description="PySpark program arguments")

    s3_train_parquet="s3a://ubs-datasets/FRACTAL/data/train/*.parquet"
    s3_test_parquet="s3a://ubs-datasets/FRACTAL/data/test/*.parquet"
    s3_val_parquet="s3a://ubs-datasets/FRACTAL/data/val/*.parquet"


    # parser = argparse.ArgumentParser()
    parser.add_argument("--executor-mem",
                        required=False, help="executor memory",
                        default=default_executor_mem)
    parser.add_argument("--driver-mem",
                        required=False, help="driver memory",
                        default=default_driver_mem)
    parser.add_argument("--s3_train_parquet", type=str, default=s3_train_parquet,
                        help="input parquet path (glob) or single file")
    parser.add_argument("--s3_test_parquet", type=str, default=s3_test_parquet,
                        help="input parquet path (glob) or single file")
    parser.add_argument("--s3_val_parquet", type=str, default=s3_val_parquet,
                        help="input parquet path (glob) or single file")
    parser.add_argument("--log_dir", type=str, default="logs", help="log save directory")

    parser.add_argument("--fraction", type=float, default=0.01, help="sampling fraction (0-1)")

    parser.add_argument("--sample_max", type=int, default=100000, help="max rows for local sample")
    parser.add_argument("--label_col", type=str, default="classification", help="target column name")
    parser.add_argument("--skip_sample_save", action="store_true", help="skip saving a new sample parquet")
    args, _ = parser.parse_known_args()

    main(args)

