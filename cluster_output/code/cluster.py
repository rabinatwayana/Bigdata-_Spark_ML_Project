# =========================================
# 0 SETUP, INITIALIZATION AND CONFIGURATION
# =========================================
# ------------------------------------
# 0.1 Commands
# ------------------------------------
"""
spark-submit --master "local[2]" spark_ml.py
spark-submit --master "local[2]" --packages org.apache.hadoop:hadoop-aws:3.3.1 spark_ml.py
!aws s3 ls s3://ubs-datasets/FRACTAL/data/
!aws s3 ls s3://ubs-datasets/FRACTAL/data/train/ | head
!aws s3 ls s3://ubs-datasets/FRACTAL/data/train/ --recursive | awk '{print $4}' | head

# copy file from cluster to s3
aws s3 ls s3://ubs-homes/erasmus/rabina/ 
aws s3 cp data.csv s3://ubs-homes/erasmus/rabina/
"""

"""
TODO:
SAHAR: basic_cleaning IS NOT REQUIRED, already done above in my part

"""

# ------------------------------------
# 0.2 Import Libraries-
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

# ------------------------------------
# 0.3 Spark Session Setting
# ------------------------------------
spark = (
    SparkSession.builder.appName("Project1")
    .config(
        "spark.hadoop.fs.s3a.aws.credentials.provider",
        "com.amazonaws.auth.DefaultAWSCredentialsProviderChain",
    )
    .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
    .config("spark.jars.packages", "org.apache.hadoop:hadoop-aws:3.3.1")
    .getOrCreate()
)

# spark = SparkSession.builder.appName("ParquetExample").master("local[*]").getOrCreate()

# #allow overriding the parquet path and sample parameters via CLI
parser = argparse.ArgumentParser()
parser.add_argument("--s3_train_parquet", type=str, default="s3a://ubs-datasets/FRACTAL/data/train/*.parquet",
                    help="input parquet path (glob) or single file")
parser.add_argument("--s3_test_parquet", type=str, default="s3a://ubs-datasets/FRACTAL/data/test/*.parquet",
                    help="input parquet path (glob) or single file")
parser.add_argument("--s3_val_parquet", type=str, default="s3a://ubs-datasets/FRACTAL/data/val/*.parquet",
                    help="input parquet path (glob) or single file")


parser.add_argument("--fraction", type=float, default=0.01, help="sampling fraction (0-1)")
parser.add_argument("--sample_max", type=int, default=100000, help="max rows for local sample")
parser.add_argument("--label_col", type=str, default="classification", help="target column name")
parser.add_argument("--skip_sample_save", action="store_true", help="skip saving a new sample parquet")
args, _ = parser.parse_known_args()

# ------------------------------------
# 0.4 File Paths Settings
# ------------------------------------
s3_train_parquet = args.s3_train_parquet
s3_test_parquet= args.s3_test_parquet
s3_val_parquet= args.s3_val_parquet

# s3_train_parquet="data/s3/train/*.parquet"
# s3_test_parquet="data/s3/train/*.parquet"
# s3_val_parquet="data/s3/train/*.parquet"


# ------------------------------------
# 0.5 Configure logging
# ------------------------------------
# Create log directory
log_dir = Path("logs")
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
# 0.6 Context manager to measure and log execution time of code blocks for performance monitoring
# ------------------------------------
@contextmanager
def log_time(task_name: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        end = time.perf_counter()
        project_logger.info(f"{task_name} completed in {end - start:.3f} seconds")


# =========================================
# 1. EXPLORATORY DATA ANALYSIS / DATA PREPROCESSING
# =========================================

# ------------------------------------
# 1.1 READ PARQUET FILES and print schema
# ------------------------------------
train_psdf = spark.read.parquet(s3_train_parquet)
test_psdf = spark.read.parquet(s3_test_parquet)
val_psdf = spark.read.parquet(s3_val_parquet)

schema_str = train_psdf._jdf.schema().treeString()
project_logger.info(f"DATAFRAME SCHEMA:\n{schema_str}")
print(train_psdf.show())

# ------------------------------------
# 1.2 Data Quality Check: Check Null Values
# ------------------------------------
class NullHandler(Transformer):

    def __init__(self):
        super().__init__()

    def _count_null_values(self, df):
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

    def _transform(self, df):
        self._count_null_values(df)
        df2 = df.dropna(how="any")
        project_logger.info(f"Dropped {df.count() - df2.count()} rows")

        new_schema = StructType([
            StructField(f.name, f.dataType, nullable=False) for f in df2.schema
        ])

        df3 = spark.createDataFrame(df2.rdd, schema=new_schema)
        schema_str = df3._jdf.schema().treeString()
        project_logger.info(f"Dataframe schema after checking null values:\n{schema_str}")

        return df3
# class NullHandler(Transformer): # DefaultParamsReadable, DefaultParamsWritable
#     def __init__(self):
#         super().__init__()

#     def _count_null_values(self, df):
#         exprs = [
#             count(
#                 when(
#                     col(c).isNull()
#                     | (isnan(col(c)) if t in ["double", "short", "integer", "float"] else False),
#                     c
#                 )
#             ).alias(c)
#             for c, t in df.dtypes
#         ]
#         with log_time("NULL/NaN count computation"):
#             null_counts = df.select(*exprs).collect()[0].asDict()
#         table_str = "Column Name         Null Count\n" + "-" * 30 + "\n"
#         for col_name, nulls in null_counts.items():
#             table_str += f"{col_name:<20} {nulls:>5}\n"
#         project_logger.info("Table of NULL/NaN count in datasets:\n%s", table_str)

#     def _transform(self, df):
#         self._count_null_values(df)
#         df2 = df.dropna(how="any")
#         project_logger.info(f"Dropped {df.count() - df2.count()} rows")
        
#         new_schema = StructType([
#                 StructField(f.name, f.dataType, nullable=False) for f in df2.schema
#             ])
#         df3 = spark.createDataFrame(df2.rdd, schema=new_schema)
#         schema_str = df3._jdf.schema().treeString()
#         project_logger.info(f"Dataframe schema after checking null values:\n{schema_str}")
        
#         return df3

# ------------------------------------
# 1.3 Data Quality Check: Check and remove duplicates
# ------------------------------------

class DuplicateHandler(Transformer):  #DefaultParamsReadable, DefaultParamsWritable
    def _transform(self, df):
        with log_time("DUPLICATES COUNT COMPUTATION"):
            before_count = df.count()
            df2 = df.dropDuplicates()
            after_count = df2.count()
        project_logger.info(f"Total duplicates rows in dataset:  {before_count - after_count}")
        project_logger.info(f"Removed {before_count - after_count} duplicate rows")
        return df2

#------------------------------------
# 1.4 Data Transformation Pipeline
# ------------------------------------
# data_pipeline = Pipeline(stages=[
#     NullHandler(),       
#     DuplicateHandler(),           
# ])

# pipeline_model = data_pipeline.fit(train_psdf)
# project_logger.info("========= APPLYING TRANSFORMATION IN TRAIN DATASETS =============")
# train_psdf_1 = pipeline_model.transform(train_psdf).persist()
# project_logger.info("========= APPLYING TRANSFORMATION IN TEST DATASETS =============")
# test_psdf_1 = pipeline_model.transform(test_psdf).persist()
# project_logger.info("========= APPLYING TRANSFORMATION IN VAL DATASETS =============")
# val_psdf_1 = pipeline_model.transform(val_psdf).persist()


# ------------------------------------
# 1.5 Explanatory Variables Analysis
# ------------------------------------

# 1.4 NUMERIC SUMMARY STATS
# ------------------------------------
# print(train_psdf_1.dtypes)
def eval_numeric_columns(df):
    numeric_cols = [c for c, t in df.dtypes if t in ("int","smallint", "short","double",'float','bigint')]
    if numeric_cols:
        with log_time("DESCRIPTIVE STATISTICS"):
            desc_df = df.select(numeric_cols).describe()
            project_logger.info("==== NUMERIC SUMMARY ====")
            project_logger.info("\n" + desc_df.toPandas().to_string(index=False))
            # for row in desc_df.collect():
            #     project_logger.info(row.asDict())
    else:
        project_logger.info("No numeric columns found for descriptive statistics.")

# eval_numeric_columns(train_psdf_1)

# ------------------------------------
# 1.5 CATEGORICAL COLUMN ANALYSIS
# ------------------------------------
def eval_categorical_columns(df):
    categorical_cols = [c for c, t in df.dtypes if t == "string"]
    project_logger.info("==== CATEGORICAL COLUMNS CARDINALITY ====")
    for c in categorical_cols:
        card = df.select(c).distinct().count()
        project_logger.info(f"{c:<25} unique values: {card}")
# eval_categorical_columns(train_psdf_1)


# =========================================
# 1.6 TARGET VARIABLE DATA ANALYSIS
# =========================================
# Function to analyze classification distribution
def analyze_distribution(df, col_name):
    """Analyze and print distribution of classification column"""
    with log_time(f"Analyszing Distribution of Target Variable: {col_name}"):
        # Total records
        total_records = df.count()
        # print(f"\nTotal Records: {total_records:,}")
        
        # Check if classification column exists
        if col_name not in df.columns:
            print(f"\n Column '{col_name}' not found in dataset!")
            print(f"Available columns: {df.columns}")
            return None
        
        # Get distribution
        distribution = df.groupBy(col_name) \
            .agg(count("*").alias("count")) \
            .withColumn("percentage", spark_round((col("count") / lit(total_records)) * 100, 2)) \
            .orderBy(col(col_name))
        
        print(f"\nDistribution by '{col_name}':")
        distribution.show(100, truncate=False)
        
        # Additional statistics
        num_classes = distribution.count()
        print(f"\nNumber of distinct classes: {num_classes}")
        
        # Get min and max counts with proper aliases
        stats = distribution.agg(
            spark_min("count").alias("min_count"),
            spark_max("count").alias("max_count"),
            spark_avg("count").alias("avg_count")
        ).collect()[0]
        
        print(f"Min count per class: {int(stats['min_count']):,}")
        print(f"Max count per class: {int(stats['max_count']):,}")
        print(f"Avg count per class: {int(stats['avg_count']):,}")
        return distribution

_ = analyze_distribution(train_psdf_1, "Classification")


