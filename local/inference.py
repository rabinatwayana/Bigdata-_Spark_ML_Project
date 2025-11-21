from pyspark.ml import PipelineModel
from pyspark.ml.classification import RandomForestClassificationModel
from pyspark.sql import SparkSession
from pyspark.ml import Transformer
from pyspark.sql.types import DoubleType
from pyspark.sql.functions import udf
from pyspark.ml.util import DefaultParamsWritable, DefaultParamsReadable
from pyspark.sql.functions import col, when, lit, round as spark_round, min as spark_min
import time
import time
import logging
from contextlib import contextmanager
from pathlib import Path
import sys

# spark = (SparkSession.builder.appName(f'RandomForest Inference')
#     .config(
#             "spark.hadoop.fs.s3a.aws.credentials.provider",
#             "com.amazonaws.auth.DefaultAWSCredentialsProviderChain",
#         )
#     .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
#     .config("spark.jars.packages", "org.apache.hadoop:hadoop-aws:3.3.1")
#     .config('spark.executor.instances', 8)
#     .config('spark.executor.memory', "8g")
#     .config('spark.driver.memory', "8g")
#     .config('spark.executor.cores', 2)
#     .config("spark.yarn.executor.memoryOverhead", "8g")
#     .config("spark.yarn.driver.memoryOverhead", "6g")
#     .config("spark.driver.maxResultSize", "3g")
#     .config('spark.dynamicAllocation.enabled', 'false')
#     .config('spark.speculation', 'true') #Detect slow tasks (“stragglers”) and re-run them elsewhere
#     .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
#     .config('spark.sql.shuffle.partitions', str((8 * 2)* 4))
#     .config("spark.sql.files.maxPartitionBytes", "268435456")   # 134217728 128 MB per partition "268435456" for 256
#     .config("spark.sql.adaptive.enabled", "true") # coalesce or repartition automatically
#     .config("spark.sql.adaptive.advisoryPartitionSizeInBytes", "134217728")  # 128MB
#     .config("spark.eventLog.enabled", "true")
#     # .config("spark.eventLog.dir", args.spark_event_log_dir)
#     .getOrCreate()
#     )

spark = SparkSession.builder \
    .appName("WordCountTest") \
    .master("spark://spark-master:7077") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")


# ------------------------------------
# 0.5 Configure logging
# ------------------------------------
# Create log directory
# log_dir = Path("logs")
log_dir=Path("logs")
log_dir.mkdir(exist_ok=True)

project_log_file = log_dir / "inference_logs.log"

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

@contextmanager
def log_time(task_name: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        end = time.perf_counter()
        project_logger.info(f"{task_name} completed in {end - start:.3f} seconds")


class SplitXYZ(Transformer,DefaultParamsWritable, DefaultParamsReadable):
    def _transform(self, df):
        # with log_time("SPLITTING XYZ COLUMNS"):
        df = df.withColumn("X", col("xyz").getItem(0)) \
                .withColumn("Y", col("xyz").getItem(1)) \
                .withColumn("Z", col("xyz").getItem(2))
        return df

class ReMapClasses(Transformer,DefaultParamsWritable, DefaultParamsReadable):
    def _transform(self, df):
        # with log_time("REMAP CLASSIFICATION"):
        df = df.withColumn("Classification",
            when(col("Classification") == 1, lit(1))
            .when(col("Classification") == 2, lit(2))
            .when(col("Classification").isin(3,4,5), lit(3))
            .when(col("Classification") == 6, lit(4))
            .when(col("Classification") == 9, lit(5))
            .when(col("Classification") == 17, lit(6))
            .when(col("Classification") == 64, lit(7))
            .when(col("Classification").isin(65,66), lit(8))
            .otherwise(lit(0))
        )
        return df

class NormalizeZ(Transformer,DefaultParamsWritable, DefaultParamsReadable):
    def _transform(self, df):
        # with log_time("NORMALIZE Z"):
        min_z = df.agg(spark_min("Z").alias("minZ")).collect()[0]["minZ"]
        df = df.withColumn("NormZ", col("Z") - lit(min_z))
        return df

class SpectralIndices(Transformer,DefaultParamsWritable, DefaultParamsReadable):
    def _transform(self, df):
        # with log_time("ADD SPECTRAL INDICES"):
        def safe_div(n, d):
            return float(n) / float(d) if d and d != 0 else 0.0
        safe_div_udf = udf(safe_div, DoubleType())

        df = (
            df.withColumn("NDVI", safe_div_udf(col("Infrared") - col("Red"), col("Infrared") + col("Red")))
                .withColumn("GNR", safe_div_udf(col("Green") - col("Red"), col("Green") + col("Red")))
                .withColumn("Brightness", (col("Red") + col("Green") + col("Blue")) / 3)
        )

        keep_cols = [
            "X", "Y", "Z", "Red", "Green", "Blue", "Infrared",
            "NDVI", "Brightness", "Intensity"
        ]
        return df.select([c for c in keep_cols if c in df.columns])


test_psdf = spark.read.parquet("s3a://ubs-datasets/FRACTAL/data/test/*.parquet")

# Load the fitted preprocessing pipeline

preprocess_pipeline_path = "s3://ubs-homes/erasmus/rabina/preprocess/16_exec_3_frac"
loaded_preprocess_pipeline = PipelineModel.load(preprocess_pipeline_path)

# Apply preprocessing to new data
# train_feat_df = loaded_preprocess_pipeline.transform(train_psdf)
with log_time("Data transformation"):
    test_feat_df = loaded_preprocess_pipeline.transform(test_psdf)
    test_feat_df.show()
# Load the trained RF model
with log_time("Model loaded"):
    rf_model_path = "s3://ubs-homes/erasmus/rabina/models/16_exec_3_frac"
    loaded_rf_model = RandomForestClassificationModel.load(rf_model_path)

# Make predictions
# train_pred_df = loaded_rf_model.transform(train_feat_df)
with log_time("Model inference"):
    test_pred_df = loaded_rf_model.transform(test_feat_df)
    test_pred_df.show()
spark.stop()
