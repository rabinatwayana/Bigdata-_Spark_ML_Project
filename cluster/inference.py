'''
Authors: Rabina Twayana, Sahar Mohamed, Dastan Nurbukey
File: inference.py
Project: Lidar Point Land Cover Classification Based on Machine Learning and Distributed Spark Framework 
Last Updated: 2025-11-15
'''

# =========================================
# Random Forest Inference Pipeline with PySpark
# =========================================
'''
For experiment: Run following command in cluster terminal
Format: spark-submit --master yarn --packages ch.cern.sparkmeasure:spark-measure_2.12:0.27 --deploy-mode <cluster|client> <SCRIPT.py> 
Example Usage: spark-submit --master yarn --packages ch.cern.sparkmeasure:spark-measure_2.12:0.27 --deploy-mode cluster inference.py

In this python file, using the saved preprocess pipeline and model from the ML RF workflow, inference is perform on test set.
Output Log File: inference.log
'''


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


# Initialize the spark session
spark = (SparkSession.builder.appName(f'RandomForest Model Inference') # Sets the Spark application name shown in the Spark UI, YARN, and logs
    .config(
            "spark.hadoop.fs.s3a.aws.credentials.provider",
            "com.amazonaws.auth.DefaultAWSCredentialsProviderChain",
        ) # Uses AWS's DefaultAWSCredentialsProviderChain to automatically resolve credentials
    .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem") # Enables the S3A filesystem implementation and access S3
    .config("spark.jars.packages", "org.apache.hadoop:hadoop-aws:3.3.1") # Provides the Hadoop AWS package required for S3A access
    .config('spark.executor.instances', 8) # Configure the number of executor instances for parallel processing
    .config('spark.executor.memory',"8g" ) # Configures memory allocation for each executor
    .config('spark.driver.memory', "8g") # Allocates memory for the Spark driver
    .config('spark.executor.cores', 2) # Sets the number of CPU cores available per executor
    .config("spark.yarn.executor.memoryOverhead", "8g") # Additional off-heap memory allocated to executors to supports large native memory operations
    .config("spark.yarn.driver.memoryOverhead", "6g") # Additional off-heap memory allocated to drivers to supports large native memory operations
    .config("spark.driver.maxResultSize", "2g") # To control the maximum size of results returned to the driver
    .config('spark.dynamicAllocation.enabled', 'false') # Disables dynamic allocation and enforces a fixed number of executors
    .config('spark.speculation', 'true') # Detect slow tasks (“stragglers”) and re-run them elsewhere
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") # Default is Java serializer, Switches to Kryo serializer which is faster and more efficient than Java serialization.
    .config('spark.sql.shuffle.partitions', (8 * 2 * 4)) # Configure number of shuffle partitions for operations like joins and aggregations. Default=200, source: https://d197for5662m48.cloudfront.net/documents/publicationstatus/232726/preprint_pdf/93ddd8967b1e53f2911fb9ed42d1e74b.pdf
    .config("spark.sql.files.maxPartitionBytes", "268435456")   # set maximim 256 MB per partition while reading files
    .config("spark.sql.adaptive.enabled", "true") # coalesce or repartition automatically at run time
    .config("spark.sql.adaptive.advisoryPartitionSizeInBytes", "134217728")  # 128MB
    .getOrCreate()
    )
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


# ------------------------------------
# Redefining the custom Trasformers created during ML workflow 
# ------------------------------------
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

# Read the data in which we want to perform inference
test_psdf = spark.read.parquet("s3a://ubs-datasets/FRACTAL/data/test/*.parquet")

#--------------------------------------
# Load the fitted preprocessing pipeline
#--------------------------------------
with log_time("Transformation pipeline loaded"):
    preprocess_pipeline_path = "s3://ubs-homes/erasmus/rabina/preprocess/16_exec_3_frac"
    loaded_preprocess_pipeline = PipelineModel.load(preprocess_pipeline_path)

# Apply preprocessing to new data
# train_feat_df = loaded_preprocess_pipeline.transform(train_psdf)
with log_time("Data transformation"):
    test_feat_df = loaded_preprocess_pipeline.transform(test_psdf)
    test_feat_df.show()

#--------------------------------------
# Load the trained RF model
#--------------------------------------
with log_time("Model loaded"):
    rf_model_path = "s3://ubs-homes/erasmus/rabina/models/16_exec_3_frac"
    loaded_rf_model = RandomForestClassificationModel.load(rf_model_path)

#--------------------------------------
# Make predictions
#--------------------------------------
with log_time("Model inference"):
    test_pred_df = loaded_rf_model.transform(test_feat_df)
    test_pred_df.show()
spark.stop()
