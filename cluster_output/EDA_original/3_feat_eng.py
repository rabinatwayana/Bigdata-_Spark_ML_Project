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
from pyspark.sql.functions import udf, col
from pyspark.sql.types import DoubleType
from sparkmeasure import TaskMetrics

# from pyspark.sql import functions as F

default_executor_mem= "8g"
default_driver_mem= "8g"

def main(args):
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

    #local machine
    # spark = SparkSession.builder.appName("ParquetExample").master("local[*]").getOrCreate()

    #docker machine
    # spark = SparkSession.builder \
    # .appName("WordCountTest") \
    # .master("local[*]")\
    # .getOrCreate()

    # .master("spark://spark-master:7077") \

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
    # 0.4 File Paths Settings
    # ------------------------------------
    s3_train_parquet = args.s3_train_parquet
    s3_test_parquet= args.s3_test_parquet
    s3_val_parquet= args.s3_val_parquet


    # ------------------------------------
    # 0.5 Configure logging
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

    # schema_str = train_psdf._jdf.schema().treeString()
    # project_logger.info(f"DATAFRAME SCHEMA:\n{schema_str}")
    # print(train_psdf.show())

    # ------------------------------------
    # 1.2 Data Quality Check: Check Null Values
    # ------------------------------------
    # class NullHandler(Transformer):
    #     def __init__(self):
    #         super().__init__()

    #     def _transform(self, df):
    #         taskmetrics.begin()
    #         df2 = df.dropna(how="any")
    #         taskmetrics.end()
    #         print("\n============< DROPPING NULL >============\n")
    #         taskmetrics.print_report()
    #         print("\n=====================================================\n")

    #         return df2

    # # ------------------------------------
    # # 1.3 Data Quality Check: Check and remove duplicates
    # # ------------------------------------

    # class DuplicateHandler(Transformer):  #DefaultParamsReadable, DefaultParamsWritable
    #     def _transform(self, df):
    #         taskmetrics.begin()
    #         df2 = df.dropDuplicates()
    #         taskmetrics.end()
    #         print("\n============< DROPPING DUPLICATES >============\n")
    #         taskmetrics.print_report()
    #         print("\n=====================================================\n")
    #         return df2

    #------------------------------------
    # 1.4 Split XYZ
    # ------------------------------------ 
    
    #------------------------------------
    # 1.4 Split XYZ
    # ------------------------------------ 
    class SplitXYZ(Transformer):  #DefaultParamsReadable, DefaultParamsWritable
        def _transform(self, df):
            with log_time("SPLITTING XYZ COLUMNS"):
                taskmetrics.begin()
                df = df.withColumn("X", col("xyz").getItem(0)) \
                .withColumn("Y", col("xyz").getItem(1)) \
                .withColumn("Z", col("xyz").getItem(2))
                project_logger.info("==== SEPERATED XYZ TO X, Y, Z COLUMNS ====")
            project_logger.info(f"SEPERATED XYZ TO X, Y, Z COLUMNS")
            project_logger.info(f"New Schema:\n{df._jdf.schema().treeString()}")
            return df
    
    class ReMapClasses(Transformer):  #DefaultParamsReadable, DefaultParamsWritable
        def _transform(self, df):
            with log_time("Remap Classification"):
                taskmetrics.begin()
                df = df.withColumn("Classification",
                                   when(col("Classification")==1,lit(1))
                                   .when(col("Classification")==2,lit(2))
                                   .when(col("Classification").isin(3,4,5),lit(3))
                                   .when(col("Classification")==6,lit(4))
                                   .when(col("Classification")==9,lit(5))
                                   .when(col("Classification")==17,lit(6))
                                   .when(col("Classification")==64,lit(7))
                                   .when(col("Classification").isin(65,66),lit(8))
                                   .otherwise(lit(0))
                )
                taskmetrics.end()
                print("\n============< Remap Classification >============\n")
                taskmetrics.print_report()
                print("\n=====================================================\n")
            return df
        
    class NormalizeZ(Transformer):  #DefaultParamsReadable, DefaultParamsWritable
        def _transform(self, df):
            with log_time("Adding Norm Z"):
                taskmetrics.begin()
                min_z = df.agg(spark_min("Z").alias("minZ")).collect()[0]["minZ"]
                df = df.withColumn("NormZ", col("Z") - lit(min_z))
                taskmetrics.end()
                print("\n============< Z Normalization >============\n")
                taskmetrics.print_report()
                print("\n=====================================================\n")
            return df
        
    #------------------------------------
    # 1.4 Add spectral indices
    # ------------------------------------ 
    class SpectalIndices(Transformer):  # DefaultParamsReadable, DefaultParamsWritable
        def _transform(self, df):
            with log_time("ADDING SPECTRAL INDICES COLUMNS"):
                taskmetrics.begin()
                # define safe division once
                def safe_div(n, d):
                    return float(n) / float(d) if d and d != 0 else 0.0
                safe_div_udf = udf(safe_div, DoubleType())

                df = (
                    df.withColumn(
                        "NDVI",
                        safe_div_udf(col("Infrared") - col("Red"),
                                    col("Infrared") + col("Red"))
                    )
                    .withColumn(
                        "GNR",
                        safe_div_udf(col("Green") - col("Red"),
                                    col("Green") + col("Red"))
                    )
                    .withColumn(
                        "Brightness",
                        (col("Red") + col("Green") + col("Blue")) / 3
                    )
                )

                # only keep columns that actually exist in df
                keep_cols = [
                    "X", "Y", "NormZ",
                    "Red", "Green", "Blue", "Infrared",
                    "NDVI", "GNR", "Brightness",
                     "Intensity","Classification"
                ]
                keep_cols_present = [c for c in keep_cols if c in df.columns]

                df_fe = df.select(*keep_cols_present)
                taskmetrics.end()
                print("\n============< Computing Indices >============\n")
                taskmetrics.print_report()
                print("\n=====================================================\n")
                # project_logger.info("==== SPECTRAL INDICES ADDED ====")
                # project_logger.info(f"Result schema:\n{df_fe._jdf.schema().treeString()}")
                return df_fe

    # ---------- reorder pipeline and write after transform ----------
    data_pipeline = Pipeline(stages=[
        SplitXYZ(),
        ReMapClasses(),
        NormalizeZ(),      # compute NormZ right after splitting XYZ
        SpectalIndices()   # then compute spectral indices and select final FE
    ])
    taskmetrics.begin()
    with log_time("Transformation fitting"): 
        pipeline_model = data_pipeline.fit(train_psdf)
    taskmetrics.end()
    print("\n============< Transformation fitting save in s3 >============\n")
    taskmetrics.print_report()
    print("\n=====================================================\n")
    project_logger.info("========= APPLYING TRANSFORMATION IN TRAIN DATASETS =============")
    
    # saving feature-engineered DF to disk:
    # output_path = "FE-Result"   
    # import os
    # os.makedirs(output_path, exist_ok=True)

    taskmetrics.begin()
    # transform -> returns a DataFrame
    with log_time("Train data transformation"): 
        train_psdf_1 = pipeline_model.transform(train_psdf)
        project_logger.info("=======Train sample after transformation========\n")
        train_psdf_1.show()

    # print(f"Directory '{output_path}' is ready.")
    project_logger.info("========= SAVE TRAIN DATASETS IN S3 =============")
    with log_time(" Save transformed train data"):
        train_output_path="s3a://ubs-homes/erasmus/rabina/fractal/train"
        train_psdf_1.write.mode("overwrite").option("compression", "snappy").parquet(train_output_path)
        project_logger.info(f"Feature-engineered parquet written to {train_output_path}")
    
    taskmetrics.end()
    print("\n============< Train data transformation and save in s3 >============\n")
    taskmetrics.print_report()
    print("\n=====================================================\n")

    
    taskmetrics.begin()
    # print(f"Directory '{output_path}' is ready.")
    project_logger.info("========= SAVE TEST DATASETS IN S3 =============")
    with log_time("Test data transformation"): 
        test_psdf_1 = pipeline_model.transform(test_psdf)
        project_logger.info("=======Test sample after transformation========\n")
        test_psdf_1.show()
    with log_time(" Save transformed test data"):
        test_output_path="s3a://ubs-homes/erasmus/rabina/fractal/test"
        test_psdf_1.write.mode("overwrite").option("compression", "snappy").parquet(test_output_path)
        project_logger.info(f"Feature-engineered parquet written to {test_psdf_1}")

    taskmetrics.end()
    print("\n============< Test data transformation and save in s3 >============\n")
    taskmetrics.print_report()
    print("\n=====================================================\n")
    # transform -> returns a DataFrame 


    # print(f"Directory '{output_path}' is ready.")
    taskmetrics.begin()
    project_logger.info("========= SAVE VAL DATASETS IN S3 =============")
    with log_time("Val data transformation"): 
        val_psdf_1 = pipeline_model.transform(val_psdf)
        project_logger.info("=======Val sample after transformation========\n")
        val_psdf_1.show()
    with log_time(" Save transformed val data"): 
        val_output_path="s3a://ubs-homes/erasmus/rabina/fractal/val"
        val_psdf_1.write.mode("overwrite").option("compression", "snappy").parquet(val_output_path)
        project_logger.info(f"Feature-engineered parquet written to {val_output_path}")
    taskmetrics.end()
    print("\n============< Val data transformation and save in s3 >============\n")
    taskmetrics.print_report()
    print("\n=====================================================\n")


    # project_logger.info(train_psdf_1.show())

    # pipeline_model = data_pipeline.fit(train_psdf)
    # project_logger.info("========= APPLYING TRANSFORMATION IN TRAIN DATASETS =============")
    # train_psdf_1 = pipeline_model.transform(train_psdf).persist()
    # project_logger.info("========= APPLYING TRANSFORMATION IN TEST DATASETS =============")
    # test_psdf_1 = pipeline_model.transform(test_psdf).persist()
    # project_logger.info("========= APPLYING TRANSFORMATION IN VAL DATASETS =============")
    # val_psdf_1 = pipeline_model.transform(val_psdf).persist()

    # project_logger.info(train_psdf_1.show())
    # project_logger.info(test_psdf_1.show())
    # project_logger.info(val_psdf_1.show())


    # ------------------------------------
    # 1.5 Explanatory Variables Analysis
    # ------------------------------------

    # 1.4 NUMERIC SUMMARY STATS
    # ------------------------------------
    def eval_numeric_columns(df):
        numeric_cols = [c for c, t in df.dtypes if t in ("int","smallint", "short","double",'float','bigint')]
        if numeric_cols:
            with log_time("DESCRIPTIVE STATISTICS"):
                desc_df = df.select(numeric_cols).describe()
                project_logger.info("==== NUMERIC SUMMARY ====")
                project_logger.info("\n" + desc_df.toPandas().to_string(index=False))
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
            # print(f"\nDistribution by '{col_name}':")
            # distribution.show(100, truncate=False)
            # taskmetrics.end()
            # print("\n============< Analyze Distribution >============\n")
            # taskmetrics.print_report()
            # print("\n=====================================================\n")
            # return distribution
        
    # print("\n============< Train Classification Distribution >============\n")
    # _ = analyze_distribution(train_psdf, "Classification")

    # print("\n============< Test Classification Distribution >============\n")
    # _ = analyze_distribution(test_psdf, "Classification")
    # print("\n============< Validation Classification Distribution >============\n")
    # _ = analyze_distribution(val_psdf, "Classification")

    spark.stop()


if __name__ == "__main__":
    # parse command line arguments
    parser = argparse.ArgumentParser(description="PySpark program arguments")

    # s3_train_parquet="data/s3/train/*.parquet"
    # s3_test_parquet="data/s3/train/*.parquet"
    # s3_val_parquet="data/s3/train/*.parquet"

    # s3_train_parquet="s3a://ubs-datasets/FRACTAL/data/TRAIN-0436_6399-002955257.parquet"
    # s3_test_parquet="s3a://ubs-datasets/FRACTAL/data/TEST-0436_6384-002325248.parquet"
    # s3_val_parquet="s3a://ubs-datasets/FRACTAL/data/VAL-0436_6406-003134108.parquet"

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
    # parser.add_argument("--log_dir", type=str, default="/opt/spark/spark-events", help="log save directory")
    parser.add_argument("--log_dir", type=str, default="logs", help="log save directory")

    parser.add_argument("--fraction", type=float, default=0.01, help="sampling fraction (0-1)")

    parser.add_argument("--sample_max", type=int, default=100000, help="max rows for local sample")
    parser.add_argument("--label_col", type=str, default="classification", help="target column name")
    parser.add_argument("--skip_sample_save", action="store_true", help="skip saving a new sample parquet")
    args, _ = parser.parse_known_args()

    # launch the computation
    main(args)

