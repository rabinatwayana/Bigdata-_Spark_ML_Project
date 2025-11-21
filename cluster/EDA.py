'''
Authors: Rabina Twayana, Sahar Mohamed, Dastan Nurbukey
File: EDA.py
Project: Lidar Point Land Cover Classification Based on Machine Learning and Distributed Spark Framework 
Last Updated: 2025-11-15
'''

# =========================================
# EXPLORATORY DATA ANALYSIS
# =========================================
'''
For experiment: Run following command in cluster terminal
Format: spark-submit --master yarn --packages ch.cern.sparkmeasure:spark-measure_2.12:0.27 --deploy-mode <cluster|client> <SCRIPT.py> 
Example Usage: spark-submit --master yarn --packages ch.cern.sparkmeasure:spark-measure_2.12:0.27 --deploy-mode cluster EDA.py

In this python file, Exploratory Data Analysis was done.
This includes evaluation of null values and and check the class distribution of train, test and val set was calculated.

Output Log File: eda_log.log
'''

# ------------------------------------
# Import Libraries-
# ------------------------------------
from pyspark.sql import SparkSession  # Spark entry point and session builder
from pyspark.sql.functions import col, count, isnan, when, lit, round as spark_round  # Useful DataFrame functions
from pyspark.sql.types import StructType, StructField  # Types used to reconstruct schema
from sparkmeasure import TaskMetrics  # Tool to collect Spark performance metrics
import time  # Time utilities to measure durations
import logging  # Python logging module to record run information
from contextlib import contextmanager  # Helper to create the log_time context manager
from pathlib import Path  # Filesystem path helper to create log directories
import sys  # System utilities used for stdout/stderr redirection
import argparse  # CLI argument parsing


def main(args):
    # ------------------------------------
    # Spark Session Setting
    # ------------------------------------
    spark = (
        SparkSession.builder.appName("Project1")  # Build a SparkSession and give the app a name
        .config(
            "spark.hadoop.fs.s3a.aws.credentials.provider",
            "com.amazonaws.auth.DefaultAWSCredentialsProviderChain",
        )  # Configure Spark to use the default AWS credential provider chain for S3 access
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")  # Use the S3A filesystem implementation
        .config("spark.jars.packages", "org.apache.hadoop:hadoop-aws:3.3.1")  # Add Hadoop-AWS jar to access S3
        .getOrCreate()
    )  # Create or retrieve the SparkSession instance

    spark.sparkContext.setLogLevel("WARN")  # Reduce Spark log verbosity to WARN
    executor_mem = args.executor_mem  # Read executor memory configuration from args
    driver_mem = args.driver_mem  # Read driver memory configuration from args
    taskmetrics = TaskMetrics(spark)  # Initialize TaskMetrics to measure Spark task-level metrics

    print("==============< Program parameters >=============== ")  # Print a header for runtime parameters
    print("- executor memory= {}".format(executor_mem))  # Print executor memory value
    print("- driver memory= {}".format(driver_mem))  # Print driver memory value
    print("================================================= ")  # End header

    # ------------------------------------
    # File Paths Settings
    # ------------------------------------
    s3_train_parquet = args.s3_train_parquet  # S3 path or glob pattern for training parquet files
    s3_test_parquet = args.s3_test_parquet  # S3 path or glob pattern for testing parquet files
    s3_val_parquet = args.s3_val_parquet  # S3 path or glob pattern for validation parquet files

    # ------------------------------------
    # Configure logging
    # ------------------------------------
    # Create log directory
    log_dir = Path(args.log_dir)  # Path object for the logging directory
    log_dir.mkdir(exist_ok=True)  # Make directory if it doesn't exist (no error if exists)
    project_log_file = log_dir / "eda_log.log"  # Path object for the project log file

    # ====Logger for selective project logs====
    project_logger = logging.getLogger("project_logger")  # Create or get a named logger for the project
    project_logger.setLevel(logging.INFO)  # Set the logger level to INFO

    # File handler
    file_handler = logging.FileHandler(project_log_file, mode="w")  # File handler that overwrites on each run
    file_handler.setLevel(logging.INFO)  # File handler captures INFO and above
    file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))  # Set message format
    project_logger.addHandler(file_handler)  # Attach file handler to project logger

    # Console handler
    console_handler = logging.StreamHandler()  # Stream handler for console output
    console_handler.setLevel(logging.INFO)  # Console handler captures INFO and above
    console_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))  # Same message format as file
    project_logger.addHandler(console_handler)  # Attach console handler

    # Prevent propagation to root logger
    project_logger.propagate = False  # Avoid duplicate messages propagated to root logger

    # # --- redirect print + stderr ---
    class StreamToLogger(object):
        def __init__(self, logger, level):
            self.logger = logger  # Store the logger instance
            self.level = level  # Store the log level to use for redirected messages

        def write(self, message):
            if message.strip():  # Only log non-empty messages
                self.logger.log(self.level, message.strip())  # Redirect print to logger

        def flush(self):
            pass  # No-op flush to satisfy file-like interface required by sys.stdout

    sys.stdout = StreamToLogger(project_logger, logging.INFO)  # Redirect standard output to logger at INFO level
    sys.stderr = StreamToLogger(project_logger, logging.ERROR)  # Redirect standard error to logger at ERROR level

    # ------------------------------------
    # Context manager to measure and log execution time of code blocks for performance monitoring
    # ------------------------------------
    @contextmanager
    def log_time(task_name: str):
        start = time.perf_counter()  # Record start time 
        try:
            yield  # Execute wrapped block
        finally:
            end = time.perf_counter()  # Record end time
            project_logger.info(f"{task_name} completed in {end - start:.3f} seconds")  # Log elapsed time


    # ------------------------------------
    # READ PARQUET FILES and print schema
    # ------------------------------------
    train_psdf = spark.read.parquet(s3_train_parquet)  # Read training parquet files into a DataFrame
    test_psdf = spark.read.parquet(s3_test_parquet)  # Read testing parquet files into a DataFrame
    val_psdf = spark.read.parquet(s3_val_parquet)  # Read validation parquet files into a DataFrame

    schema_str = train_psdf._jdf.schema().treeString()  # Get schema string representation through the Java object
    project_logger.info(f"DATAFRAME SCHEMA:{schema_str}")  # Log the dataframe schema for auditing
    print(train_psdf.show())  # Print the first rows of train dataset to stdout (now redirected to logger)

    # ------------------------------------
    # Data Quality Check: Check Null Values
    # ------------------------------------
    def null_handler(df):
        '''
        Counts null and NaN values for each column and logs a summary table.

        Input:
            df: Input PySpark DataFrame to check and clean.
        
        Returns:
            df : Cleaned df after dropping null values

        '''
        exprs = [
                count(
                    when(
                        col(c).isNull()
                        | (isnan(col(c)) if t.lower() in ["double", "short", "integer", "float"] else lit(False)),
                        c
                    )
                ).alias(c)
                for c, t in df.dtypes
            ]  # Build per-column expressions to count nulls and NaNs based on dtype

        with log_time("NULL/NaN count computation"):
            null_counts = df.select(*exprs).collect()[0].asDict()  # Execute counts and collect results to driver

        table_str = "Column Name    Null Count " + "-" * 30 + " \n"  # Initialize formatted table string
        for col_name, nulls in null_counts.items():
            table_str += f"{col_name:<20} {nulls:>5}"  # Append each column's null count to the table string

        project_logger.info("Table of NULL/NaN count in datasets: \n%s", table_str)  # Log the table of null counts

        df2 = df.dropna(how="any")  # Drop rows that contain any null values
        project_logger.info(f"Dropped {df.count() - df2.count()} rows")  # Log how many rows were dropped

        new_schema = StructType([
            StructField(f.name, f.dataType, nullable=False) for f in df2.schema
        ])  # Create a new non-nullable schema from the cleaned DataFrame

        df3 = spark.createDataFrame(df2.rdd, schema=new_schema)  # Recreate dataframe with enforced non-nullable schema
        schema_str = df3._jdf.schema().treeString()  # Get schema string after enforcement
        project_logger.info(f"Dataframe schema after checking null values: \n{schema_str}")  # Log new schema
        return df2  # Return the cleaned DataFrame without nulls
    
    _ = null_handler(train_psdf)  # Run null handler on training DataFrame and ignore returned value

    # =========================================
    # TARGET VARIABLE DATA ANALYSIS
    # =========================================
    # Function to analyze classification distribution
    def analyze_distribution(df, col_name):
        """
        Analyze and print distribution of given col_name.

        Input:
            df: Input PySpark DataFrame to check and clean.
        
        Output:
            logs the distribution of valriables both in count and percentage
        
        """
        with log_time(f"Analyszing Distribution of Target Variable: {col_name}"):
            taskmetrics.begin()  # Start task-level metrics collection for this block
            # Check if classification column exists
            if col_name not in df.columns:
                print(f"Column '{col_name}' not found in dataset!")  # Inform if requested column is missing
                print(f"Available columns: {df.columns}")  # Print the available columns for debugging
                return None  # Return None to signal missing column
            # Get distribution
            total_records = df.count()  # Count total number of rows in DataFrame
            distribution = df.groupBy(col_name) \
                .agg(count("*").alias("count")) \
                .withColumn("percentage", spark_round((col("count") / lit(total_records)) * 100, 2)) \
                .orderBy(col(col_name))  # Compute count and percentage per class and order by class label
            print(f"Distribution by '{col_name}':")  # Print header before showing distribution
            distribution.show(100, truncate=False)  # Show up to 100 rows of distribution without truncation
            taskmetrics.end()  # End task-level metrics collection for this block
            print("============< Analyze Distribution >============")  # Print separator
            taskmetrics.print_report()  # Print SparkMeasure report for tasks
            print("=====================================================")  # Print closing separator
            return distribution  # Return the computed distribution DataFrame
        
    print("============< Train Classification Distribution >============")  # Header for train distribution
    _ = analyze_distribution(train_psdf, "Classification")  # Compute and show train distribution

    print("============< Test Classification Distribution >============")  # Header for test distribution
    _ = analyze_distribution(test_psdf, "Classification")  # Compute and show test distribution

    print("============< Validation Classification Distribution >===========")  # Header for validation distribution
    _ = analyze_distribution(val_psdf, "Classification")  # Compute and show validation distribution

    spark.stop()  # Gracefully stop Spark session to free resources


if __name__ == "__main__":
    default_executor_mem = "4g"  # Default executor memory if not provided via CLI
    default_driver_mem = "4g"  # Default driver memory if not provided via CLI

    # parse command line arguments
    parser = argparse.ArgumentParser(description="PySpark program arguments")  # Argument parser for CLI options

    s3_train_parquet = "s3a://ubs-datasets/FRACTAL/data/train/*.parquet"  # Default train parquet glob path
    s3_test_parquet = "s3a://ubs-datasets/FRACTAL/data/test/*.parquet"  # Default test parquet glob path
    s3_val_parquet = "s3a://ubs-datasets/FRACTAL/data/val/*.parquet"  # Default val parquet glob path

    # ------------------------------
    # POSSIBLE OPTION TO PASS ARGUMENTS from CLI
    # ------------------------------
    # If not passed from CLI, default values will be used
    parser.add_argument("--executor-mem",
                        required=False, help="executor memory",
                        default=default_executor_mem)  # CLI arg: executor memory
    parser.add_argument("--driver-mem",
                        required=False, help="driver memory",
                        default=default_driver_mem)  # CLI arg: driver memory
    parser.add_argument("--s3_train_parquet", type=str, default=s3_train_parquet,
                        help="input parquet path (glob) or single file")  # CLI arg: train path
    parser.add_argument("--s3_test_parquet", type=str, default=s3_test_parquet,
                        help="input parquet path (glob) or single file")  # CLI arg: test path
    parser.add_argument("--s3_val_parquet", type=str, default=s3_val_parquet,
                        help="input parquet path (glob) or single file")  # CLI arg: val path
    parser.add_argument("--log_dir", type=str, default="logs", help="log save directory")  # CLI arg: log dir

    args, _ = parser.parse_known_args()  # Parse known args (tolerant to extra args passed by spark-submit)

    main(args)  # Run the main function with parsed arguments