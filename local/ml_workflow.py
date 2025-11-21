'''
Authors: Rabina Twayana, Sahar Mohamed, Dastan Nurbukey
File: spark_ml_pipeline.py
Project: Lidar Point Land Cover Classification Based on Machine Learning and Distributed Spark Framework 
Last Updated: 2025-11-15
'''

# =========================================
# SPARK PIPELINE: FEATURE ENGINEERING + MODEL TRAINING + MODEL EVALUATION
# =========================================
'''
For experiment: Run following command in cluster terminal
Format: spark-submit --master yarn --packages ch.cern.sparkmeasure:spark-measure_2.12:0.27 --deploy-mode <cluster|client> <SCRIPT.py> --fraction <FRACTION> --n_executor <NUM_EXECUTORS>--core <EXECUTOR_CORES>  --executor_mem <EXECUTOR_MEM> --driver_mem <DRIVER_MEM>
Example Usage: spark-submit --master yarn --packages ch.cern.sparkmeasure:spark-measure_2.12:0.27 --deploy-mode cluster opt_pipeline.py --fraction 10 --n_executor 8 --core 2 --executor_mem 8 --driver_mem 6
Notes: 
    - deploy-mode: 
        cluster:
            - Driver runs inside the cluster.
            - More stable for long-running or large-scale jobs.
            - No dependency on local machine performance.
            - Recommended for production, heavy workloads, and automated jobs.

        client:
            - Driver runs on the machine where spark-submit is executed.
            - Can cause lag or failure if local machine has limited resources.
            - Suitable for development, debugging, and interactive sessions.
            - Driver must stay connected; job fails if local machine disconnects.
'''

# -------------------------------------------------------------------
# Package/Library Imports:
# The following imports are used to set up a PySpark ML workflow,
# performance monitoring, and argument parsing, logging, and file/path handling.
# -------------------------------------------------------------------

# PySpark SQL related classes and functions import
from pyspark.sql import SparkSession #the entry point to programming Spark with the Dataset and DataFrame API
from pyspark.sql.functions import col, when, lit, min as spark_min, udf  # sql dataframe functions
from pyspark.sql.types import DoubleType # Double data type for DataFrame columns

# PySpark MLlib-based classes import
from pyspark.ml import Transformer, Pipeline # Base Transformer and Pipeline for ML workflows
from pyspark.ml.feature import VectorAssembler ## Combines multiple columns into a single vector column
from pyspark.ml.classification import RandomForestClassifier # Random Forest classifier
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder # For hyperparameter tuning and cross-validation
from pyspark.ml.evaluation import MulticlassClassificationEvaluator # Evaluates multi-class classification models
from pyspark.ml.util import DefaultParamsWritable, DefaultParamsReadable # To make custom Transformers or Estimators serializable and loadable


# Package for spark perfotmance monitoring
from sparkmeasure import TaskMetrics,StageMetrics #To collect Spark task and stage metrics

# Python libraries
import argparse # To parse command line arguments
import logging # For logging prints and messaged during script running
import sys  # Access system-specific info and functions
import time # To track time and measurement
from contextlib import contextmanager # common tasks involving the with statement
from pathlib import Path  # Object-oriented filesystem paths
import random

# -------------------------------------------------------------------
# SparkSession Configuration Function
# -------------------------------------------------------------------
def get_spark(args):
    '''
    This function initializes and returns a configured SparkSession

    Inputs:
      args: Contains user-specified parameters such as:
          - fraction
          - n_executor
          - executor_mem
          - driver_mem
          - core
          - spark_event_log_dir
    
    Returns:
      spark: SparkSession (Configured SparkSession ready for distributed computation)
          
    '''
    spark = (SparkSession.builder.appName(f'RandomForest for fraction: {args.fraction} and n_executor: {args.n_executor}.')
    .config(
            "spark.hadoop.fs.s3a.aws.credentials.provider",
            "com.amazonaws.auth.DefaultAWSCredentialsProviderChain",
        )
    .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
    .config("spark.jars.packages", "org.apache.hadoop:hadoop-aws:3.3.1")
    .config('spark.executor.instances', args.n_executor)
    .config('spark.executor.memory', args.executor_mem)
    .config('spark.driver.memory', args.driver_mem)
    .config('spark.executor.cores', args.core)
    .config("spark.yarn.executor.memoryOverhead", "8g")
    .config("spark.yarn.driver.memoryOverhead", "6g")
    .config("spark.driver.maxResultSize", "3g")
    .config('spark.dynamicAllocation.enabled', 'false')
    .config('spark.speculation', 'true') #Detect slow tasks (“stragglers”) and re-run them elsewhere
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
    .config('spark.sql.shuffle.partitions', str((args.n_executor * args.core)* 4))
    .config("spark.sql.files.maxPartitionBytes", "268435456")   # 134217728 128 MB per partition "268435456" for 256
    .config("spark.sql.adaptive.enabled", "true") # coalesce or repartition automatically
    .config("spark.sql.adaptive.advisoryPartitionSizeInBytes", "134217728")  # 128MB
    .config("spark.eventLog.enabled", "true")
    .config("spark.eventLog.dir", args.spark_event_log_dir)
    .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark

# #spark local
# def get_spark(args):
#     # local
#     # spark = SparkSession.builder.appName("ParquetExample") \
#     #     .master("local[*]") \
#     #     .config("spark.executor.instances", str(args.n_executor)) \
#     #     .getOrCreate()

#     #docker
#     spark = SparkSession.builder \
#         .appName("app_name") \
#         .master("spark://spark-master:7077") \
#         .config('spark.executor.instances', args.n_executor)\
#         .config('spark.executor.memory', args.executor_mem)\
#         .config('spark.driver.memory', args.driver_mem)\
#         .config('spark.executor.cores', args.core)\
#         .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem") \
#         .config("spark.hadoop.fs.s3a.connection.timeout", "50000") \
#         .config("spark.hadoop.fs.s3a.threads.keepalivetime", "60000") \
#         .config("spark.hadoop.fs.s3a.multipart.purge.age", "30000000") \
#         .config("spark.hadoop.fs.s3a.connection.establish.timeout", "30000") \
#         .config("spark.eventLog.enabled", "true")\
#         .config("spark.eventLog.dir", args.spark_event_log_dir)\
#         .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")\
#         .config('spark.sql.shuffle.partitions', str((args.n_executor * args.core)* 4))\
#         .config("spark.sql.files.maxPartitionBytes", "268435456")\
#         .config("spark.sql.adaptive.enabled", "true") \
#         .config("spark.sql.adaptive.advisoryPartitionSizeInBytes", "134217728")\
#         .config("spark.eventLog.enabled","true")\
#         .config("spark.yarn.executor.memoryOverhead", "512m")\
#         .config("spark.yarn.driver.memoryOverhead", "512m")\
#         .getOrCreate()
#         # .config("spark.eventLog.dir","/opt/spark/spark-events")\
#         # .config('spark.sql.shuffle.partitions', str((args.n_executor * args.core)* 4))\
#         # .config("spark.hadoop.fs.s3a.aws.credentials.provider", "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider") \
#         # .config("spark.sql.files.maxPartitionBytes", "268435456")\
#         # .config("spark.sql.adaptive.enabled", "true") \
#         # .config("spark.sql.adaptive.advisoryPartitionSizeInBytes", "134217728")\
#     return spark

# -------------------------------------------------------------------
# Setup Logging Function
# -------------------------------------------------------------------
def setup_logger(log_dir, n_executor, fraction):
    '''
    This function configures the python logger. It creates the log file named based on number of 
    executors and fraction. INFO level messages, and all prints are saved in log file.

    Inputs:
       log_dir : str
           Directory where log file will be stored
       n_executor : int
           Number of Spark executors
       fraction : float
           Fraction value
    
     Returns:
       project_logger : logging.Logger
           Configured logger object ready for logging messages
    '''
    project_log_file = f"{log_dir}/project_logs_{n_executor}_executor_{fraction}_frac.log"
    project_logger = logging.getLogger("project_logger")
    project_logger.setLevel(logging.INFO)

    file_handler = logging.FileHandler(project_log_file, mode="w")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
    project_logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
    project_logger.addHandler(console_handler)
    project_logger.propagate = False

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
    return project_logger

# def load_sampled_parquet(spark, s3_path, fraction):
#     """
#     Loads a Parquet dataset from S3 and samples a fraction of files randomly.
#     """
#     df = spark.read.parquet(s3_path)
#     # Use Spark's sample() to take a fraction of rows (approximate)
#     sampled_df = df.sample(withReplacement=False, fraction=fraction/100, seed=42)
#     return sampled_df

# -------------------------------------------------------------------
# Load Sampled Parquet File
# -------------------------------------------------------------------
def load_sampled_parquet(spark, path, fraction):
    '''
    Loads subset (fraction) of parquet files randomly from the specified path into a spark dataframe.
    Inputs:
       spark : SparkSession
       path : str
            Path directory containing Parquet files
       fraction : float
           Fraction of total files to sample (as a percentage, e.g., 10 for 10%)
    
     Returns:
       sampled_df : DataFrame
           Spark DataFrame containing data from the randomly sampled Parquet files,
           with columns ['xyz', 'Intensity', 'Red', 'Green', 'Blue', 'Infrared', 'Classification']
    
    '''
    sc = spark.sparkContext
    hadoop_conf = sc._jsc.hadoopConfiguration()
    uri = sc._jvm.java.net.URI(path)
    fs = sc._jvm.org.apache.hadoop.fs.FileSystem.get(uri, hadoop_conf)
    file_path = sc._jvm.org.apache.hadoop.fs.Path(path)

    # List all Parquet files in the directory
    files = [str(f.getPath()) for f in fs.listStatus(file_path)
            if str(f.getPath()).endswith(".parquet")]

    total_files = len(files)
    print("Total Files: ", total_files)

    if total_files == 0:
        raise ValueError(f"No parquet files found under: {path}")
    
    # Compute the number of files to sample
    sample_count = int(total_files * fraction/100)
    sample_count = max(1, min(sample_count, total_files))
    print("Total Sample Files: ", sample_count)

    # Randomly select files with a fixed seed
    random.seed(42)
    selected = random.sample(files, sample_count)
    cols=['xyz', 'Intensity','Red','Green','Blue','Infrared','Classification']

    # Read sampled Parquet files into a DataFrame
    sampled_df=spark.read.parquet(*selected).select(*cols)

    return sampled_df

# -------------------------------------------------------------------
# SplitXYZ function for Preprocessing
# -------------------------------------------------------------------
class SplitXYZ(Transformer,DefaultParamsWritable, DefaultParamsReadable):
    '''
    This is a custom PySpark Transformer to splits a array column 'xyz'
    into three separate columns: 'X', 'Y', and 'Z'.

    Measures and prints the time taken for the transformation

    This class is inherits from "Transformer" so it can be used in PySpark ML pipelines.

    DefaultParamsWritable and DefaultParamsReadable allows to save and load this Transformer easily.

    Inputs:
      df : pyspark.sql.DataFrame
          Input DataFrame containing a column named 'xyz', which is expected
          to be an array length 3.
    
    Returns:
      df : pyspark.sql.DataFrame
          DataFrame with three additional columns: 'X', 'Y', 'Z'
    
    Example Usage:
      split_xyz = SplitXYZ()
      df_transformed = split_xyz.transform(df)
    '''

    def _transform(self, df):
        time1= time.perf_counter()
        df = df.withColumn("X", col("xyz").getItem(0)) \
                .withColumn("Y", col("xyz").getItem(1)) \
                .withColumn("Z", col("xyz").getItem(2))
        time2= time.perf_counter()
        print(f"SplitXYZ takes {time2-time1}")
        return df
# -------------------------------------------------------------------
# ReMapClasses function for Remapping Classificationfor
# -------------------------------------------------------------------
class ReMapClasses(Transformer,DefaultParamsWritable, DefaultParamsReadable):
    '''
    This is also a custom PySpark Transformer to remap values in the 'Classification' column
    into a new set of class labels. 
    
    
    Replaces original 'Classification' values with new mapped values:
    1 → 1 (Unclassified), 
    2 → 2 (Ground), 
    3/4/5 → 3 (Vegetation), 
    6 → 4 (Building), 
    9 → 5 (Water), 
    17 → 6 (Bridge), 
    64 → 7 (Permanent Structures), 
    65/66 → 8 (Filtered/Artifacts), 
    all others → 0 (None)
    
    Inputs:
      df : pyspark.sql.DataFrame
          Input DataFrame containing a column named 'Classification'
    
    Returns:
      df : pyspark.sql.DataFrame
          DataFrame with the 'Classification' column updated according to the mapping rules
    
    Example Usage:
      remap = ReMapClasses()
      df_transformed = remap.transform(df)
    '''
    def _transform(self, df):
        time1= time.perf_counter()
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
        time2= time.perf_counter()
        print(f"ReMapClasses takes {time2-time1}")
        return df

class NormalizeZ(Transformer,DefaultParamsWritable, DefaultParamsReadable):
    def _transform(self, df):
        time1= time.perf_counter() # start timer
        # with log_time("NORMALIZE Z"):
        min_z = df.agg(spark_min("Z").alias("minZ")).collect()[0]["minZ"]
        df = df.withColumn("NormZ", col("Z") - lit(min_z))
        time2= time.perf_counter() # end timer
        print(f"NormZ takes {time2-time1}")
        return df

class SpectralIndices(Transformer,DefaultParamsWritable, DefaultParamsReadable):
    '''
    A custom PySpark Transformer to calculates spectral indices (NDVI, Brightness) and
    adds them as new columns to the DataFrame.

    Only relevent columns are selected and returned from the function.

    Measures and prints the time taken for the transformation

    Key Features:
    - Inherits from Transformer for use in PySpark ML pipelines
    - Supports saving and loading using DefaultParamsWritable and DefaultParamsReadable
    - Uses a safe division function to avoid division by zero
    - Measures and prints the time taken for the transformation
    - Selects only relevant columns for downstream processing


    Inputs:
    df : pyspark.sql.DataFrame
        Input DataFrame containing spectral bands and coordinates

    Returns:
    df : pyspark.sql.DataFrame
        DataFrame with new spectral indices columns and selected original columns

    Example Usage:
    spectral = SpectralIndices()
    df_transformed = spectral.transform(df)
    '''

    def _transform(self, df):
        time1= time.perf_counter()

        # Define safe division function to avoid division by zero
        def safe_div(n, d):
            return float(n) / float(d) if d and d != 0 else 0.0
        safe_div_udf = udf(safe_div, DoubleType())

        # Compute NDVI and Brightness columns
        df = (
            df.withColumn("NDVI", safe_div_udf(col("Infrared") - col("Red"), col("Infrared") + col("Red")))
                .withColumn("Brightness", (col("Red") + col("Green") + col("Blue")) / 3)
        )
        # Keep only relevant columns
        keep_cols = [
            "X", "Y", "Z", "Red", "Green", "Blue", "Infrared",
            "NDVI", "Brightness", "Intensity", "Classification"
        ] #"NormZ",
        time2= time.perf_counter()
        print(f"SpectralIndices takes {time2-time1}")
        return df.select([c for c in keep_cols if c in df.columns])

# =========================================
# MAIN FUNCTION
# =========================================
def main(args): 
    # Initialize and configure the Spark session based on the command-line arguments.
    spark=get_spark(args) 
    # Create a custom project-level logger that records runtime information such as logs directory,
    project_logger=setup_logger(args.log_dir, args.n_executor, args.fraction)
    # Initialize Spark Measure's TaskMetrics to collect task-level performance metrics
    taskmetrics = TaskMetrics(spark) 
    # Initialize Spark Measure's StageMetrics to collect stage-level performance metrics
    stagemetrices = StageMetrics(spark) 

    @contextmanager
    def log_time(task_name: str):
        '''
        Measures and logs the execution time of a code block.

        Inputs:
           task_name : str
               A descriptive name used in log message.
        
        Usage:
           with log_time("Data processing"):
                # code block to measure
        
        How it works:
           1. Records the start time when entering the 'with' block.
           2. Executes the code inside the block at 'yield'.
           3. Records the end time when exiting the block.
           4. Logs the elapsed time using project_logger.
        '''
        start = time.perf_counter()
        try:
            yield
        finally:
            end = time.perf_counter()
            project_logger.info(f"{task_name} completed in {end - start:.3f} seconds")

    print("\n==============< Program Parameters >=============== ")
    print("- Fraction of Data= {}".format(args.fraction))
    print("- Executor Memory= {}".format(args.executor_mem))
    print("- Driver Memory= {}".format(args.driver_mem))
    print("- Number of Executor= {}".format(args.n_executor))
    print("- Number of cores= {}".format(args.core))
    print("================================================= ")

    # =========================================
    # WORKFLOW BEGIN
    # =========================================
    taskmetrics.begin()
    stagemetrices.begin()
    with log_time("ENTIRE WORKFLOW"):
        # --------------------------------
        # 1. LOAD DATA
        # --------------------------------
        with log_time("READING FILE"):
            project_logger.info("Loading training data")
            train_psdf = load_sampled_parquet(spark,args.s3_train_parquet, args.fraction)
            project_logger.info("Loading test data")
            test_psdf = load_sampled_parquet(spark,args.s3_test_parquet, args.fraction)
            project_logger.info("Loading val data")
            val_psdf = load_sampled_parquet(spark,args.s3_val_parquet, args.fraction)
        
        # ------------------------------------
        # 2. FEATURE ENGINEERING AND TRANSFORMATION PIPELINE
        # ------------------------------------
        feature_cols = ['X','Y','Z','Red','Green','Blue','Infrared',
                        'NDVI','Brightness','Intensity']

        assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

        data_preprocess_pipeline = Pipeline(stages=[
            SplitXYZ(),
            ReMapClasses(),
            # NormalizeZ(),
            SpectralIndices(),
            assembler
        ])

        # project_logger.info("Applying feature engineering pipeline...")
        with log_time("FITTING AND APPLYING FEATURE TRANSFORMATION PIPELINE"):
            preprocess_pipeline = data_preprocess_pipeline.fit(train_psdf)
            train_feat_df = preprocess_pipeline.transform(train_psdf)
            test_feat_df = preprocess_pipeline.transform(test_psdf)
            # val_feat_df = preprocess_pipeline.transform(val_psdf)


        with log_time("SAVED PREPROCESS PIPELINE IN S3"):
            # pipeline_save_path = f'{args.preprocessed_pipeline_dir}/preprocess_pipeline/{args.n_executor}_exec_{(args.fraction)}_frac'
            pipeline_save_path = f'{args.preprocessed_pipeline_dir}/{args.n_executor}_exec_{(args.fraction)}_frac'
            preprocess_pipeline.write().overwrite().save(pipeline_save_path)

        project_logger.info("Feature engineering completed successfully!")

        # -----------------------------------------
        # 4. HYPERPARAMETER TUNING (RANDOM FOREST) / CROSS-VALIDATION BASED MODEL
        # -----------------------------------------
        if args.modelling_type== "tune_param_rf":
            project_logger.info("Hyperparameter tuning started!")
            val_feat_df = preprocess_pipeline.transform(val_psdf)

            rf = RandomForestClassifier(labelCol="Classification", featuresCol="features")
            paramGrid = (ParamGridBuilder()
                .addGrid(rf.numTrees, [10, 20, 30])
                .addGrid(rf.maxDepth, [5,10])
                .build())

            evaluator = MulticlassClassificationEvaluator(
                labelCol="Classification",
                predictionCol="prediction",
                metricName="accuracy"
            )

            cv = CrossValidator(
                estimator=rf,
                estimatorParamMaps=paramGrid,
                evaluator=evaluator,
                numFolds=2,
            )

            with log_time("TRAIN RANDOM FOREST + CROSS VALIDATION"):
                cvModel = cv.fit(train_feat_df)

            val_pred_df = cvModel.transform(val_feat_df)
            val_accuracy = evaluator.evaluate(val_pred_df)

            train_pred_df = cvModel.transform(train_feat_df)
            train_accuracy = evaluator.evaluate(train_pred_df)

            test_pred_df = cvModel.transform(test_feat_df)
            test_accuracy = evaluator.evaluate(test_pred_df)

            bestModel = cvModel.bestModel

            print("=========== CV RF MODEL RESULTS ===========")
            print(f"Validation Accuracy: {val_accuracy:.4f}")
            print(f"Train Accuracy: {train_accuracy:.4f}")
            print(f"Test Accuracy: {test_accuracy:.4f}")

            print(f"Best numTrees: {bestModel.getNumTrees}")
            print(f"Best maxDepth: {bestModel.getOrDefault('maxDepth')}")
            print("\nFeature Importances:")
            for name, score in zip(feature_cols, bestModel.featureImportances):
                print(f"{name}: {score:.4f}")
            print("==========================================")
            project_logger.info("Hyperparameter tuning completed successfully!")

            # Save the Model
            with log_time("SAVE MODEL"):
                model_save_path = f'{args.model_dir}/cv_model/{args.n_executor}_exec_{(args.fraction)}_frac'
                bestModel.write().overwrite().save(model_save_path)

        # ------------------------------------
        # 5. RANDOM FOREST MODEL TRAINING AND VALIDATION
        # ------------------------------------
        if args.modelling_type== "default_param_rf":
            project_logger.info("RF model training and evaluation started!")
            evaluator = MulticlassClassificationEvaluator(
                labelCol="Classification",
                predictionCol="prediction",
                metricName="accuracy"
            )
            with log_time("RANDOM FOREST MODEL FITTING"):
                rf_model = RandomForestClassifier(labelCol="Classification", featuresCol="features", numTrees=30, maxDepth=10)
                rf_trained=rf_model.fit(train_feat_df)

            with log_time("RANDOM FOREST MODEL EVALUATION"):
                train_pred_df = rf_trained.transform(train_feat_df)
                test_pred_df = rf_trained.transform(test_feat_df)
                # val_pred_df = rf_trained.transform(val_feat_df)
            
                train_accuracy = evaluator.evaluate(train_pred_df)
                test_accuracy = evaluator.evaluate(test_pred_df)
                # val_accuracy = evaluator.evaluate(val_pred_df)
                
                print("=========== RF MODEL EVALUATION RESULTS ===========")
                print(f"Train Accuracy: {train_accuracy:.4f}")
                print(f"Test Accuracy: {test_accuracy:.4f}")
                # print(f"Val Accuracy: {val_accuracy:.4f}")

                print("\nFeature Importances:")
                for name, score in zip(feature_cols, rf_trained.featureImportances):
                    print(f"{name}: {score:.4f}")
                print("==========================================")
                
            project_logger.info("RF model training and evaluation completed successfully!")

            # Save the Model
            with log_time("SAVE MODEL"):
                model_save_path = f'{args.model_dir}/{args.n_executor}_exec_{(args.fraction)}_frac'
                rf_trained.write().overwrite().save(model_save_path)

    taskmetrics.end()
    stagemetrices.end()
    print("\n============< Entire Workflow TaskMetrics >============\n")
    taskmetrics.print_report()
    print("\n============< Entire Workflow StageMetrics >============\n")
    stagemetrices.print_report()
    spark.stop()

# =========================================
# ENTRY POINT
# =========================================
if __name__ == "__main__":
    # ------------------------------
    # CONFIGURATION (Default Values)
    # ------------------------------
    default_executor_mem = "8g" # Default memory allocated per Spark executor
    default_driver_mem = "6g" # Default memory allocated for the Spark driver
    default_fraction=10 # Default fraction for file sampling
    default_n_executor=24 # Default number of Spark executors
    default_core=2 # Default number of cores per executor
    default_modelling_type="default_param_rf" # Model type: default RF or hyperparameter-tuned RF, choices=["tune_param_rf", "default_param_rf"]
    default_model_save_path="s3://ubs-homes/erasmus/rabina/models" # Default path for saving trained model
    default_preprocess_pipeline_save_path="s3://ubs-homes/erasmus/rabina/models" # Default path for saving preprocessed pipeline that is fitted in training data

    # ------------------------------
    # POSSIBLE OPTION TO PASS ARGUMENTS from CLI
    # ------------------------------
    parser = argparse.ArgumentParser(description="Spark feature engineering + training pipeline")
    
    # parser.add_argument("--s3_train_parquet", type=str, default="s3a://ubs-datasets/FRACTAL/data/train/TRAIN-0436_6399-002955257.parquet")
    # parser.add_argument("--s3_test_parquet", type=str, default="s3a://ubs-datasets/FRACTAL/data/test/TEST-0436_6384-002325248.parquet")
    # parser.add_argument("--s3_val_parquet", type=str, default="s3a://ubs-datasets/FRACTAL/data/val/VAL-0436_6406-003134108.parquet")

    parser.add_argument("--s3_train_parquet", type=str, default="s3a://ubs-datasets/FRACTAL/data/train/")
    parser.add_argument("--s3_test_parquet", type=str, default="s3a://ubs-datasets/FRACTAL/data/test/")
    parser.add_argument("--s3_val_parquet", type=str, default="s3a://ubs-datasets/FRACTAL/data/val/")

    #local
    # parser.add_argument("--s3_train_parquet", type=str, default="data/s3/train/")
    # parser.add_argument("--s3_test_parquet", type=str, default="data/s3/test/")
    # parser.add_argument("--s3_val_parquet", type=str, default="data/s3/val/")

    # Output directories (for logs, models, pipelines, and Spark event logs)
    parser.add_argument("--log_dir", type=str, default="logs")
    parser.add_argument("--model_dir", type=str, default=default_model_save_path)
    parser.add_argument("--preprocessed_pipeline_dir", type=str, default=default_preprocess_pipeline_save_path)
    parser.add_argument("--spark_event_log_dir", type=str, default="event_logs")

    #local
    # parser.add_argument("--log_dir", type=str, default="/opt/spark/spark-events/logs")
    # parser.add_argument("--model_dir", type=str, default="/opt/spark/spark-events/models")
    # parser.add_argument("--preprocessed_pipeline_dir", type=str, default="/opt/spark/spark-events/preprocessed")
    # parser.add_argument("--spark_event_log_dir", type=str, default="/opt/spark/spark-events")

    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    if not default_model_save_path.startswith("s3"):
        model_dir = Path("models")
        model_dir.mkdir(exist_ok=True)

    if not default_model_save_path.startswith("s3"):
        preprocess_dir = Path("preprocessed")
        preprocess_dir.mkdir(exist_ok=True)

    event_log_dir = Path("event_logs")
    event_log_dir.mkdir(exist_ok=True)

    # Spark config parameters
    parser.add_argument("--executor-mem",type=str, default=default_executor_mem)
    parser.add_argument("--driver-mem", type=str, default=default_driver_mem)
    parser.add_argument("--core", type=int, default=default_core)
    parser.add_argument("--n_executor", type=int,default=default_n_executor, help="number of executors")

    # Modelling type and fraction of data for experiment
    parser.add_argument("--fraction", type=float, default=default_fraction)
    parser.add_argument("--modelling_type", type=str, choices=["tune_param_rf", "default_param_rf"], default=default_modelling_type)

    # Parse all arguments passed via CLI
    args, _ = parser.parse_known_args()

    # Run main feature engineering + training pipeline
    main(args)
