'''
Authors: Rabina Twayana, Sahar Mohamed, Dastan Nurbukey
File: spark_ml_pipeline.py
Project: Lidar Point Land Cover Classification Based on Machine Learning and Distributed Spark Framework 
Last Updated: 2025-11-15
'''

# =========================================
# SPARK PIPELINE: FEATURE ENGINEERING + MODEL TRAINING + MODEL EVALUATION + MODEL SAVING
# =========================================
'''
For experiment: Run following command in cluster terminal
Format: spark-submit --master yarn --packages ch.cern.sparkmeasure:spark-measure_2.12:0.27 --deploy-mode <cluster|client> <SCRIPT.py> --fraction <FRACTION> --n_executor <NUM_EXECUTORS>--core <EXECUTOR_CORES>  --executor_mem <EXECUTOR_MEM> --driver_mem <DRIVER_MEM> -- modelling_type <MODELLING_TYPE>
Example Usage: spark-submit --master yarn --packages ch.cern.sparkmeasure:spark-measure_2.12:0.27 --deploy-mode cluster RF_pipeline.py --fraction 10 --n_executor 8 --core 2 --executor_mem 8 --driver_mem 6 -- modelling_type default_param_rf
Notes: 
    - deploy-mode: 
        cluster:
            - Driver runs inside the cluster
            - More stable for long-running or large-scale jobs
            - No dependency on local machine performance
            - Recommended for production, heavy workloads, and automated jobs

        client:
            - Driver runs on the machine where spark-submit is executed
            - Can cause lag or failure if local machine has limited resources
            - Suitable for development, debugging, and interactive sessions
            - Driver must stay connected; job fails if local machine disconnects

Export models:
    ML Workflow followed: Feature Engineering > Vector Assembler > Model Training (hypertuned/fixed param) > Model Evaluation > Export Model
    We separate the preprocess and model training pipeline separately to ensure the modularity and also to track the processing time of each part separately.
    Preprocess pipeline and Rf Model was saved separately in preprocess and model directory respectively. 
    Link: https://eu-west-1.console.aws.amazon.com/s3/buckets/ubs-homes?region=eu-west-1&prefix=erasmus/rabina/&showversions=false 

Output Log File: 
    e8_f1.log # For 8 executors and 1 % data based on RF model
    e24_f1_cv.log # For 24 executors and 1 % data based on Cross Validation (CV) RF model
'''

# -------------------------------------------------------------------
# Package/Library Imports:
# The following imports are used to set up a PySpark ML workflow,
# performance monitoring, and argument parsing, logging, and file/path handling.
# -------------------------------------------------------------------

# PySpark SQL related classes and functions import
from pyspark.sql import SparkSession  # the entry point to programming Spark with the Dataset and DataFrame API
from pyspark.sql.functions import col, when, lit, min as spark_min, udf  # sql dataframe functions used for column ops and UDFs
from pyspark.sql.types import DoubleType  # Double data type for DataFrame columns

# PySpark MLlib-based classes import
from pyspark.ml import Transformer, Pipeline  # Base Transformer and Pipeline for ML workflows
from pyspark.ml.feature import VectorAssembler  # Combines multiple columns into a single vector column
from pyspark.ml.classification import RandomForestClassifier  # Random Forest classifier
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder  # For hyperparameter tuning and cross-validation
from pyspark.ml.evaluation import MulticlassClassificationEvaluator  # Evaluates multi-class classification models
from pyspark.ml.util import DefaultParamsWritable, DefaultParamsReadable  # To make custom Transformers or Estimators serializable and loadable


# Package for spark perfotmance monitoring
from sparkmeasure import TaskMetrics,StageMetrics  # To collect Spark task and stage metrics

# Python libraries
import argparse  # To parse command line arguments
import logging  # For logging prints and messaged during script running
import sys  # Access system-specific info and functions
import time  # To track time and measurement
from contextlib import contextmanager  # common tasks involving the with statement
from pathlib import Path  # Object-oriented filesystem paths
import random  # For deterministic file sampling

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
    spark = (SparkSession.builder.appName(f'RandomForest for fraction: {args.fraction} and n_executor: {args.n_executor}.')  # Sets the Spark application name shown in the Spark UI, YARN, and logs
    .config(
            "spark.hadoop.fs.s3a.aws.credentials.provider",
            "com.amazonaws.auth.DefaultAWSCredentialsProviderChain",
        )  # Uses AWS's DefaultAWSCredentialsProviderChain to automatically resolve credentials
    .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")  # Enables the S3A filesystem implementation and access S3
    .config("spark.jars.packages", "org.apache.hadoop:hadoop-aws:3.3.1")  # Provides the Hadoop AWS package required for S3A access
    .config('spark.executor.instances', args.n_executor)  # Configure the number of executor instances for parallel processing
    .config('spark.executor.memory', args.executor_mem)  # Configures memory allocation for each executor
    .config('spark.driver.memory', args.driver_mem)  # Allocates memory for the Spark driver
    .config('spark.executor.cores', args.core)  # Sets the number of CPU cores available per executor
    .config("spark.yarn.executor.memoryOverhead", "8g")  # Additional off-heap memory allocated to executors to supports large native memory operations
    .config("spark.yarn.driver.memoryOverhead", "6g")  # Additional off-heap memory allocated to drivers to supports large native memory operations
    .config("spark.driver.maxResultSize", "2g")  # To control the maximum size of results returned to the driver
    .config('spark.dynamicAllocation.enabled', 'false')  # Disables dynamic allocation and enforces a fixed number of executors
    .config('spark.speculation', 'true')  # Detect slow tasks (“stragglers”) and re-run them elsewhere
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")  # Default is Java serializer, Switches to Kryo serializer which is faster and more efficient than Java serialization.
    .config('spark.sql.shuffle.partitions', str((args.n_executor * args.core)* 4))  # Configure number of shuffle partitions for operations like joins and aggregations, default= 200, best practice: https://d197for5662m48.cloudfront.net/documents/publicationstatus/232726/preprint_pdf/93ddd8967b1e53f2911fb9ed42d1e74b.pdf
    .config("spark.sql.files.maxPartitionBytes", "268435456")   # set maximim 256 MB per partition while reading files
    .config("spark.sql.adaptive.enabled", "true")  # coalesce or repartition automatically at run time
    .config("spark.sql.adaptive.advisoryPartitionSizeInBytes", "134217728")  # automatically combine small partitions or splits oversized ones and suggest 128MB
    .config("spark.eventLog.enabled", "true")  # Enables event logging for Spark History Server
    .config("spark.eventLog.dir", args.spark_event_log_dir)  # Directory where Spark stores event logs used for debugging and performance analysis
    .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")  # Reduce noisy logs to WARN level
    return spark  # Return the configured SparkSession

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
    project_log_file = f"{log_dir}/project_logs_{n_executor}_executor_{fraction}_frac.log"  # Construct filename for project-level log
    project_logger = logging.getLogger("project_logger")  # Create or get a named logger
    project_logger.setLevel(logging.INFO)  # Set log level to INFO for this logger

    file_handler = logging.FileHandler(project_log_file, mode="w")  # File handler to write log messages to file, overwrite each run
    file_handler.setLevel(logging.INFO)  # File handler logs INFO level and above
    file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))  # Set format for log entries
    project_logger.addHandler(file_handler)  # Attach file handler to the logger

    console_handler = logging.StreamHandler()  # Handler to stream logs to stdout/stderr
    console_handler.setLevel(logging.INFO)  # Console handler level
    console_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))  # Console format
    project_logger.addHandler(console_handler)  # Attach console handler to the logger
    project_logger.propagate = False  # Prevent log messages from propagating to root logger (avoid duplicates)

    class StreamToLogger(object):
        def __init__(self, logger, level):
            self.logger = logger  # store logger reference
            self.level = level  # store numeric logging level

        def write(self, message):
            if message.strip():
                self.logger.log(self.level, message.strip())  # Redirect writes to logger at given level

        def flush(self):
            pass  # No-op flush to satisfy file-like API

    sys.stdout = StreamToLogger(project_logger, logging.INFO)  # Redirect standard output to logger
    sys.stderr = StreamToLogger(project_logger, logging.ERROR)  # Redirect standard error to logger
    return project_logger  # Return configured logger instance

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
    sc = spark.sparkContext  # Get the SparkContext from SparkSession
    hadoop_conf = sc._jsc.hadoopConfiguration()  # Obtain Hadoop configuration via the Java gateway
    uri = sc._jvm.java.net.URI(path)  # Create a Java URI object for the given path
    fs = sc._jvm.org.apache.hadoop.fs.FileSystem.get(uri, hadoop_conf)  # Get the Hadoop FileSystem for that URI
    file_path = sc._jvm.org.apache.hadoop.fs.Path(path)  # Create a Hadoop Path object for listing

    # List all Parquet files in the directory
    files = [str(f.getPath()) for f in fs.listStatus(file_path)
            if str(f.getPath()).endswith(".parquet")]  # Filter only parquet files

    total_files = len(files)  # Count the total number of parquet files
    print("Total Files: ", total_files)  # Print count for debug / logging

    if total_files == 0:
        raise ValueError(f"No parquet files found under: {path}")  # Fail early if no data available
    
    # Compute the number of files to sample
    sample_count = int(total_files * fraction/100)  # Fraction is treated as percent (e.g., 10 -> 10%)
    sample_count = max(1, min(sample_count, total_files))  # Ensure at least 1 and at most total_files
    print("Total Sample Files: ", sample_count)  # Debug print of selected sample count

    # Randomly select files with a fixed seed
    random.seed(42)  # Set deterministic seed for reproducibility
    selected = random.sample(files, sample_count)  # Randomly sample file paths
    cols=['xyz', 'Intensity','Red','Green','Blue','Infrared','Classification']  # Columns to read/retain

    # Read sampled Parquet files into a DataFrame
    sampled_df=spark.read.parquet(*selected).select(*cols)  # Read and select only the required columns

    return sampled_df  # Return the sampled DataFrame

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
        time1= time.perf_counter()  # Start timing the transform
        df = df.withColumn("X", col("xyz").getItem(0)) \
                .withColumn("Y", col("xyz").getItem(1)) \
                .withColumn("Z", col("xyz").getItem(2))  # Extract X,Y,Z elements from the 'xyz' array into new columns
        time2= time.perf_counter()  # End timing
        print(f"SplitXYZ takes {time2-time1}")  # Print duration for monitoring
        return df  # Return transformed DataFrame with new columns
# -------------------------------------------------------------------
# ReMapClasses function for Remapping Classificationfor
# -------------------------------------------------------------------
class ReMapClasses(Transformer,DefaultParamsWritable, DefaultParamsReadable):
    '''
    This is also a custom PySpark Transformer to remap values in the 'Classification' column
    into a new set of class labels. 
    
    Source: https://arxiv.org/abs/2405.04634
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
        time1= time.perf_counter()  # Start timing remapping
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
        )  # Apply mapping logic using chained when conditions
        time2= time.perf_counter()  # End timing
        print(f"ReMapClasses takes {time2-time1}")  # Print elapsed time
        return df  # Return DataFrame with remapped Classification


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
        time1= time.perf_counter()  # Start time measurement for indices computation

        # Define safe division function to avoid division by zero
        def safe_div(n, d):
            return float(n) / float(d) if d and d != 0 else 0.0  # Return 0.0 on division by zero scenarios
        safe_div_udf = udf(safe_div, DoubleType())  # Wrap python function as a Spark UDF returning Double

        # Compute NDVI and Brightness columns
        df = (
            df.withColumn("NDVI", safe_div_udf(col("Infrared") - col("Red"), col("Infrared") + col("Red")))
                .withColumn("Brightness", (col("Red") + col("Green") + col("Blue")) / 3)
        )  # Add NDVI and Brightness using UDF and simple arithmetic
        # Keep only relevant columns
        keep_cols = [
            "X", "Y", "Z", "Red", "Green", "Blue", "Infrared",
            "NDVI", "Brightness", "Intensity", "Classification"
        ] #"NormZ",
        time2= time.perf_counter()  # End time measurement
        print(f"SpectralIndices takes {time2-time1}")  # Print how long this transformer took
        return df.select([c for c in keep_cols if c in df.columns])  # Select and return only available keep_cols

# =========================================
# MAIN FUNCTION
# =========================================
def main(args): 
    # Initialize and configure the Spark session based on the command-line arguments.
    spark=get_spark(args)  # Create SparkSession using provided CLI args
    # Create a custom project-level logger that records runtime information such as logs directory,
    project_logger=setup_logger(args.log_dir, args.n_executor, args.fraction)  # Setup project logger
    # Initialize Spark Measure's TaskMetrics to collect task-level performance metrics
    taskmetrics = TaskMetrics(spark)  # Instantiate TaskMetrics to begin collecting task metrics
    # Initialize Spark Measure's StageMetrics to collect stage-level performance metrics
    stagemetrices = StageMetrics(spark)  # Instantiate StageMetrics for stage-level metrics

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
        start = time.perf_counter()  # Record start time for the timed block
        try:
            yield  # Execute the wrapped code block
        finally:
            end = time.perf_counter()  # Record end time regardless of exceptions
            project_logger.info(f"{task_name} completed in {end - start:.3f} seconds")  # Log elapsed time

    print("\n==============< Program Parameters >=============== ")  # Print header for params
    print("- Fraction of Data= {}".format(args.fraction))  # Print fraction argument value
    print("- Executor Memory= {}".format(args.executor_mem))  # Print executor memory setting
    print("- Driver Memory= {}".format(args.driver_mem))  # Print driver memory setting
    print("- Number of Executor= {}".format(args.n_executor))  # Print number of executors
    print("- Number of cores= {}".format(args.core))  # Print number of cores per executor
    print("================================================= ")  # End of the parameters block

    # =========================================
    # WORKFLOW BEGIN
    # =========================================
    taskmetrics.begin()  # Start collecting task-level metrics
    stagemetrices.begin()  # Start collecting stage-level metrics
    with log_time("ENTIRE WORKFLOW"):
        # --------------------------------
        # 1. LOAD DATA
        # --------------------------------
        # Load the training, test and validation dataset from S3.
        # Alse execution duration is measured using custom log_time function
        with log_time("READING FILE"):
            project_logger.info("Loading training data")  # Log that training data loading begins
            train_psdf = load_sampled_parquet(spark,args.s3_train_parquet, args.fraction)  # Load sampled training parquet files
            project_logger.info("Loading test data")  # Log that test data loading begins
            test_psdf = load_sampled_parquet(spark,args.s3_test_parquet, args.fraction)  # Load sampled test parquet files
            project_logger.info("Loading val data")  # Log that validation data loading begins
            val_psdf = load_sampled_parquet(spark,args.s3_val_parquet, args.fraction)  # Load sampled validation parquet files
        
        # ------------------------------------
        # 2. FEATURE ENGINEERING AND TRANSFORMATION PIPELINE
        # ------------------------------------
        # Selected features list
        feature_cols = ['X','Y','Z','Red','Green','Blue','Infrared',
                        'NDVI','Brightness','Intensity']  # List of feature column names to assemble

        assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")  # Create a VectorAssembler to build the features vector

        """
        In this step, data preprocessing pipeline is constructed to prepare input features for model training. 
        This pipeline applies a sequence of transformations to convert raw parquet data into standardized model-ready vectors.
        """
        data_preprocess_pipeline = Pipeline(stages=[
            SplitXYZ(), # Splits the composite feature array into X, Y, Z bands
            ReMapClasses(), # Remaps class labels to the target labels
            SpectralIndices(), # Computes additional spectral features
            assembler # Assembles all feature columns into a single vector column.
        ])  # Build the preprocessing pipeline using custom transformers and the assembler

        '''
        This pipeline is fitted using the training set and applied to test and val set. 
        This ensures consistent and reproducible preprocessing during inference.
        '''
        with log_time("FITTING AND APPLYING FEATURE TRANSFORMATION PIPELINE"):
            preprocess_pipeline = data_preprocess_pipeline.fit(train_psdf)  # Fit pipeline on training data to capture any fitted params
            train_feat_df = preprocess_pipeline.transform(train_psdf)  # Transform training dataset into feature vectors
            test_feat_df = preprocess_pipeline.transform(test_psdf)  # Transform test dataset using same fitted pipeline

        # Save the fitted preprocess pipeline in S3 storage
        with log_time("SAVED PREPROCESS PIPELINE IN S3"):
            pipeline_save_path = f'{args.preprocessed_pipeline_dir}/{args.n_executor}_exec_{(args.fraction)}_frac'  # Construct S3 path for saved pipeline
            preprocess_pipeline.write().overwrite().save(pipeline_save_path)  # Persist the fitted pipeline to S3/local path

        project_logger.info("Feature engineering completed successfully!")  # Log feature engineering completion

        # -----------------------------------------
        # 3.1 HYPERPARAMETER TUNING (RANDOM FOREST) / CROSS-VALIDATION BASED MODEL
        # -----------------------------------------
        """
        Performs hyperparameter tuning for the Random Forest classifier when
        `modelling_type` args is set to `tune_param_rf`. This workflow evaluates multiple
        model configurations using cross-validation and selects the best-performing
        model based on validation accuracy and Save the best-performing model to S3.
        """

        if args.modelling_type== "tune_param_rf":
            project_logger.info("Hyperparameter tuning started!")  # Log start of tuning workflow
            # Preprocess the validation dataset using the preprocessing pipeline
            val_feat_df = preprocess_pipeline.transform(val_psdf)  # Transform validation data for evaluation
            # Initialize a RandomForestClassifier with default settings.
            rf = RandomForestClassifier(labelCol="Classification", featuresCol="features")  # Create RF estimator
            #  Define a hyperparameter grid exploring different values of numTresss and Depth
            paramGrid = (ParamGridBuilder()
                .addGrid(rf.numTrees, [10, 20, 30])
                .addGrid(rf.maxDepth, [5,10])
                .build())  # Build grid of hyperparameters to search over
            # Configure a Multiclass ClassificationEvaluator with accuracy as the metric.
            evaluator = MulticlassClassificationEvaluator(
                labelCol="Classification",
                predictionCol="prediction",
                metricName="accuracy"
            )  # Define evaluator to score models by accuracy
            # Run K-fold cross-validation (K=2) to search for the best combination of hyperparameters
            cv = CrossValidator(
                estimator=rf,
                estimatorParamMaps=paramGrid,
                evaluator=evaluator,
                numFolds=2,
            )  # Configure CrossValidator for hyperparameter search
            # Measure training time using the `log_time` context manager
            with log_time("TRAIN RANDOM FOREST + CROSS VALIDATION"):
                cvModel = cv.fit(train_feat_df)  # Fit cross-validated model on training features

            # Evaluate the tuned model on training, validation, and test datasets.
            val_pred_df = cvModel.transform(val_feat_df)  # Predict on validation set
            val_accuracy = evaluator.evaluate(val_pred_df)  # Compute validation accuracy

            train_pred_df = cvModel.transform(train_feat_df)  # Predict on training set
            train_accuracy = evaluator.evaluate(train_pred_df)  # Compute train accuracy

            test_pred_df = cvModel.transform(test_feat_df)  # Predict on test set
            test_accuracy = evaluator.evaluate(test_pred_df)  # Compute test accuracy

            # Get the bestmodel from the CV iteration
            bestModel = cvModel.bestModel  # Extract best model from cross-validation

            print("=========== CV RF MODEL RESULTS ===========")  # Print header for CV results
            print(f"Validation Accuracy: {val_accuracy:.4f}")  # Print validation accuracy
            print(f"Train Accuracy: {train_accuracy:.4f}")  # Print training accuracy
            print(f"Test Accuracy: {test_accuracy:.4f}")  # Print testing accuracy

            print(f"Best numTrees: {bestModel.getNumTrees}")  # Print number of trees in best RF model (callable property)
            print(f"Best maxDepth: {bestModel.getOrDefault('maxDepth')}")  # Print max depth from best model
            print("\nFeature Importances:")  # Print feature importance header
            for name, score in zip(feature_cols, bestModel.featureImportances):
                print(f"{name}: {score:.4f}")  # Print each feature's importance score
            print("==========================================")  # End CV results block
            project_logger.info("Hyperparameter tuning completed successfully!")  # Log tuning completion

            # Save the Model in S3 
            with log_time("SAVE MODEL"):
                model_save_path = f'{args.model_dir}/cv_model/{args.n_executor}_exec_{(args.fraction)}_frac'  # Path to save CV best model
                bestModel.write().overwrite().save(model_save_path)  # Persist bestModel to S3/local path

        # ------------------------------------
        # 3.2 RANDOM FOREST MODEL TRAINING AND VALIDATION
        # ------------------------------------
        """
        The hyperparameter was tuned and obtain the optimal parameter, numTrees= 30 and maxDepth=15. 
        This part trains and evaluates a Random Forest classifier using predefined/tuned hyperparameters when `modelling_type` is set to `default_param_rf`. 
        """
        if args.modelling_type== "default_param_rf":
            project_logger.info("RF model training and evaluation started!")  # Log start of RF training
            evaluator = MulticlassClassificationEvaluator(
                labelCol="Classification",
                predictionCol="prediction",
                metricName="accuracy"
            )  # Re-create evaluator for accuracy metric
            with log_time("RANDOM FOREST MODEL FITTING"):
                rf_model = RandomForestClassifier(labelCol="Classification", featuresCol="features", numTrees=30, maxDepth=10)  # Define RF with chosen hyperparams
                rf_trained=rf_model.fit(train_feat_df)  # Fit RF model on training feature DataFrame

            with log_time("RANDOM FOREST MODEL EVALUATION"):
                train_pred_df = rf_trained.transform(train_feat_df)  # Predict on training set with trained RF
                test_pred_df = rf_trained.transform(test_feat_df)  # Predict on test set with trained RF
            
                train_accuracy = evaluator.evaluate(train_pred_df)  # Compute train accuracy using evaluator
                test_accuracy = evaluator.evaluate(test_pred_df)  # Compute test accuracy using evaluator
                
                print("=========== RF MODEL EVALUATION RESULTS ===========")  # Print header for RF evaluation
                print(f"Train Accuracy: {train_accuracy:.4f}")  # Print training accuracy
                print(f"Test Accuracy: {test_accuracy:.4f}")  # Print testing accuracy

                print("\nFeature Importances:")  # Print header for feature importances
                for name, score in zip(feature_cols, rf_trained.featureImportances):
                    print(f"{name}: {score:.4f}")  # Print each feature importance
                print("==========================================")  # End RF evaluation block
                
            project_logger.info("RF model training and evaluation completed successfully!")  # Log RF training/eval completion

            # Save the Model
            with log_time("SAVE MODEL"):
                model_save_path = f'{args.model_dir}/{args.n_executor}_exec_{(args.fraction)}_frac'  # Path to save trained RF model
                rf_trained.write().overwrite().save(model_save_path)  # Persist RF model to S3/local path

    taskmetrics.end()  # Stop task-level metrics collection
    stagemetrices.end()  # Stop stage-level metrics collection
    print("\n============< Entire Workflow TaskMetrics >============\n")  # Print separator for metrics
    taskmetrics.print_report()  # Print the collected task metrics report
    print("\n============< Entire Workflow StageMetrics >============\n")  # Print separator for stage metrics
    stagemetrices.print_report()  # Print the collected stage metrics report
    spark.stop()  # Gracefully stop the SparkSession to release resources

# =========================================
# ENTRY POINT
# =========================================
if __name__ == "__main__":
    # ------------------------------
    # CONFIGURATION (Default Values)
    # ------------------------------
    default_executor_mem = "8g"  # Default memory allocated per Spark executor
    default_driver_mem = "6g"  # Default memory allocated for the Spark driver
    default_fraction=10  # Default fraction for file sampling (percentage)
    default_n_executor=24  # Default number of Spark executors
    default_core=2  # Default number of cores per executor
    default_modelling_type="default_param_rf"  # Model type: default RF or hyperparameter-tuned RF, choices=["tune_param_rf", "default_param_rf"]
    default_model_save_path="s3://ubs-homes/erasmus/rabina/models"  # Default path for saving trained model
    default_preprocess_pipeline_save_path="s3://ubs-homes/erasmus/rabina/models"  # Default path for saving preprocessed pipeline that is fitted in training data

    # ------------------------------
    # POSSIBLE OPTION TO PASS ARGUMENTS from CLI
    # ------------------------------
    parser = argparse.ArgumentParser(description="Spark feature engineering + training pipeline")  # CLI parser for arguments
    
    # Define train, test and val directories
    parser.add_argument("--s3_train_parquet", type=str, default="s3a://ubs-datasets/FRACTAL/data/train/")  # CLI arg for training parquet path
    parser.add_argument("--s3_test_parquet", type=str, default="s3a://ubs-datasets/FRACTAL/data/test/")  # CLI arg for test parquet path
    parser.add_argument("--s3_val_parquet", type=str, default="s3a://ubs-datasets/FRACTAL/data/val/")  # CLI arg for validation parquet path

    # Output directories (for logs, models, pipelines, and Spark event logs)
    parser.add_argument("--log_dir", type=str, default="logs")  # CLI arg for log directory
    parser.add_argument("--model_dir", type=str, default=default_model_save_path)  # CLI arg for model directory
    parser.add_argument("--preprocessed_pipeline_dir", type=str, default=default_preprocess_pipeline_save_path)  # CLI arg for pipeline save directory
    parser.add_argument("--spark_event_log_dir", type=str, default="event_logs")  # CLI arg for spark event log dir

    # Create folder if not exists
    log_dir = Path("logs")  # Local Path object for logs dir
    log_dir.mkdir(exist_ok=True)  # Create logs dir if missing

    if not default_model_save_path.startswith("s3"):
        model_dir = Path("models")  # Local Path for models when not using S3
        model_dir.mkdir(exist_ok=True)  # Ensure local models dir exists

    if not default_model_save_path.startswith("s3"):
        preprocess_dir = Path("preprocessed")  # Local Path for preprocessed pipeline when not using S3
        preprocess_dir.mkdir(exist_ok=True)  # Ensure preprocess dir exists

    event_log_dir = Path("event_logs")  # Local path for event logs
    event_log_dir.mkdir(exist_ok=True)  # Ensure event_logs dir exists

    # Spark config parameters
    parser.add_argument("--executor-mem",type=str, default=default_executor_mem)  # CLI arg for executor memory
    parser.add_argument("--driver-mem", type=str, default=default_driver_mem)  # CLI arg for driver memory
    parser.add_argument("--core", type=int, default=default_core)  # CLI arg for cores per executor
    parser.add_argument("--n_executor", type=int,default=default_n_executor, help="number of executors")  # CLI arg for number of executors

    # Modelling type and fraction of data for experiment
    parser.add_argument("--fraction", type=float, default=default_fraction)  # CLI arg for sampling fraction (percent)
    parser.add_argument("--modelling_type", type=str, choices=["tune_param_rf", "default_param_rf"], default=default_modelling_type)  # CLI arg for modelling workflow

    # Parse all arguments passed via CLI
    args, _ = parser.parse_known_args()  # Parse known args to allow flexibility in spark-submit environments

    # Run main feature engineering + training pipeline
    main(args)  # Execute main with parsed arguments
