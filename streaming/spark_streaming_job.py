# Spark Structured Streaming: Kafka -> behavioral features -> Redis.
# spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0 streaming/spark_streaming_job.py
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
spark=SparkSession.builder.appName("fraud-features").getOrCreate()
raw=spark.readStream.format("kafka").option("kafka.bootstrap.servers","localhost:9092").option("subscribe","transactions").load()
events=raw.select(F.from_json(F.col("value").cast("string"),"user_id STRING, ts LONG").alias("e")).select("e.*")
features=events.groupBy(F.window(F.col("ts").cast("timestamp"),"10 minutes"),"user_id").count()
q=features.writeStream.outputMode("complete").format("console").start()
q.awaitTermination()
