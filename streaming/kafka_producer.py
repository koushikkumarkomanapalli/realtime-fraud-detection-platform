# Run with docker compose Kafka. pip install kafka-python
import json, time
from kafka import KafkaProducer
from app.data import generate, FEATURES
X,y,ts=generate(n=20000,seed=7)
p=KafkaProducer(bootstrap_servers="localhost:9092",value_serializer=lambda v: json.dumps(v).encode())
for i in range(len(y)):
    p.send("transactions",{"user_id":f"u{i%2000}","ts":int(ts[i]),"features":{FEATURES[j]:float(X[i,j]) for j in range(len(FEATURES))}})
p.flush(); print("sent",len(y))
