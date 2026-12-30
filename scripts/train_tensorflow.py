"""TensorFlow/Keras training path for CPU, GPU or TPU.

Local use (CPU):  pip install -r requirements-tensorflow.txt
                  python scripts/train_tensorflow.py
Colab TPU use:    Runtime > Change runtime type > TPU, upload this repo,
                  run the same command. The script detects the TPU via
                  tf.distribute.TPUStrategy and prints measured training
                  time for whichever device actually ran. No TPU numbers
                  are claimed unless this script runs on a TPU.
"""
import os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fraud.data_gen import generate_transactions
from fraud.features import FEATURES, offline_features_duckdb

def main():
    import tensorflow as tf
    from sklearn.metrics import average_precision_score
    from sklearn.preprocessing import StandardScaler
    print("tensorflow", tf.__version__)
    try:
        resolver = tf.distribute.cluster_resolver.TPUClusterResolver()
        tf.config.experimental_connect_to_cluster(resolver)
        tf.tpu.experimental.initialize_tpu_system(resolver)
        strategy = tf.distribute.TPUStrategy(resolver)
        device = "TPU"
    except Exception:
        strategy = tf.distribute.get_strategy()
        device = "GPU" if tf.config.list_physical_devices("GPU") else "CPU"
    print("training device:", device)

    df = generate_transactions()
    feats = offline_features_duckdb(df)
    split = int(len(feats) * 0.8)
    train_df, test_df = feats.iloc[:split], feats.iloc[split:]
    scaler = StandardScaler().fit(train_df[FEATURES])
    X_train = scaler.transform(train_df[FEATURES]).astype("float32")
    X_test = scaler.transform(test_df[FEATURES]).astype("float32")
    y_train, y_test = train_df["label"].to_numpy(), test_df["label"].to_numpy()
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    with strategy.scope():
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(len(FEATURES),)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ])
        model.compile(optimizer="adam", loss="binary_crossentropy",
                      metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")])
    t0 = time.perf_counter()
    model.fit(X_train, y_train, epochs=10, batch_size=1024,
              class_weight={0: 1.0, 1: pos_weight}, verbose=2)
    seconds = time.perf_counter() - t0
    scores = model.predict(X_test, verbose=0).ravel()
    print(f"device={device} train_seconds={seconds:.2f} "
          f"held_out_pr_auc={average_precision_score(y_test, scores):.4f}")

if __name__ == "__main__":
    main()
