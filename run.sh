#!/bin/bash

# Usage: ./run.sh <trip_duration_days> <miles_traveled> <total_receipts_amount>

if [ "$#" -ne 3 ]; then
  echo "Usage: $0 <trip_duration_days> <miles_traveled> <total_receipts_amount>"
  exit 1
fi

python3 - "$@" <<END
import sys
import joblib
import numpy as np
import pandas as pd

print("✅ Python block is running", file=sys.stderr)
print("✅ Args:", sys.argv, file=sys.stderr)

# Load model
try:
    model = joblib.load("model.pkl")
    print("✅ Model loaded successfully", file=sys.stderr)
except Exception as e:
    print(f"❌ Model load failed: {e}", file=sys.stderr)
    sys.exit(1)

# Read inputs
trip_duration_days = float(sys.argv[1])
miles_traveled = float(sys.argv[2])
total_receipts_amount = float(sys.argv[3])

# Build DataFrame
df = pd.DataFrame([{
    "trip_duration_days": trip_duration_days,
    "miles_traveled": miles_traveled,
    "total_receipts_amount": total_receipts_amount
}])

# Feature engineering
df["miles_per_day"] = df["miles_traveled"] / df["trip_duration_days"]
df["log_miles"] = df["miles_traveled"].apply(lambda x: 0 if x == 0 else np.log(x))
df["spend_per_day"] = df["total_receipts_amount"] / df["trip_duration_days"]
df["efficiency_score"] = df["miles_traveled"] / (df["total_receipts_amount"] + 1)
df["sweet_spot_combo"] = (
    (df["trip_duration_days"] == 5) &
    (df["miles_per_day"] >= 180) & (df["miles_per_day"] <= 220) &
    (df["spend_per_day"] < 100)
).astype(int)

df["receipts_bucket"] = pd.cut(df["total_receipts_amount"],
    bins=[-1, 100, 800, float('inf')],
    labels=["low", "medium", "high"])
df["trip_length_bucket"] = pd.cut(df["trip_duration_days"],
    bins=[0, 3, 6, float('inf')],
    labels=["short", "medium", "long"])

df = pd.get_dummies(df, columns=["receipts_bucket", "trip_length_bucket"])

# Align features
feature_cols = [
    "trip_duration_days", "miles_traveled", "total_receipts_amount",
    "miles_per_day", "log_miles", "spend_per_day", "efficiency_score", "sweet_spot_combo"
]
feature_cols += [col for col in df.columns if col.startswith("receipts_bucket_") or col.startswith("trip_length_bucket_")]
for col in feature_cols:
    if col not in df.columns:
        df[col] = 0

# Predict
try:
    print("✅ About to predict...", file=sys.stderr)
    prediction = model.predict(df[feature_cols])[0]
    print(round(prediction, 2))
except Exception as e:
    print(f"❌ Prediction failed: {e}", file=sys.stderr)
    sys.exit(1)
END
