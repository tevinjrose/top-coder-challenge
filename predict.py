import json
import sys
import joblib
import pandas as pd
import numpy as np

# Load model
model = joblib.load("model.pkl")

# Read input JSON from file
with open(sys.argv[1], "r") as f:
    input_data = json.load(f)

# Convert to DataFrame
df = pd.DataFrame([case["input"] for case in input_data])

# Feature engineering (must match training exactly)
df['miles_per_day'] = df['miles_traveled'] / df['trip_duration_days']
df['log_miles'] = df['miles_traveled'].apply(lambda x: 0 if x == 0 else np.log(x))
df['spend_per_day'] = df['total_receipts_amount'] / df['trip_duration_days']
df['efficiency_score'] = df['miles_traveled'] / (df['total_receipts_amount'] + 1)

df['sweet_spot_combo'] = (
    (df['trip_duration_days'] == 5) &
    (df['miles_per_day'] >= 180) & (df['miles_per_day'] <= 220) &
    (df['spend_per_day'] < 100)
).astype(int)

# Categorical bucket encoding
df['receipts_bucket'] = pd.cut(df['total_receipts_amount'], bins=[-1, 100, 800, float('inf')], labels=['low', 'medium', 'high'])
df['trip_length_bucket'] = pd.cut(df['trip_duration_days'], bins=[0, 3, 6, float('inf')], labels=['short', 'medium', 'long'])
df = pd.get_dummies(df, columns=['receipts_bucket', 'trip_length_bucket'])

# Align columns with training features
feature_cols = [
    'trip_duration_days',
    'miles_traveled',
    'total_receipts_amount',
    'miles_per_day',
    'log_miles',
    'spend_per_day',
    'efficiency_score',
    'sweet_spot_combo',
    'receipts_bucket_low',
    'receipts_bucket_medium',
    'receipts_bucket_high',
    'trip_length_bucket_short',
    'trip_length_bucket_medium',
    'trip_length_bucket_long'
]

# Ensure all expected columns are present
for col in feature_cols:
    if col not in df.columns:
        df[col] = 0

# Predict
predictions = model.predict(df[feature_cols])

# Output predictions (rounded to 2 decimal places)
for value in predictions:
    print(round(value, 2))
