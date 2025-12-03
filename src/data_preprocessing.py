import sys
import os
import pandas as pd
from sklearn.model_selection import train_test_split


def main(input_csv, train_out, test_out, test_size=0.2, random_state=42):
    # Ensure output directories exist
    os.makedirs(os.path.dirname(train_out), exist_ok=True)
    os.makedirs(os.path.dirname(test_out), exist_ok=True)

    # Load dataset
    df = pd.read_csv(input_csv)

    # Strip any leading/trailing spaces in column names
    df.columns = [c.strip() for c in df.columns]

    # Required columns
    required = [
        'cpu_request',
        'mem_request',
        'cpu_limit',
        'mem_limit',
        'runtime_minutes',
        'controller_kind',
        'cpu_usage'
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing columns in input CSV: {missing}")

    # Drop rows with missing target
    df = df.dropna(subset=['cpu_usage'])

    # Train/test split
    train_df, test_df = train_test_split(
        df, test_size=float(test_size), random_state=int(random_state)
    )

    # Save
    train_df.to_csv(train_out, index=False)
    test_df.to_csv(test_out, index=False)


if __name__ == '__main__':
    # args: input_csv train_out test_out [test_size] [random_state]
    main(*sys.argv[1:6])
