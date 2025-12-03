import sys
import json
import joblib
import pandas as pd
import numpy as np
import os
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor


def main(train_csv, model_out, params_path='params.yaml'):
    import yaml
    with open(params_path) as f:
        params = yaml.safe_load(f)

    n_estimators = params['train']['n_estimators']
    max_depth = params['train']['max_depth']
    random_state = params['train']['random_state']

    # Load training data
    df = pd.read_csv(train_csv)
    X = df[['cpu_request', 'mem_request', 'cpu_limit', 'mem_limit', 'runtime_minutes', 'controller_kind']]
    y = df['cpu_usage']

    # Define feature groups
    num_features = ['cpu_request', 'mem_request', 'cpu_limit', 'mem_limit', 'runtime_minutes']
    cat_features = ['controller_kind']

    # Pipelines
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])

    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        # ✅ FIX: use sparse_output instead of sparse
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])

    preproc = ColumnTransformer([
        ('num', num_pipeline, num_features),
        ('cat', cat_pipeline, cat_features),
    ])

    # Final model pipeline
    model = Pipeline([
        ('preproc', preproc),
        ('rf', RandomForestRegressor(
            n_estimators=int(n_estimators),
            max_depth=int(max_depth) if max_depth else None,
            random_state=int(random_state)
        ))
    ])

    # Train model
    model.fit(X, y)

    # Ensure model directory exists
    os.makedirs(os.path.dirname(model_out), exist_ok=True)

    # Save model
    joblib.dump(model, model_out)
    print(f"✅ Model trained and saved to {model_out}")


if __name__ == '__main__':
    # args: train_csv model_out [params_path]
    main(*sys.argv[1:4])
