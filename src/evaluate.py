import sys
import pandas as pd
import joblib
import json
from sklearn import metrics
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error




def main(test_csv, model_in, metrics_out='metrics.json'):
    df = pd.read_csv(test_csv)
    X = df[['cpu_request', 'mem_request', 'cpu_limit', 'mem_limit', 'runtime_minutes', 'controller_kind']]
    y = df['cpu_usage']


    model = joblib.load(model_in)
    preds = model.predict(X)


    mse = float(mean_squared_error(y, preds))
    mae = float(mean_absolute_error(y, preds))
    r2 = float(r2_score(y, preds))
    
    metrics = {
        'mse': mse,
        'mae': mae,
        'r2': r2,
        'n_samples': int(len(y))
    }
    
    with open(metrics_out, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    
if __name__ == '__main__':
    main(*sys.argv[1:4])