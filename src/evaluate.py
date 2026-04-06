import os
import json
import joblib
import glob
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

def evaluate(model_path, data_path):
    """
    Evaluate a trained model against test data.
    Called optionally from train.py after training.
    """

    # load the trained model
    model = joblib.load(os.path.join(model_path, 'model.joblib'))
    print(f"Model loaded from {model_path}")

    # find CSV file
    csv_files = glob.glob(os.path.join(data_path, '*.csv'))
    if not csv_files:
        raise Exception(f"No CSV found in {data_path}")

    df = pd.read_csv(csv_files[0])
    print(f"Evaluating on {len(df)} rows")

    # split features and label
    X = df.drop('label', axis=1)
    y = df['label']

    # make predictions
    predictions = model.predict(X)

    # calculate metrics
    accuracy = float(accuracy_score(y, predictions))
    report = classification_report(y, predictions)

    print(f"Accuracy:  {accuracy}")
    print(f"Report:\n{report}")

    # return metrics dict
    return {
        'accuracy': accuracy,
        'classification_report': report
    }


if __name__ == '__main__':
    model_path = '/opt/ml/model/'
    data_path  = '/opt/ml/input/data/training/'
    metrics = evaluate(model_path, data_path)
    print("Evaluation complete:", metrics)