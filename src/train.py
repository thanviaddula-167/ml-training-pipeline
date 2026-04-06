import os
import json
import joblib
import glob
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def evaluate(model, X, y, output_path):
    """
    Evaluate the trained model and save metrics to metrics.json
    inside /opt/ml/model/ so SageMaker uploads it to S3
    """
    predictions = model.predict(X)
    accuracy = float(accuracy_score(y, predictions))
    report = classification_report(y, predictions)

    print(f"Accuracy:  {accuracy}")
    print(f"Classification Report:\n{report}")

    # save metrics.json inside model folder
    metrics = {'accuracy': accuracy}
    metrics_path = os.path.join(output_path, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f)
    print(f"Metrics saved to: {metrics_path}")
    print(f"Metrics: {metrics}")

    return metrics


if __name__ == '__main__':

    # SageMaker fixed paths — never change these
    input_path  = '/opt/ml/input/data/training/'
    output_path = '/opt/ml/model/'

    # Step 1 — find and read the CSV file
    csv_files = glob.glob(os.path.join(input_path, '*.csv'))
    if not csv_files:
        raise Exception(f"No CSV file found in {input_path}")

    print(f"Found CSV: {csv_files[0]}")
    df = pd.read_csv(csv_files[0])
    print(f"Loaded {len(df)} rows")

    # Step 2 — split features and label
    X = df.drop('label', axis=1)
    y = df['label']

    # Step 3 — train the model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    print("Model trained successfully")

    # Step 4 — save model file
    os.makedirs(output_path, exist_ok=True)
    model_path = os.path.join(output_path, 'model.joblib')
    joblib.dump(model, model_path)
    print(f"Model saved to: {model_path}")

    # Step 5 — evaluate model and save metrics.json
    metrics = evaluate(model, X, y, output_path)

    print("Done")