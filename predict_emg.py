import pandas as pd
import numpy as np
import argparse
import joblib


# ── Feature Engineering (must match training) ──────────────────────────────────

def add_rolling_features(df, windows=[5, 10, 20]):
    for col in ['bicep', 'shoulder']:
        for w in windows:
            df[f'{col}_mean_{w}'] = df[col].rolling(w, min_periods=1).mean()
            df[f'{col}_std_{w}']  = df[col].rolling(w, min_periods=1).std().fillna(0)
            df[f'{col}_min_{w}']  = df[col].rolling(w, min_periods=1).min()
            df[f'{col}_max_{w}']  = df[col].rolling(w, min_periods=1).max()
            df[f'{col}_range_{w}'] = df[f'{col}_max_{w}'] - df[f'{col}_min_{w}']
    df['bicep_shoulder_ratio'] = df['bicep'] / (df['shoulder'] + 1e-6)
    return df


# ── Prediction ─────────────────────────────────────────────────────────────────

def predict(input_path, model_path, output_path):
    # Load model + expected features
    bundle = joblib.load(model_path)
    model = bundle['model']
    feature_cols = bundle['features']
    print(f"Loaded model from '{model_path}'")
    print(f"  Expects {len(feature_cols)} features")

    # Load data
    df = pd.read_csv(input_path)
    print(f"Loaded {len(df)} rows from '{input_path}'")

    # Cast types
    df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce')
    df['bicep']     = pd.to_numeric(df['bicep'],     errors='coerce')
    df['shoulder']  = pd.to_numeric(df['shoulder'],  errors='coerce')
    df = df.dropna(subset=['timestamp', 'bicep', 'shoulder'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    # Feature engineering
    df = add_rolling_features(df)

    # Align features to what the model expects
    X = df[feature_cols].values

    # Predict
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]  # probability of 'cheat'

    df['predicted_label'] = np.where(predictions == 1, 'cheat', 'clean')
    df['cheat_probability'] = probabilities.round(4)

    # Summary
    counts = df['predicted_label'].value_counts().to_dict()
    print(f"\nPrediction summary: {counts}")
    print(f"  Avg cheat probability: {probabilities.mean():.4f}")

    # If ground truth exists, show accuracy
    if 'label' in df.columns:
        from sklearn.metrics import accuracy_score, classification_report
        y_true = (df['label'] == 'cheat').astype(int)
        print(f"\nGround truth found — evaluating...")
        print(f"  Accuracy: {accuracy_score(y_true, predictions):.4f}")
        print(classification_report(y_true, predictions, target_names=['clean', 'cheat']))

    # Save
    out_cols = ['timestamp', 'bicep', 'shoulder']
    if 'label' in df.columns:
        out_cols.append('label')
    out_cols += ['predicted_label', 'cheat_probability']
    df[out_cols].to_csv(output_path, index=False)
    print(f"Saved predictions to '{output_path}'")


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run EMG cheat detection on new data')
    parser.add_argument('input',   help='Path to input CSV (raw or cleaned)')
    parser.add_argument('--model', default='emg_model.pkl', help='Path to trained model (default: emg_model.pkl)')
    parser.add_argument('--output', default='emg_predictions.csv', help='Output CSV path (default: emg_predictions.csv)')
    args = parser.parse_args()

    predict(args.input, args.model, args.output)
