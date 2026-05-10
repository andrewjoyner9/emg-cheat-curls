import pandas as pd
import numpy as np
import argparse
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix,
                             classification_report)

# ── Feature Engineering ────────────────────────────────────────────────────────

def add_rolling_features(df, windows=[5, 10, 20]):
    """Add rolling stats per EMG channel."""
    for col in ['bicep', 'shoulder']:
        for w in windows:
            df[f'{col}_mean_{w}'] = df[col].rolling(w, min_periods=1).mean()
            df[f'{col}_std_{w}']  = df[col].rolling(w, min_periods=1).std().fillna(0)
            df[f'{col}_min_{w}']  = df[col].rolling(w, min_periods=1).min()
            df[f'{col}_max_{w}']  = df[col].rolling(w, min_periods=1).max()
            df[f'{col}_range_{w}'] = df[f'{col}_max_{w}'] - df[f'{col}_min_{w}']
    # Cross-channel ratio
    df['bicep_shoulder_ratio'] = df['bicep'] / (df['shoulder'] + 1e-6)
    return df


# ── Training ───────────────────────────────────────────────────────────────────

def train(input_path, model_output, test_size, windows):
    print(f"Loading data from '{input_path}'...")
    df = pd.read_csv(input_path)
    df = df.sort_values('timestamp').reset_index(drop=True)

    print(f"  {len(df)} rows | labels: {df['label'].value_counts().to_dict()}")

    # Feature engineering
    print(f"\nEngineering features with rolling windows {windows}...")
    df = add_rolling_features(df, windows=windows)

    # Features & labels
    feature_cols = [c for c in df.columns if c not in ('timestamp', 'label')]
    X = df[feature_cols].values
    y = (df['label'] == 'cheat').astype(int).values  # cheat=1, clean=0

    print(f"  {len(feature_cols)} features: {feature_cols}")

    # Stratified shuffle split — ensures both classes appear in train & test.
    # Safe here because we're classifying movement type, not forecasting.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=True, stratify=y, random_state=42
    )
    print(f"\nTrain: {len(X_train)} samples | Test: {len(X_test)} samples")

    # Train XGBoost
    print("\nTraining XGBoost...")
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50,
    )

    # Evaluate
    y_pred = model.predict(X_test)
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    cm   = confusion_matrix(y_test, y_pred)

    print("\n── Results ──────────────────────────────")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print("\nConfusion Matrix (rows=actual, cols=predicted):")
    print(f"             clean  cheat")
    print(f"  clean       {cm[0][0]:>5}  {cm[0][1]:>5}")
    print(f"  cheat       {cm[1][0]:>5}  {cm[1][1]:>5}")
    print("\nFull Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['clean', 'cheat']))

    # Feature importance (top 10)
    importances = pd.Series(model.feature_importances_, index=feature_cols)
    print("── Top 10 Feature Importances ───────────")
    print(importances.sort_values(ascending=False).head(10).to_string())

    # Save model
    joblib.dump({'model': model, 'features': feature_cols}, model_output)
    print(f"\nModel saved to '{model_output}'")


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train XGBoost on EMG data')
    parser.add_argument('input',        help='Path to cleaned CSV file')
    parser.add_argument('--model',      default='emg_model.pkl', help='Output model path (default: emg_model.pkl)')
    parser.add_argument('--test-size',  type=float, default=0.2, help='Test split fraction (default: 0.2)')
    parser.add_argument('--windows',    type=int, nargs='+', default=[5, 10, 20],
                        help='Rolling window sizes (default: 5 10 20)')
    args = parser.parse_args()

    train(args.input, args.model, args.test_size, args.windows)
