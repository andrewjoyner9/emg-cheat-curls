import pandas as pd
import argparse

def clean_emg(input_path, output_path, iqr_multiplier=3.0):
    df = pd.read_csv(input_path)
    original_count = len(df)
    print(f"Loaded {original_count} rows from '{input_path}'")

    # 1. Remove repeated header rows
    df = df[df['label'] != 'label'].copy()
    print(f"  Removed {original_count - len(df)} repeated header rows")

    # 2. Cast types
    df['timestamp'] = pd.to_numeric(df['timestamp'])
    df['bicep'] = pd.to_numeric(df['bicep'])
    df['shoulder'] = pd.to_numeric(df['shoulder'])

    # 3. Remove fully duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    print(f"  Removed {before - len(df)} duplicate rows")

    # 4. Remove duplicate timestamps (keep first)
    before = len(df)
    df = df.drop_duplicates(subset='timestamp', keep='first')
    print(f"  Removed {before - len(df)} duplicate timestamps")

    # 5. Remove outliers using IQR per EMG channel
    def iqr_filter(df, col, k):
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        mask = (df[col] >= Q1 - k * IQR) & (df[col] <= Q3 + k * IQR)
        removed = (~mask).sum()
        return df[mask], removed

    before = len(df)
    df, bicep_out = iqr_filter(df, 'bicep', iqr_multiplier)
    df, shoulder_out = iqr_filter(df, 'shoulder', iqr_multiplier)
    print(f"  Removed {bicep_out} bicep outliers, {shoulder_out} shoulder outliers "
          f"(IQR multiplier={iqr_multiplier})")

    # 6. Sort by timestamp
    df = df.sort_values('timestamp').reset_index(drop=True)

    # Summary
    print(f"\nFinal: {len(df)} rows ({original_count - len(df)} removed total)")
    print(f"  Labels: {df['label'].value_counts().to_dict()}")
    print(f"  Bicep range:   {df['bicep'].min()} – {df['bicep'].max()}")
    print(f"  Shoulder range: {df['shoulder'].min()} – {df['shoulder'].max()}")

    df.to_csv(output_path, index=False)
    print(f"\nSaved cleaned data to '{output_path}'")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Clean EMG CSV data')
    parser.add_argument('input',  help='Path to raw CSV file')
    parser.add_argument('output', help='Path to save cleaned CSV file')
    parser.add_argument('--iqr', type=float, default=3.0,
                        help='IQR multiplier for outlier removal (default: 3.0)')
    args = parser.parse_args()

    clean_emg(args.input, args.output, iqr_multiplier=args.iqr)
