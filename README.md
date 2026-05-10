# EMG-Based Detection of Bicep Cheat Curls

Real-time classification of improper lifting form using two surface EMG channels (bicep + anterior deltoid), an Arduino Uno, and an XGBoost classifier. Achieves 98.56% in-session test accuracy and 79% cross-session accuracy on a held-out recording.

> ECGR 4116 — Spring 2026 — UNC Charlotte
> Andrew Joyner

---

## Repository Contents

| File | Purpose |
|---|---|
| `log_emg.py` | Reads serial output from the Arduino, prompts for clean/cheat label, writes timestamped CSV. |
| `train_emg.py` | Cleans data, engineers 33 rolling-window features, trains an XGBoost classifier, saves the model bundle. |
| `predict_emg.py` | Loads a trained model and runs inference on a new CSV (with optional ground-truth evaluation). |
| `emg_visuals.ipynb` | Exploratory data analysis and figure generation (raw signals, histograms, scatter, boxplots, feature importance, confusion matrix). |
| `figures/` | Plots used in the report. |
| `EMG_Cheat_Curl_Report.pdf` | Final IEEE-format report (4 pages + references). |

---

## Hardware

- **Board:** Arduino Uno (ATmega328P, 10-bit ADC)
- **Sensors:** 2× DFRobot Gravity Analog EMG Sensor
- **Electrodes:** Pre-gelled disposable Ag/AgCl
- **Placement:**
  - Channel 1 → biceps brachii (long head), dominant arm
  - Channel 2 → anterior deltoid, same shoulder

The Arduino streams comma-separated lines over USB serial at **115200 baud**:

```
Min:0,Max:1023,Bicep:<v>,Shoulder:<v>
```

---

## Setup

```bash
# Python 3.9+
pip install pandas numpy scikit-learn xgboost joblib pyserial matplotlib seaborn jupyter
```

Edit the `PORT` constant at the top of `log_emg.py` to match your serial device (e.g. `COM3` on Windows, `/dev/ttyACM0` on Linux, `/dev/cu.usbmodem...` on macOS).

---

## Usage

### 1. Collect labeled data

```bash
python log_emg.py
```

You'll be prompted before each rep:

```
What type of curl are you about to perform?
  1 = Clean curl
  2 = Cheat curl
  q = Quit and save
```

The logger gives a 3-second countdown, then records 5 seconds per rep into `emg_data_test2.csv`.

### 2. Train the model

```bash
python train_emg.py emg_data_test2.csv --model emg_model.pkl
```

Optional flags:

- `--test-size 0.2` — fraction held out for evaluation (default 0.2)
- `--windows 5 10 20` — rolling-window sizes in samples (default 5 10 20)

The script prints accuracy / precision / recall / F1, the confusion matrix, and the top 10 feature importances, then dumps `{model, feature_columns}` to disk via joblib.

### 3. Run inference on a new session

```bash
python predict_emg.py new_session.csv --model emg_model.pkl --output predictions.csv
```

The output CSV adds `predicted_label` (clean/cheat) and `cheat_probability` columns. If the input file already contains a `label` column, the script also reports accuracy against ground truth.

---

## Pipeline at a Glance

```
Arduino   →   log_emg.py   →   raw CSV   →   train_emg.py   →   emg_model.pkl
                                                                       │
                                          new CSV   →   predict_emg.py ┘   →   predictions.csv
```

### Feature Engineering

For each channel **c ∈ {bicep, shoulder}** and each window **w ∈ {5, 10, 20}**, the pipeline computes:

- `c_mean_w`, `c_std_w`, `c_min_w`, `c_max_w`, `c_range_w`

Plus a single cross-channel feature: `bicep_shoulder_ratio`.

That gives **2 × 3 × 5 + 1 = 31** rolling features. Combined with the two raw channels, the model receives **33 features** total.

### Model

XGBoost classifier with:
- `n_estimators=300`
- `max_depth=6`
- `learning_rate=0.05`
- `subsample=0.8`, `colsample_bytree=0.8`

80/20 stratified shuffle split on the binary label.

---

## Results

| Metric | In-Session Test | Cross-Session |
|---|---|---|
| Accuracy | **0.9856** | 0.79 |
| Precision | 0.993 | — |
| Recall | 0.9697 | — |
| F1 | 0.981 | — |

**Top feature by importance:** `shoulder_std_20` — the rolling standard deviation of the shoulder channel over a 20-sample window. This matches the biomechanical hypothesis: a clean curl keeps the deltoid quiet, while a cheat curl swings it.

---

## Replicating the Figures

Open `emg_visuals.ipynb` in Jupyter and run all cells. Point the data path at your own CSV; outputs land in `figures/`.

---

## License

MIT.

## Citation

If you build on this work, please cite the report PDF in this repo.
