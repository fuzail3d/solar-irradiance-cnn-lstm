
# Hybrid CNN-LSTM for Solar Irradiance Prediction

A complete Python/VS Code implementation of the uploaded project proposal:
**Hybrid CNN-LSTM for Solar Irradiance Prediction** (Neural Network and Fuzzy Logic).

The code follows the proposal's scope: CSV data, numerical weather/irradiance features,
chronological 80/20 split, sliding windows, compact 1D CNN + LSTM regression model,
Adam optimizer, MSE loss, early stopping, and MAE/RMSE/R² evaluation.

## Extended study at a glance

On top of the proposal's core model, the project now includes:

| Addition | Command | What it shows |
|---|---|---|
| Real measured data | `python -m src.fetch_nasa_power` | Hourly GHI, weather and clear-sky GHI from NASA POWER (free, no key) for any lat/lon |
| Calendar features + daytime metrics | built into `src.train` | sin/cos of hour and day-of-year; scores on daylight hours only |
| Baseline comparison | `python -m src.compare --data <csv>` | CNN-LSTM vs persistence, Ridge, gradient boosting, CNN-only, LSTM-only, neuro-fuzzy; seed-averaged |
| Multi-horizon forecasting | `python -m src.horizons --data <csv>` | Accuracy at t+1, 3, 6, 12, 24 hours vs persistence |
| Fuzzy sky-condition system | `python -m src.train --fuzzy` | Mamdani rules on clearness, variability and humidity feed the CNN-LSTM |
| Interactive dashboard | `streamlit run app.py` | All results, interactive charts, live fuzzy inference, CSV upload prediction |

**Quick start (Windows):** `run_demo.bat` downloads the data, runs every step and opens the dashboard.
To only view the included results: `streamlit run app.py`.

### Results: NASA POWER, Golden CO (NREL site), 2023, hourly, last 20% as test

| Model | RMSE (W/m²) | Daytime RMSE | R² | Skill vs 24h persistence |
|---|---|---|---|---|
| LSTM only | 19.4 | 30.2 | 0.989 | 0.69 |
| **CNN-LSTM (hybrid)** | 20.5 | 32.3 | 0.987 | 0.67 |
| CNN-LSTM + fuzzy | 20.7 | 32.1 | 0.987 | 0.67 |
| Gradient boosting | 21.3 | 34.2 | 0.986 | 0.66 |
| Ridge regression | 24.9 | 34.6 | 0.981 | 0.60 |
| CNN only | 25.8 | 38.4 | 0.980 | 0.59 |
| Persistence (24h) | 62.5 | 100.6 | 0.883 | 0.00 |

Neural rows are the average forecast of 3 random seeds. Findings worth stating honestly:

- All learned models beat persistence by roughly 60–70% in RMSE at one hour ahead.
- The hybrid and LSTM-only are within the seed-to-seed spread (about ±3.5 W/m²) of each
  other, so this dataset does not show a clear gain from the CNN front end.
- The fuzzy inputs do not lower average error, but they cut the seed-to-seed spread
  about 5× (0.7 vs 3.5 W/m²), giving much more stable training.
- Skill falls quickly with lead time: +56% at t+1, +17% at t+3 to t+6, ≈+2% at t+12.

Re-running the scripts reproduces these numbers within seed noise; regenerate them before
citing, since NASA POWER data can be revised.

## 1. Project structure

```text
solar_irradiance_cnn_lstm/
├── app.py                      # Streamlit dashboard
├── data/
│   ├── sample_solar_data.csv   # synthetic demo data
│   └── nasa_power_*.csv        # downloaded real data
├── outputs/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_pipeline.py        # cleaning, time features, windows, horizon targets
│   ├── evaluation.py           # all-hours and daytime metrics
│   ├── fetch_nasa_power.py     # real-data downloader
│   ├── fuzzy.py                # fuzzy sky-condition system
│   ├── model.py                # CNN-LSTM plus CNN-only / LSTM-only ablations
│   ├── compare.py              # baseline benchmark
│   ├── horizons.py             # multi-horizon evaluation
│   ├── predict.py
│   ├── train.py
│   └── visualization.py
├── requirements.txt
├── run_demo.bat
├── run_demo.sh
└── README.md
```

## 2. Requirements

- Python 3.10 or 3.11 recommended
- Visual Studio Code
- VS Code Python extension
- Internet connection for the first installation of Python packages
- A CPU is sufficient for the included compact model; an NVIDIA GPU is optional

TensorFlow 2.16.1 is pinned in `requirements.txt` for a reproducible setup.
Use a fresh virtual environment.

## 3. Open and run in VS Code

1. Extract the ZIP file.
2. Open the extracted `solar_irradiance_cnn_lstm` folder in VS Code.
3. Open **Terminal > New Terminal**.
4. Create a virtual environment:

   **Windows**
   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, use Command Prompt:
   ```bat
   .venv\Scripts\activate.bat
   ```

   **macOS/Linux**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

5. Install dependencies:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
6. Run the included demonstration:
   ```bash
   python -m src.train
   ```

The first TensorFlow run may take a little longer while the library initializes.
Training can take several minutes depending on the computer.

You can also use `run_demo.bat` on Windows or `bash run_demo.sh` on macOS/Linux. These run
the full extended study on NASA POWER data and then open the dashboard.

If your global Python already has packages installed, always run through the `.venv`.
Keras 3.4 and newer crash with TensorFlow 2.16 and numpy 1.x, which is why
`requirements.txt` pins `keras<3.4`.

## 4. Included demonstration dataset

`data/sample_solar_data.csv` is a **synthetic demonstration dataset** created for
testing the full software pipeline. It contains timestamped hourly observations and
these columns:

| Column | Meaning |
|---|---|
| `timestamp` | Date and time of observation |
| `GHI` | Global Horizontal Irradiance |
| `temperature` | Air temperature (°C) |
| `relative_humidity` | Relative humidity (%) |
| `wind_speed` | Wind speed (m/s) |

Important: synthetic data is not a substitute for a measured public dataset. Do not
present demonstration metrics as real-world model performance in an academic report.
For final evaluation, obtain a documented public dataset and record its source,
location, time interval, sampling frequency, units, and any quality flags.

## 5. Using a real dataset

Prepare a CSV with a `timestamp` column and a `GHI` target column. The code recognizes
these optional weather feature names:

- `temperature`
- `relative_humidity`
- `wind_speed`

The target `GHI` is included as a historical input feature. If an optional weather
column is absent, it is automatically excluded. Rename your source columns to these
names if necessary. Keep GHI in its original unit throughout the CSV; commonly this
is W/m², but verify the dataset documentation.

Example:
```csv
timestamp,GHI,temperature,relative_humidity,wind_speed
2025-01-01 00:00:00,0,18.2,72,1.4
2025-01-01 01:00:00,0,17.8,74,1.2
```

Train on your real dataset:
```bash
python -m src.train --data data/my_solar_dataset.csv --epochs 40 --window 24
```

The default window is 24 observations. For hourly data, this means the previous
24 hours are used to predict the next hour. For 15-minute data, 24 observations
represent six hours. The model predicts one time step ahead, not an arbitrary
number of hours.

## 6. Model architecture

```text
Input window (time steps × features)
             |
       Conv1D (32 filters,
       kernel size 3, ReLU)
             |
          LSTM (48)
             |
       Dense (32, ReLU)
             |
       Dense (1, linear)
             |
       Predicted next-step GHI
```

The 1D CNN learns local patterns across adjacent time steps and feature channels.
The LSTM models temporal dependencies. The final linear dense layer produces one
continuous numerical prediction, so this is a regression task, not classification.

Max pooling is optional in the proposal. It is omitted in the default implementation
to preserve time resolution for the short sequence. It can be added experimentally
if the window is sufficiently long.

## 7. Methodology and leakage prevention

1. Load the CSV and parse timestamps.
2. Sort chronologically and remove duplicate/invalid timestamps and invalid target rows.
3. Interpolate limited missing numerical values and remove remaining incomplete rows.
4. Use available numerical features.
5. Split the ordered observations: first 80% for training, final 20% for testing.
6. Fit feature and target scalers on the training period only.
7. Convert observations into sliding windows.
8. Train the CNN-LSTM on training windows, using a trailing validation subset and early stopping.
9. Evaluate only on the held-out chronological test period.
10. Reverse target scaling before reporting metrics.

Test windows may use preceding training-period observations as historical context.
They never use future target observations. This is appropriate for a rolling one-step
forecast, provided those historical observations would be available at prediction time.

## 8. Evaluation metrics

- **MAE**: average absolute difference between actual and predicted GHI.
- **RMSE**: square root of mean squared error; larger errors receive more influence.
- **R²**: coefficient of determination; it can be negative when predictions are worse
  than predicting the test-set mean.

Metrics are calculated after inverse-transforming the target, so they use the same
unit as the original GHI column. Interpret R² carefully, especially when the test
period has little variation.

## 9. Output files

The repository ships with the `outputs/` from the NASA POWER run (results, charts and
trained models), so `streamlit run app.py` works right after installing. Re-running the
scripts overwrites them. The `outputs/` folder contains:

| File | Purpose |
|---|---|
| `ghi_over_time.png` | GHI time-series overview |
| `correlation_matrix.png` | Correlations among numerical features |
| `day_night_distribution.png` | Simple day/low-light distribution diagnostic |
| `training_loss.png` | Training and validation loss |
| `actual_vs_predicted.png` | Held-out actual versus predicted GHI |
| `predictions.csv` | Timestamp, actual, predicted and absolute error |
| `metrics.json` | MAE, RMSE, R² and run information |
| `best_cnn_lstm.keras` | Best checkpoint according to validation loss |
| `cnn_lstm_solar_irradiance.keras` | Final saved model |
| `preprocessing_bundle.joblib` | Scalers, feature list and window size |
| `model_comparison.csv` / `.png` | Benchmark table and RMSE chart (`src.compare`) |
| `comparison_predictions.csv` | Test-period forecasts of every compared model |
| `horizon_metrics.csv`, `horizon_rmse.png` | Error by forecast horizon (`src.horizons`) |
| `horizon_predictions.csv` | Test-period forecasts at each horizon |
| `fuzzy_membership.png` | Membership functions of the fuzzy system |

## 10. Make a next-step prediction

After training, provide a CSV containing the latest rows and the same feature columns.
It must contain at least as many rows as the training window.

```bash
python -m src.predict --data data/latest_observations.csv
```

The script uses the last window of rows and predicts the next dataset time step.
For hourly observations, this is the next hour. This is not a live weather forecast
and does not connect to a weather API.

## 11. Important academic limitations

- `sample_solar_data.csv` is synthetic. Report results from the NASA POWER data
  (or another documented dataset) instead. NASA POWER irradiance is satellite-derived
  and modelled, not a ground pyranometer measurement; say so in the report.
- One location and one year are used by default. Add `--years` or other sites for
  seasonal and geographic generalisation.
- Accuracy depends on dataset quality, sampling frequency, location, season and
  weather conditions.
- Day/night imbalance can affect aggregate metrics. Review the day/night plot and
  consider reporting separate daytime and nighttime errors in an extended study.
- A chronological holdout is more realistic than a random split, but a single split
  does not prove performance across all seasons or locations.
- This prototype does not install sensors, call a live weather API, build a mobile/web
  application, or perform real-time deployment.
- No performance value is guaranteed before the model is trained on the selected data.

## 12. Proposal alignment

| Proposal requirement | Implemented in this project |
|---|---|
| Python | Yes |
| VS Code development | Yes |
| Pandas and NumPy | Yes |
| Matplotlib plots | Yes |
| TensorFlow/Keras | Yes |
| Scikit-learn scaling and metrics | Yes |
| Public CSV dataset workflow | Yes; user supplies documented dataset |
| CNN-LSTM regression | Yes |
| Chronological 80/20 split | Yes |
| MAE, RMSE and R² | Yes |
| Saved trained model | Yes |
| Prediction demonstration | Yes |

The proposal's methodology defines only the CNN-LSTM. A fuzzy-logic module has since been
added as an optional extension (`src/fuzzy.py`, `--fuzzy`): a Mamdani-style sky-condition
classifier whose rule degrees become extra network inputs. It is evaluated as a separate
model in `src.compare`, so the proposal's core model is unchanged.
