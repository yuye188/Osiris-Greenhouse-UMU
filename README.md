# Greenhouse climate forecasting benchmark — Osiris greenhouse (University of Murcia)

Code and data of the paper **"Is Seasonal Persistence Hard to Beat? A Benchmark for Greenhouse Climate
Forecasting"** (submitted to ICDE 2027, Industry and Applications track).

The repository builds a leakage-free hourly dataset from the operational logs of an experimental
greenhouse (interior sensors, event logs of 13 climatic systems, exterior weather station and an
archived day-ahead weather forecast), and evaluates 14 tabular and neural models that predict the
**interior temperature and relative humidity at +1, +6 and +12 h**. Every model is compared with
**persistence** and **seasonal persistence** on four rolling-origin folds, with Diebold–Mariano tests
that account for the dependence between hourly errors.

> **Scope.** This README describes the files used in the paper. The other notebooks, scripts and data
> folders (see [Other files](#other-files-future-experiments)) belong to later experiments and are not
> needed to reproduce the paper.

---

## What it does

| Objective | Where |
|---|---|
| Assemble one hourly table from all data sources, without using future values | `greenhouse_dataset.py` |
| Group hours into recurring **greenhouse states** (one-hot input of feature sets 4 and 5) | `01.clustering.ipynb` |
| **Single-split analysis** (fold 4): feature sets 1–5 and the oracle, importance of the climatic systems, actuator confounding diagnostic | `02. prediction models.ipynb` |
| **Rolling-origin analysis** (four folds, main results of the paper): models against the baselines, ranking stability, value of the forecast and of each weather variable, VPD events, cost | `02b. rolling origin.ipynb` + `forecast_utils.py` |
| Tables with the numbers reported in the paper | `paper/tables/` |

The targets are the **center** sensors (`temp_centro`, `hum_centro`) at +1, +6 and +12 h (six targets).

---

## Files

```
greenhouse_dataset.py          Shared module: builds the hourly table, targets and forecast-horizon inputs
forecast_utils.py              Shared module for notebook 02b: folds, feature sets, models, baselines, DM tests,
                               block bootstrap and the pairwise DM diagram
01.clustering.ipynb            Greenhouse states (k-means, k = 8)
02. prediction models.ipynb    Single-split analysis (fold 4)
02b. rolling origin.ipynb      Rolling-origin analysis (four folds), main results of the paper
paper/
└── tables/                    CSV tables written by notebooks 02 and 02b (see below)
model data/
├── clusters.csv               Cluster label per hour (notebook 01)
├── cluster_model.joblib       Fitted scaler + k-means (notebook 01)
├── predictions_cache.joblib   Predictions of notebook 02 (reloaded instead of retraining)
└── rolling_origin/            One cache file per fold and analysis (notebook 02b)
```

Data used by the paper:

```
inside data resampled/   interior sensors (hourly means) and climatic systems (minutes of operation per hour)
outside data/            exterior weather station (raw, resampled to hourly in greenhouse_dataset.py)
forecast data/           Open-Meteo Previous Runs archive (ECMWF IFS), day-ahead forecast (previous_day1)
```

The raw interior logs are in `inside data/`. They were downloaded with `downloadData.ipynb` and
resampled to `inside data resampled/` with `ResampleClimateDeviceData.ipynb`.

---

## Setup

Python 3.10+ with:

```bash
pip install numpy pandas scipy scikit-learn tensorflow keras-tuner matplotlib joblib ipython
```

The notebooks fix every random seed (`random_state=0` and seeds 0, 1, 2 for the neural networks), so the
tabular results reproduce exactly. Neural network results can differ slightly across TensorFlow
versions and hardware.

---

## How to run

Run the notebooks **in order**. Notebook 01 writes the cluster labels used by notebook 02, and notebook
02b refits its own clusters in each fold.

```bash
jupyter nbconvert --to notebook --execute --inplace "01.clustering.ipynb"
jupyter nbconvert --to notebook --execute --inplace "02. prediction models.ipynb"
jupyter nbconvert --to notebook --execute --inplace "02b. rolling origin.ipynb"
```

- Notebook 01 runs in seconds.
- Notebooks 02 and 02b take several hours on a CPU. Both keep their results in `model data/` and reload
  them when the configuration has not changed. In 02b, set `RO_RERUN = True` to retrain every fold.
- `GH_SMOKE=1` runs notebook 02b with a minimal budget to check the pipeline end to end (the numbers are
  not meaningful, and the results go to `model data/rolling_origin_smoke/`).

---

## The shared modules

### `greenhouse_dataset.py`

- `build_hourly_dataset()` merges every interior sensor, every climatic system, the exterior station and
  the forecast on one hourly index. The value of hour `t` summarizes the interval `[t, t+1)`. Gaps of up
  to 3 h in continuous signals are filled with the last available observation (forward fill only, so no
  value is filled from a later time). Longer gaps stay missing and those hours are not used. A climatic
  system without records in an hour is set to 0 min.
- `add_actuator_history()` adds the operating minutes summed over the last 3 h and 6 h.
- `make_targets()` builds the targets at +1, +6 and +12 h.
- `make_forecast_horizon_features()` adds, for each forecast variable and horizon `h`, the forecast for
  `t+h` issued the day before, which is known at `t`.
- `ACTIVE_START = "2026-04-24"`: first hour with all climatic systems recorded.

### `forecast_utils.py`

Reproduces the protocol of notebook 02 with the split as an argument, so the same code runs on the four
folds: the five nested feature sets and the oracle, the common set of prediction times (24 h of complete
history), the two fitting stages (selection on validation, refit on the outer training period), the
tabular grids and the KerasTuner search of the neural networks, the persistence baselines, the DM test
with HAC variance and HLN correction, the circular block bootstrap and the pairwise DM diagram.

---

## Where each result of the paper comes from

Unless stated otherwise, the numbers come from notebook **02b** (rolling-origin analysis, 827 test hours
of the four folds, feature set 5).

| Paper | Notebook section | Output |
|---|---|---|
| Fig. 1(a, b) greenhouse and data flow | drawn by hand | `paper/IEEE_Conference_Template/figures/data_sources.drawio` |
| Fig. 1(c) data overview | 02b, 2b.1d | `figures/data_series.pdf` |
| Table II, folds and test-window conditions | 02b, 2b.1 and 2b.19 | `rolling_origin_window_stats.csv` |
| Table III, models against the baselines | 02b, 2b.5 | `rolling_origin_models_vs_persistence.csv` |
| Table III, cost and size | 02b, 2b.12 | `rolling_origin_timing.csv`, `rolling_origin_model_size.csv` |
| Pooled loss against the reference, intervals | 02b, 2b.16 and 2b.20 | `rolling_origin_pooled_vs_reference.csv`, `rolling_origin_pooled_ci.csv` |
| Ranking stability (Kendall's W, Spearman) | 02b, 2b.6 | printed in the notebook |
| History length selected | 02b, 2b.13 | `rolling_origin_selected_L.csv` |
| Fig. 2, pairwise DM diagram | 02b, 2b.8 | `figures/dm_diagram_rolling_all.pdf` |
| Table IV, value of the day-ahead forecast | 02b, 2b.7 | `rolling_origin_forecast_ablation.csv` |
| Table V, each weather variable (tabular) | 02b, 2b.9 and 2b.15 | `rolling_origin_weather_variables*.csv`, `rolling_origin_weather_matched*.csv` |
| Table V, each weather variable (networks) | 02b, 2b.10 | `rolling_origin_weather_variables_nn*.csv` |
| Sensitivity to the selection criterion | 02b, 2b.14 | `rolling_origin_selection_criterion_*.csv` |
| Fig. 4 and RQ4, VPD and critical events | 02b, 2b.11 | `rolling_origin_vpd_vs_persistence.csv`, `rolling_origin_vpd_events.csv`, `figures/vpd_events.pdf` |
| Feature sets 1–5 and the oracle (single split) | 02, 2.15b | `feature_sets_oracle_relative_mae.csv` |
| Single-split DM tests (e.g. GRU against the reference) | 02, 2.17b | `models_vs_persistence.csv` |
| Fig. 3, actuator confounding, importance | 02, 2.12–2.12c | `figures/actuator_confounding.pdf` |

Tables are in `paper/tables/` and figures in `paper/IEEE_Conference_Template/figures/`.

**Model names in the rolling-origin tables.** The current-hour version of a tabular model has no suffix
(`Ridge`) and its history version is `Ridge (hist)`. For the neural networks, the current-hour version
is `LSTM (t only)` and the history version has no suffix (`LSTM`).

### `rolling_origin_vpd_events.csv`

Detection of critical VPD events by every method, over the test hours of the four folds. The VPD is
computed with the Tetens equation from the temperature and humidity forecasts of feature set 5. An
**alarm** is raised for a target hour when the VPD forecast made `h` hours earlier crosses the threshold.
One row per event, method and horizon.

| Column | Meaning |
|---|---|
| `event` | `high` (VPD above 1.6 kPa, water stress) or `low` (below 0.4 kPa, excess humidity) |
| `forecast` | method: `persistence`, `seasonal persistence` or one of the 14 models |
| `horizon (h)` | 1, 6 or 12 |
| `n_hours` | observed critical hours among the target hours |
| `Precision (h)`, `Recall (h)`, `F1 (h)` | hourly detection of the critical hours by the alarms |
| `False-alarm rate (h)` | share of non-critical hours with an alarm |
| `AUPRC (h)` | area under the precision–recall curve, using the VPD forecast as a score (no threshold) |
| `n_episodes` | observed critical episodes: runs of consecutive critical hours within a fold |
| `episode recall` | share of episodes with at least one alarm ("episodes with an alarm" in the paper) |
| `onset hit rate` | share of episodes whose first hour was alarmed ("episodes with onset alarmed", i.e. anticipated) |
| `alarm episodes` | runs of consecutive alarmed hours |
| `false alarm episodes` | alarm runs that contain no critical hour |
| `episode precision` | share of alarm runs that contain at least one critical hour |

Notes:

- Episodes are found fold by fold on the clock of the target hours, so an episode does not continue
  across a fold boundary. An episode already underway at the start of a test window begins at its first
  hour in that window.
- The number of anticipated episodes is `onset hit rate × n_episodes`. For example, Ridge regression at
  +6 h anticipated 0.5625 × 16 = 9 of the 16 low-VPD episodes, against 7 for seasonal persistence.
- The episode counts differ slightly between horizons (36 to 38 high-VPD episodes) because the target
  hours of each horizon are shifted by `h`.
- For the neural networks, the metrics are computed for each of the three seeds and averaged, so their
  counts are not whole numbers.

---

## Main results

- At +1 h, Ridge and HistGB reduce the temperature MAE of persistence by 31–40 %. At +6 and +12 h, no
  model is significantly better than seasonal persistence for any single target.
- Over the six targets, only HistGB is significantly better than both baselines: 28 % lower pooled loss
  than seasonal persistence (robust to the HAC bandwidth) and 16 % lower than the better baseline of each
  target (significant only with 12 lags).
- A tabular model ranks first in every fold, but the ranking changes between folds (Kendall's W = 0.59),
  so a single test period would have given a different ranking.
- The day-ahead forecast reduces the MAE of Ridge and HistGB by 13–32 % at +6 and +12 h. The records of
  the climatic systems add little, because the systems are operated in response to the climate that the
  sensors already measure (the data are observational, so their causal effect is not identifiable).
- Ridge regression anticipates low-VPD episodes more often than seasonal persistence, but not high ones.

---

## Other files (future experiments)

The following files are **not used in the paper**. They contain data and code for later experiments on
the control of the climatic systems:

- `03. what-if control.ipynb`, `04.RL control.ipynb`, `06.RL interventional.ipynb`, `campaign_rl.py`:
  what-if analysis and reinforcement-learning control.
- `climate devices experiments data/`, `climateDevicesExperiments.ipynb`, `checkExperimentsData.ipynb`,
  `checkExperimentsProtocol.ipynb`, `protocol_check.py`, `rule_audit.py`, `fase_D_programa.csv`,
  `Reglas a repetir BD.xlsx`: data and protocol of the experiments in which the climatic systems are
  operated on randomized schedules, to estimate their causal effect.
- `predictTemperature.ipynb`, `verificacion_hallazgos-i.ipynb`, `validate_final_plots.py`: earlier
  exploratory analyses.
