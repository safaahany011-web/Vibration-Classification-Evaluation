# Vibration Classification Evaluation

Random row-wise split vs. speed-wise holdout for fan-vibration classification
(UCI *Accelerometer* dataset). Code for the course paper *Evaluating Random and Speed-Wise
Holdout Validation for Machine-Learning-Based Fan Vibration Classification*.

## Research question
Does testing on fan speeds excluded from training give different Macro F1 and balanced accuracy
than testing on randomly selected rows? Secondary questions: interpolation vs. extrapolation,
the role of the speed feature and of duplicate rows, and which weight configurations are confused.

## Data
UCI Machine Learning Repository, *Accelerometer* (id 846):
https://archive.ics.uci.edu/dataset/846/accelerometer (153,000 rows; columns `wconfid`, `pctid`,
`x`, `y`, `z`; 3 weight configurations; 17 speeds). Original source: Sampaio et al. (2019),
*Sensors* 19(19), 4342, https://doi.org/10.3390/s19194342.

The CSV is **not** stored in this repository. Download it from the UCI page and save it as
`data/accelerometer.csv`. Each run writes the file's SHA-256 to `results/run_info.json`
(final run: `296a94eaf40643e1188012a4ee37d0b2c397bbc04decd39cfbe9952b8c841674`).

## Repository structure
```
run_experiments.py    main experiments (protocols A, B1, B2, B3; with/without pctid; full/dedup data)
data_exploration.py   dataset exploration (tables, figures, log)
requirements.txt      package versions
data/                 put accelerometer.csv here
results/              outputs of the final run (original/, dedup/, exploration/, run_info.json)
```

## Setup
```
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## Run
```
python data_exploration.py --data data/accelerometer.csv                 # about 1 minute
python run_experiments.py  --data data/accelerometer.csv --variant both  # roughly 30-90 minutes
python run_experiments.py  --data data/accelerometer.csv --quick --out results_quick   # fast test, not for the paper
```
`--variant original | dedup | both`. Outputs go to `results/<variant>/` (`summary_table.csv`,
`all_runs.csv`, `confusion_matrices/`, `fig_*.png`) and `results/exploration/`.

## Protocols
| Code | Description | Mean ± SD over |
|---|---|---|
| A | stratified random 80/20 row split, seeds 0-9 | 10 seeds |
| B1 | 5-fold group split on `pctid`; speeds randomly assigned to folds, seeds 0-9 | 10 repeats |
| B2 | leave-one-speed-out (17 folds) | 17 speeds |
| B3 | 4 test speeds, 13 training speeds: interior {35,50,65,80}, low {20,25,30,35}, high {85,90,95,100} | 5 model seeds |

Models: majority-class dummy, uniform-random dummy, Logistic Regression (StandardScaler inside a
Pipeline), Decision Tree, Random Forest (100 trees). Identical settings in every protocol; no tuning on
test data. Each experiment runs with and without `pctid`. The script asserts that no speed level is
shared between training and test sets in every speed-wise split.

## Main results (Macro F1, mean ± SD, full data, with `pctid`)
| Model | A random | B1 speed-wise | B3 high | B3 low |
|---|---|---|---|---|
| Dummy (uniform) | 0.333 ± 0.003 | 0.333 ± 0.002 | 0.333 ± 0.003 | 0.333 ± 0.003 |
| Logistic Regression | 0.370 ± 0.046 | 0.341 ± 0.006 | 0.367 | 0.300 |
| Decision Tree | 0.668 ± 0.002 | 0.584 ± 0.006 | 0.540 ± 0.002 | 0.336 ± 0.001 |
| Random Forest | 0.715 ± 0.002 | 0.619 ± 0.007 | 0.587 ± 0.002 | 0.326 ± 0.002 |

All other numbers are in `results/original/summary_table.csv` and `results/dedup/summary_table.csv`.

## Reproducibility
All randomness is controlled by the seeds listed above. Random Forest uses `n_jobs=-1`; results are
deterministic for a given seed and library versions, but different versions may change the last decimals.

## Limitations
Speed-wise holdout removes shared speed levels, but the same physical fan and weight configurations
remain in training and test data (a condition-wise, not a unit-wise, split), so it does not test
generalisation to a new fan. Random splits also place time-adjacent, highly correlated rows in both
sets; the two effects cannot be fully separated here. Only single-row x, y, z features are used.

## Environment (final run)
Python 3.13.2 · NumPy 2.3.5 · pandas 3.1.1 · scikit-learn 1.9.1 · Matplotlib 3.10.9 · Seaborn 0.13.2 · Windows 11
