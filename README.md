# PGA Tour Top-10 Prediction

**Can a golfer's recent form predict a top-10 finish before the tournament tees off?**

A leakage-free binary classifier trained on **36,864 player-events** from the
PGA Tour (35,678 usable rows after feature construction), with a strictly
**temporal holdout** — everything up to 2021 is used for training, the 2022
season is kept untouched for testing.

[![tests](https://github.com/WalBol/pga-tour-top10-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/WalBol/pga-tour-top10-prediction/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Results at a glance

Test set: **3,627 player-events from the 2022 season** (9.6% positive, 11.6% base rate per event).

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Top-10 hit rate |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.685** | **0.223** | 0.188 | 0.460 | 0.267 | **27.2%** |
| Random Forest | 0.675 | 0.207 | 0.213 | 0.282 | 0.242 | 22.8% |
| XGBoost | 0.643 | 0.174 | 0.120 | 0.764 | 0.208 | 21.3% |
| *Majority-class baseline* | 0.500 | 0.096 | 0.000 | 0.000 | 0.000 | 11.6% |

Precision, recall and F1 are measured at a fixed 0.5 probability threshold; ROC-AUC,
PR-AUC and the hit rate are threshold-free (the hit rate ranks players within each event).

> **The shortlist works.** Of the 10 players the best model ranks highest for each
> 2022 event, **27.2% actually finished top 10** — **2.35× the 11.6% base rate**.
> Ranking quality (PR-AUC 0.223 vs 0.096 for random) is the result that matters;
> a fixed 0.5 threshold is a much cruder way to use the same model.

Why not report accuracy? Because a model that always predicts "not top 10" is
**90.4% accurate** and completely useless. For a rare event (10.1% positive
class) accuracy rewards the majority class, so this project reports ROC-AUC,
precision–recall AUC, and a task-specific **top-*k* hit rate**: of the 10 players
the model ranks highest for an event, how many actually finished top 10?

| | Random picker | Model shortlist |
|---|---|---|
| Share of picks that finished top 10 | 11.6% | **27.2%** |
| Lift over base rate | 1.0× | **2.35×** |

### Key findings

1. **A player's own top-10 history is the single strongest signal.** The
   point-in-time top-10 rate has the largest standardised coefficient (0.42),
   ahead of recent tee-to-green form (0.21) and course-specific SG (0.13).
   Prize money — a proxy for field strength — is second (0.23), which is a useful
   reminder that *who else is playing* matters as much as how well you are
   playing. Course history helps, but less than expected.
2. **Feature leakage, not model choice, was the biggest driver of performance.**
   The first version of this project reported AUC 0.804 — largely inflated by one
   column (see [Leakage audit](#leakage-audit)). After removing it and switching
   to a temporal holdout, the honest AUC is 0.685.
3. **A simple linear model beats gradient boosting here.** With ~32k rows and 11
   well-scaled features there is little nonlinear structure left to exploit, and
   the logistic model ranks players best while staying interpretable.
4. **The 0.5 threshold is not the product.** XGBoost's `scale_pos_weight` shifts
   its probabilities upward, so a fixed 0.5 cut-off produces poor accuracy (0.44)
   even though its ranking is respectable. This is exactly why the shortlist
   metric exists.

### Figures

| | |
|---|---|
| ![ROC curves](figures/roc-curves.png) | ![Precision-recall curves](figures/precision-recall-curves.png) |
| ![Model comparison](figures/model-comparison.png) | ![Feature importance](figures/feature-importance.png) |

---

## The problem

Bookmakers, fantasy-golf players and editorial teams all need to answer the same
question before an event: *who is likely to contend this week?* This project
frames that as a supervised classification task:

- **Observation:** one row per player per tournament (`player id` × `tournament id`).
- **Target:** `top10 = 1` if the player made the cut **and** finished 10th or better.
- **Constraint:** every feature must be computable *before* the first tee shot.
  No post-event statistics, no results from the same week.

The hard parts are not the model — they are the data engineering:

- **Rare event:** only 10.1% of rows are positive, and 7,684 rows have no
  strokes-gained data at all.
- **Panel structure:** a player appears many times, so rolling averages must stay
  inside each player's own history.
- **Chronology:** a random split lets the model learn from the same season it is
  tested on; a temporal split is the only honest simulation of forecasting.

---

## Dataset

| | |
|---|---|
| Source | [PGA Tour Golf Data (2015–2022)](https://www.kaggle.com/datasets/robikscube/pga-tour-golf-data-20152022), originally Advanced Sports Analytics |
| Licence | CC0: Public Domain |
| Rows | 36,864 player-tournament entries |
| Players / courses / events | 499 / 92 / 333 |
| Seasons | 2015–2022 (dates 2014-10-12 → 2022-06-05) |

The raw CSV is **not committed** to this repository (see
[`data/README.md`](data/README.md) for the one-minute download).

---

## Methodology

### 1. Target

```python
top10 = (made_cut == 1) & (pos <= 10)
```

`pos` is missing for players who missed the cut, so the `made_cut` condition is
explicit rather than implied by a null check.

### 2. Features (all point-in-time)

| Feature | Definition | Why it should help |
|---|---|---|
| `prev_sg_putt`, `prev_sg_arg`, `prev_sg_app`, `prev_sg_ott`, `prev_sg_t2g` | Mean strokes gained in each category over the player's **previous 5 events** | Current form; SG is already normalised for the field and the course |
| `course_sg_t2g` | Prior-10-event mean SG tee-to-green **at this specific course** | Course fit ("horses for courses") |
| `course_scoring` | Prior-10-event mean strokes per round at this course, relative to par | Comparable across 2- and 4-round events |
| `course_experience` | Number of previous appearances at the course | Experience effect, saturation expected |
| `player_top10_rate` | Share of the player's previous 20 events that were top-10 finishes | Direct, outcome-based measure of contending frequency |
| `purse` | Prize fund of the event | Proxy for field strength and event prestige |
| `is_no_cut` | Whether the event has a 36-hole cut | Some events have no cut, changing the base rate |

### 3. Validation design

```
seasons 2015–2021  ─────────────►  train (32,051 rows, 3-fold CV)
season 2022        ─────────────►  test  (3,627 rows, never seen)
```

Hyper-parameters are selected with `GridSearchCV` scored on **average precision**
(the area under the precision–recall curve), which is the appropriate summary for
a rare positive class. `RandomizedSearchCV` is not needed at this size.

### 4. Pipeline

```
mean imputation → standardisation → SMOTE (train folds only) → classifier
```

SMOTE lives **inside** the imbalanced-learn pipeline, so synthetic samples are
generated only from training folds and never contaminate validation. Three model
families are compared (logistic regression, random forest, XGBoost) plus a
majority-class baseline. An RBF SVM was also benchmarked in the coursework
version; it was competitive but never better than the linear model, and is
excluded from the default run because its O(n²) training time made the pipeline
impractical to reproduce.

---

## Leakage audit

This is the part of the project I would most want to discuss in an interview,
because the first version of this analysis was wrong in a way that looked great.

| Issue | What was wrong | Effect | Fix |
|---|---|---|---|
| **`hole_par`** | In this dataset `hole_par` = par × rounds played, so it silently encodes `made_cut` (players who miss the cut have `hole_par ≈ 144`) | The model could separate ~35% of rows before looking at any golf skill; the original notebook reports AUC 0.804 versus 0.685 after the fix | Removed from the feature set; scoring is normalised per round instead (`strokes / n_rounds`) |
| **Fantasy-sports columns** | `hole_DKP/FDP/SDP`, `streak_*`, `finish_*`, `total_*` are computed *after* the event | Direct leakage of the outcome | Dropped |
| **Random train/test split** | Test rows came from seasons the model had already seen | Optimistic estimate; not a forecast | Temporal holdout (2022 only) |
| **Group-wise rolling windows** | `groupby(...).shift(1).rolling(5)` applies the window across the whole column after shifting, so values bleed between players at group boundaries | A player's first appearance could inherit the previous player's form | Rolling computed inside each player/course group (`transform`) |
| **Current-event information in course features** | Course averages included the row being predicted | Lookahead | Explicit `shift(1)` before every rolling window, plus fallbacks that only use earlier events |

Two tests in [`tests/test_features.py`](tests/test_features.py) lock this down: one
asserts `hole_par` can never enter the model, the other asserts rolling features
do not cross player boundaries.

---

## Repository structure

```
pga-tour-top10-prediction/
├── src/pga_top10.py              # reproducible pipeline: features → models → metrics → figures
├── notebook/
│   └── pga_tour_top10_coursework_v1.ipynb   # original coursework version (kept for provenance)
├── tests/test_features.py        # leakage + feature-engineering guard tests
├── figures/                      # generated charts used in this README
├── results/                      # model_comparison.csv, metrics.json, 2022 predictions
├── data/README.md                # dataset download instructions (data itself is not committed)
├── requirements.txt
└── .github/workflows/tests.yml   # CI: runs the test suite on every push
```

---

## Quickstart

```bash
git clone https://github.com/WalBol/pga-tour-top10-prediction.git
cd pga-tour-top10-prediction
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Download the dataset (see [`data/README.md`](data/README.md)), then:

```bash
python -m src.pga_top10                 # full run: temporal split, figures, results
python -m src.pga_top10 --split random  # comparison with a random split
python -m src.pga_top10 --smoke         # 30-second end-to-end check
```

A full run takes roughly 3–6 minutes on a laptop CPU. Use `--smoke` for a
30-second sanity check.

### Snapshot of the output

```
rows=35,678 | top10 rate=10.1% | seasons=2015-2022
train=32,051 (10.2% positive) | test=3,627 (9.6% positive)
Logistic Regression: best={'classifier__C': 10.0} | cv AP=0.231 | 7.9s
Random Forest: best={'classifier__n_estimators': 200} | cv AP=0.199 | 42.8s
XGBoost: best={'classifier__learning_rate': 0.05, 'classifier__n_estimators': 200} | cv AP=0.180 | 11.4s
```

---

## Tests

```bash
pytest -q
```

The suite guards the two failure modes that would quietly break the project:

- `hole_par` can never become a feature (it encodes the target),
- rolling/course features never use the current event or another player's history,

plus the target definition and the temporal split. CI runs the same suite on every
push via GitHub Actions.

---

## Limitations

- **No official world ranking.** The dataset has no OWGR points or money-list
  position, which are the strongest publicly known predictors of a top-10 finish.
  Prior SG is a decent proxy but not a substitute.
- **7,684 rows lack strokes-gained data** (mostly early seasons). They are
  dropped rather than imputed, so the effective training window starts later than
  2015.
- **One holdout season** (2022, 32 events) makes the test estimate noisy: a few
  surprising events move the metrics by a percentage point or two.
- **Probabilities are not calibrated.** The model is used for *ranking*, not for
  claiming "this player has exactly a 23.4% chance".
- **SMOTE + a 0.5 threshold** is a blunt way to handle imbalance; the top-*k*
  shortlist framing is more faithful to how the prediction would be used.
- **Field strength is only proxied by prize money.** A proper model would model
  the field explicitly.

---

## What I would do next

1. Add OWGR / DataGolf rankings and a field-strength adjustment.
2. Replace the classifier with a **learning-to-rank** objective (e.g. LambdaRank
   per tournament), which optimises the shortlist directly.
3. Calibrate probabilities (isotonic / Platt) and compare against bookmaker odds
   to see whether the model adds information beyond the market.
4. Wrap the pipeline in a small Streamlit "this week's picks" app.

---

## Author

**Muhammad Hazrolizwan Bin Hamdan**
[GitHub](https://github.com/WalBol) · [LinkedIn](https://linkedin.com/in/hazrol-izwan-hamdan)

## Licence

Code: [MIT](LICENSE). Data: CC0, courtesy of the original Kaggle publisher.
