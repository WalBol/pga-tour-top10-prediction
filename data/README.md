# Data

The pipeline expects one file:

```
data/PgaTourData.csv
```

## Download

1. Open the Kaggle dataset **PGA Tour Golf Data (2015–2022)**:
   <https://www.kaggle.com/datasets/robikscube/pga-tour-golf-data-20152022>
2. Download `ASA All PGA Raw Data - Tourn Level.csv` (7.9 MB).
3. Rename it to `PgaTourData.csv` and place it in this folder.

Alternatively, point the pipeline at the file directly:

```bash
python -m src.pga_top10 --data "C:/path/to/ASA All PGA Raw Data - Tourn Level.csv"
# or
set PGA_DATA_PATH=C:\path\to\PgaTourData.csv   # Windows
export PGA_DATA_PATH=/path/to/PgaTourData.csv  # macOS / Linux
```

## Provenance and licence

- Original source: Advanced Sports Analytics (PGA raw data), collected by
  Rob Mulla and published on Kaggle.
- Licence: **CC0: Public Domain** (as listed on Kaggle), which is why the file
  is not mirrored here — download it from the original listing.
- Coverage: 36,864 player-tournament rows, 499 players, 92 courses, seasons
  2015–2022 (dates 2014-10-12 to 2022-06-05).

## Key columns used

| Column | Meaning |
|---|---|
| `player id`, `player` | Player identifier and name |
| `tournament id`, `course`, `date`, `season`, `purse` | Event context |
| `strokes`, `n_rounds`, `hole_par` | Scoring (see the leakage note in the README) |
| `made_cut`, `pos` | Outcomes used to build the target |
| `sg_putt`, `sg_arg`, `sg_app`, `sg_ott`, `sg_t2g` | Strokes gained by category |

The `hole_DKP/FDP/SDP` and `streak_*`/`finish_*`/`total_*` columns are fantasy
sports scores computed *after* the event. They are excluded — using them would
leak the result.
