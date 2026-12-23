# Lab 12: Hourly bike demand planner

## User and decision
A bicycle rental operator decides, before a given hour, whether to arrange extra bicycles.

- **Estimate:** rentals in that hour (Linear Regression).
- **Alert:** will rentals reach **100 or more**? This assumes a scenario in which 100 bicycles are available per hour.
- **Cost of errors:** a missed shortage loses rentals and customers, while an unnecessary delivery costs one trip. A missed shortage is treated as worse.

## Data
[UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (Fanaee-T, 2013, CC BY 4.0), `hour.csv`: Capital Bikeshare, Washington, D.C., 2011–2012. Place it at `data/hour.csv`.

| Input | Unit |
|---|---|
| hour | 0–23 |
| weekday | 0 = Sunday to 6 = Saturday |
| month | 1–12 |
| weather | code 1 (clear) to 4 (severe) |
| temp_c | °C, converted from the scaled column: `temp * 47 - 8` |
| humidity_pct | %, converted: `hum * 100` |
| holiday | 0 or 1 |

Target: `cnt` (rentals per hour). Excluded: `instant`, `dteday` (identifiers, used only for ordering), `casual` and `registered` (they add up to `cnt`, so they leak the answer), and `cnt` itself.

## Pandas findings
- 17,379 rows, 17 columns; no missing values and no duplicated rows, with or without the ID.
- 22 rows record 0% humidity. This is physically implausible, so the value is set to missing and imputed from the training median. The rows are kept because their rental counts are valid.
- Rows before and after cleaning: 17,379 and 17,379.

## Split
Time order, because the site predicts future hours. No shuffling, so no random seed is needed for the split (models use seed 42).

| Part | Rows | Dates | Below cutoff | At or above |
|---|---|---|---|---|
| Train | 10,427 | 2011-01-01 to 2012-03-15 | 4,884 | 5,543 |
| Validation | 3,476 | 2012-03-15 to 2012-08-07 | 1,015 | 2,461 |
| Test | 3,476 | 2012-08-07 to 2012-12-31 | 1,111 | 2,365 |

The split is by row, so a boundary day can appear in two parts, at different hours.

**Pattern used for features:** in the training rows, mean rentals are 5 at 4 a.m., 276 at 8 a.m. and 352 at 5 p.m. The relationship is not a straight line, so hour is one-hot encoded. The alert rate is 53% on ordinary days and 43% on holidays, so the holiday flag is included.

## Regression (validation)
| Model | MAE (rentals per hour) |
|---|---|
| Median baseline (always 110) | 199.6 |
| Linear Regression | 114.6 |

## Classifier comparison (validation)
Primary metric, chosen before comparing: **F2**, which weights recall above precision. All use `class_weight="balanced"`.

| Classifier | Key settings | F2 | Recall | Precision | Missed | False alerts |
|---|---|---|---|---|---|---|
| Logistic Regression | C=1 | 0.907 | 0.892 | 0.971 | 265 | 65 |
| Decision Tree | depth 10, leaf 20 | 0.926 | 0.921 | 0.945 | 195 | 132 |
| **Random Forest** | 200 trees, leaf 5 | **0.926** | 0.914 | 0.975 | 212 | 57 |
| SVM | RBF, C=1 | 0.914 | 0.898 | 0.987 | 252 | 30 |

**Choice: Random Forest.** It is effectively tied with the Decision Tree on F2 (higher only beyond the third decimal). Compared with the tree it misses 17 more shortages but raises 75 fewer false alerts. If one missed shortage cost more than about 4.4 unnecessary deliveries, the Decision Tree would be the better choice.

## Test results (final pipelines, evaluated once)
- Linear Regression MAE: **116.6** (baseline 188.7)
- Random Forest: **F2 0.891**, recall 0.874, precision 0.969

| | Predicted no alert | Predicted alert |
|---|---|---|
| **Actually below 100** | 1044 | 67 |
| **Actually 100 or more** | 299 | 2066 |

## Run
```
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```
Stop with Ctrl+C. `python verify.py` prints the direct predictions below.

## Documented checks
All use clear weather and no holiday.

| Case | Inputs (hour, day, month, °C, %) | Expected | Actual on website | Direct Python |
|---|---|---|---|---|
| Below cutoff | 10, Sunday, January, 5, 60 | No alert | 89, no alert | 89.29, 0 |
| At or above | 17, Wednesday, June, 26, 50 | Alert | 404, alert | 404.22, 1 |
| Invalid | hour = 25 | Error naming the field, no result | "Hour of day: must be from 0 to 23." | not run |
| Disagreement | 0, Wednesday, June, 26, 50 | Both outputs shown | 122, no alert, explanation | 122.09, 0 |

## Limitations
- At midnight in June the estimate (122) is above the cutoff while the classifier says no alert. The operator should check recent midnight rentals before acting.
- Linear Regression can predict below zero (3 a.m., January: -29.9). The website shows 0.
- The average error (about 117) is larger than the cutoff itself, so the estimate is only a rough planning figure. Demand grew from 2011 to 2012, which a time split exposes.
- Counts are citywide rentals, not stock at one station, and recorded rentals may understate demand when bikes ran out.

## Screenshots
Add three from your browser to `screenshots/`:

![Below cutoff](screenshots/below.png)
![Above cutoff](screenshots/above.png)
![Invalid entry](screenshots/invalid.png)
