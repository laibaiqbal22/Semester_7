"""Direct Python predictions for the documented checks, to compare with the website."""
from pathlib import Path

import joblib
import pandas as pd

bundle = joblib.load(Path(__file__).parent / "model" / "models.joblib")
# weekday: 0 = Sunday. weather: 1 = clear or partly cloudy.
checks = {
    "below cutoff": [10, 0, 1, 1, 5, 60, 0],
    "above cutoff": [17, 3, 6, 1, 26, 50, 0],
    "models disagree": [0, 3, 6, 1, 26, 50, 0],
    "negative estimate": [3, 2, 1, 1, 2, 70, 0],
}
columns = ["hour", "weekday", "month", "weather", "temp_c", "humidity_pct", "holiday"]
for name, values in checks.items():
    row = pd.DataFrame([values], columns=columns)[bundle["features"]]
    print(f"{name}: estimate={bundle['regressor'].predict(row)[0]:.2f} "
          f"alert={int(bundle['classifier'].predict(row)[0])}")
