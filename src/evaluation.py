import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import DAYTIME_GHI_THRESHOLD


def _scores(actual, predicted):
    if len(actual) == 0:
        return {"MAE": None, "RMSE": None, "R2": None}
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)) if len(actual) > 1 else None,
    }


def regression_metrics(actual, predicted):
    """All-hours scores plus daytime-only scores (night hours are trivially ~0)."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    day = actual > DAYTIME_GHI_THRESHOLD
    out = _scores(actual, predicted)
    out.update({f"daytime_{k}": v for k, v in _scores(actual[day], predicted[day]).items()})
    return out


if __name__ == "__main__":
    # Self-check: perfect prediction scores zero error; night hours are excluded from daytime scores.
    a = np.array([0, 0, 100, 500, 800.0])
    m = regression_metrics(a, a)
    assert m["MAE"] == 0 and m["daytime_R2"] == 1.0
    m = regression_metrics(a, a + np.array([50, 50, 0, 0, 0]))
    assert m["MAE"] == 20 and m["daytime_MAE"] == 0
    print("evaluation self-check passed")
