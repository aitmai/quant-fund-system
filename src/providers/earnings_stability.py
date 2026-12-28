import statistics
from typing import Optional, Sequence

WINDOW = 4


def relative_eps_variability(eps_history: Sequence[float]) -> Optional[float]:
    """Stdev of the last 4 EPS values divided by their mean absolute value.

    Dividing by the mean absolute value (not the mean) keeps the result
    meaningful for companies with losses. Lower means steadier earnings.
    """
    window = list(eps_history)[-WINDOW:]
    if len(window) < 2:
        return None
    scale = statistics.fmean(abs(v) for v in window)
    if scale == 0:
        return None
    return statistics.pstdev(window) / scale
