"""Reading stored ideal lap times (numpy only). They are solved by ideal.py, which needs numba and scipy."""
import numpy as np

GRIPS = (1.06, 0.95, 0.86, 0.80, 0.74, 0.70)                      # lap times are stored at these tyre grips
W_PTS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
BEST_GRIP = (1.06, 0.88, 0.82, 0.77, 0.72, 0.70)                  # best compound at each track wetness (race/weather.py)


def lap_at(times, wet):
    """Ideal lap at a track wetness, on the best tyre for it."""
    return np.interp(-np.interp(wet, W_PTS, BEST_GRIP), [-g for g in GRIPS], times)
