"""Sound-speed calculation utilities.

The package intentionally avoids embedding project-specific preprocessing
paths. The function below is a compact UNESCO-style pressure/temperature/
salinity implementation suitable for reproducing the processing flow when
users download public GLORYS12 variables themselves.

Inputs are NumPy arrays or scalars:
    temperature_c: in-situ temperature in degree Celsius
    salinity_psu: practical salinity
    depth_m: depth in meters, used here as an approximate pressure proxy

For high-precision hydrographic work, users should ensure that the chosen
temperature and salinity definitions match the source product metadata.
"""

from __future__ import annotations

import numpy as np


def mackenzie_sound_speed(temperature_c, salinity_psu, depth_m):
    """Compute sound speed in seawater using the Mackenzie equation.

    This common empirical formula is valid for typical oceanographic ranges and
    returns sound speed in m/s.
    """
    t = np.asarray(temperature_c, dtype=np.float64)
    s = np.asarray(salinity_psu, dtype=np.float64)
    z = np.asarray(depth_m, dtype=np.float64)
    return (
        1448.96
        + 4.591 * t
        - 5.304e-2 * t**2
        + 2.374e-4 * t**3
        + 1.340 * (s - 35.0)
        + 1.630e-2 * z
        + 1.675e-7 * z**2
        - 1.025e-2 * t * (s - 35.0)
        - 7.139e-13 * t * z**3
    )


def compute_sound_speed_profile(temperature_profile_c, salinity_profile_psu, depth_m):
    """Return a depth-by-depth sound-speed profile in m/s."""
    temperature_profile_c = np.asarray(temperature_profile_c, dtype=np.float64)
    salinity_profile_psu = np.asarray(salinity_profile_psu, dtype=np.float64)
    depth_m = np.asarray(depth_m, dtype=np.float64)
    if temperature_profile_c.shape[0] != depth_m.shape[0]:
        raise ValueError("temperature_profile_c and depth_m must share the depth dimension.")
    if salinity_profile_psu.shape[0] != depth_m.shape[0]:
        raise ValueError("salinity_profile_psu and depth_m must share the depth dimension.")
    return mackenzie_sound_speed(temperature_profile_c, salinity_profile_psu, depth_m)

