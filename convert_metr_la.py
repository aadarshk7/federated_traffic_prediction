"""Convert the DCRNN metr-la.h5 file (old pandas HDF5 format) into metr_la.npz.

Usage: python convert_metr_la.py metr-la.h5 metr_la.npz
Reads the file with h5py directly, so it works with any pandas version.
"""

import sys
import h5py
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
with h5py.File(src, "r") as f:
    g = f["df"]
    speed = g["block0_values"][:].astype("float32")  # (34272, 207) mph, 0 = missing
    time = g["axis1"][:].astype("int64")  # nanosecond timestamps
    sensors = np.array([c.decode() for c in g["axis0"][:]])  # sensor IDs
np.savez(dst, speed=speed, time=time, sensors=sensors)
print(
    f"saved {dst}: {speed.shape[0]} time steps x {speed.shape[1]} sensors, "
    f"{(speed == 0).mean() * 100:.2f}% missing"
)
