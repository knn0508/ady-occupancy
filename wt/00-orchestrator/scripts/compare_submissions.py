"""Compare two submission files: max/mean abs diff and wRMSE-style rms difference (seed stability)."""
import sys
import numpy as np
import pandas as pd

a = pd.read_csv(sys.argv[1]).set_index("id")["occupancy"]
b = pd.read_csv(sys.argv[2]).set_index("id")["occupancy"].reindex(a.index)
d = (a - b).abs()
print(f"max {d.max():.6f} mean {d.mean():.6f} rms {np.sqrt((d**2).mean()):.6f}")
sys.exit(0 if d.max() < 0.002 else 1)
