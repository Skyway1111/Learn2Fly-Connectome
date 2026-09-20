"""Artificial boundary events must not count as biological network firing."""
from unittest.mock import patch

import numpy as np
import pandas as pd

from learn2fly.core import connectome, lif
from learn2fly.validation import propagation

c = connectome.Connectome(np.zeros(3, np.int64), np.array([], np.int32), np.array([], np.float32),
    pd.DataFrame({"bodyId": [1, -1], "type": ["EPG", "boundary_EPG"],
                  "class": ["CX", "boundary"], "nt": ["acetylcholine"]*2}), np.ones(2))
record = lif.Spikes(np.array([1900., 1901.]), np.array([1, 1], np.int32), 2)
with patch.object(propagation, "TYPES", {"E-PG": (["EPG"], "high")}), \
     patch.object(propagation.model_identity, "print_identity"), \
     patch.object(propagation.parallel, "run_many", return_value=[record]):
    got = propagation.predict(c, lif.Params(.0565), ["E-PG"], (1,), [0])
print(got.to_string(index=False))
assert got.net_hz.eq(0).all(), "synthetic source spikes entered the biological readout"
print("Boundary-only spikes produce zero biological network rate.")
