"""The fixed-point comparison rejects changed reads, including missing values."""

import numpy as np
import pandas as pd
import pytest

from learn2fly.validation import gpu_probe


@pytest.mark.parametrize("changed", [np.nan, 1.00001])
def test_read_comparison_rejects_drift_and_missing_values(changed: float) -> None:
    ref = pd.DataFrame({"read": [1.0, np.nan]})
    assert gpu_probe.agree(ref, ref)[0]
    assert not gpu_probe.agree(ref, pd.DataFrame({"read": [changed, np.nan]}))[0]
