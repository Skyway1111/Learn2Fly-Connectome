import numpy as np

from learn2fly.build import build_kazama
from learn2fly.core import lif
from learn2fly.mushroom_body import kenyon, pathway


def test_an_arm_moves_only_the_kc_thresholds_and_restores_every_row(full) -> None:
    p = lif.Params(gain=lif.NETWORK_GAIN)
    before = lif.operating_point(full, p)
    kc = np.concatenate(list(kenyon.kcs(full).values()))
    with pathway.operating_point(True, 4.0):  # noqa: FBT003 - ARMS' row
        rest, v_th, reset, _ = lif.operating_point(full, p)
        for name, idx in kenyon.kcs(full).items():
            assert np.allclose(rest[idx], kenyon.INADA_HOLD_MV)
            assert np.allclose(v_th[idx], pathway.INADA_TH[name] + 4.0)
            assert np.allclose(reset[idx], before[2][idx])
        other = np.ones(full.n, bool)
        other[kc] = False
        assert (v_th[other] == before[1][other]).all()
    after = lif.operating_point(full, p)
    assert all(np.allclose(a, b) for a, b in zip(before, after, strict=True))


def test_runs_are_the_centres_of_consecutive_set_indices() -> None:
    on = np.array([0, 1, 1, 1, 0, 0, 1, 0, 1, 1], bool)
    assert build_kazama.runs(on) == [2.0, 6.0, 8.5]
    assert [r.size for r in build_kazama.spans(on)] == [3, 1, 2]
