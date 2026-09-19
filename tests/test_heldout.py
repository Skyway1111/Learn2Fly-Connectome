"""The held-out ground truth's literature calls: one study's Yes or No, or no call at all."""

from __future__ import annotations

from learn2fly.build.build_heldout import required_call


def test_a_required_call_is_one_study_s_yes_or_no_and_a_contested_cell_is_neither() -> None:
    """Supp Table 2 col 5 as Shiu wrote it: Fdg carries Flood's Yes beside Shiu's No."""
    assert required_call("Yes (Shiu, Sterne et al., 2022)") is True
    assert required_call("Yes (Shiu, Sterne et al., 2022; 1 of 2 split-Gal4s)") is True
    assert required_call("No (Shiu, Sterne et al., 2022; Bract1 and Bract2 are assumed to have "
                         "identical phenotypes)") is False  # fmt: skip
    assert required_call("Yes (Flood et al., 2013) No  (Shiu, Sterne et al., 2022)") is None
    assert required_call("") is None
