from dataclasses import replace

import lif
import model_identity


def test_identity_tracks_graph_parameters_and_live_rules(fan_in, monkeypatch):
    c = fan_in([10.0])
    p = lif.Params(gain=0.1)
    original = model_identity.identity(c, p)
    assert model_identity.identity(c, p) == original
    assert (
        model_identity.identity(c.blocked({"acetylcholine": 0.5}), p)["graph"] != original["graph"]
    )
    cells = c.neurons.copy()
    cells.loc[0, "type"] = "changed"
    assert model_identity.identity(replace(c, neurons=cells), p)["graph"] != original["graph"]
    assert model_identity.identity(c, replace(p, gain=0.2))["rules"] != original["rules"]
    assert model_identity.identity(c, p, settings={"tau_ms": 20})["rules"] != original["rules"]
    monkeypatch.setattr(lif, "ROUTES", {(("type", "a"), ("type", "b")): (0.5, 0.5)})
    assert model_identity.identity(c, p)["rules"] != original["rules"]


def test_identity_print_names_revision_graph_and_rules(fan_in, capsys):
    model_identity.print_identity(fan_in([1.0]), lif.Params(gain=0.1))
    line = capsys.readouterr().out
    assert line.startswith("model: revision=")
    assert all(f" {key}=" in line for key in ("code", "graph", "rules"))
