import hashlib
import json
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


def test_a_bundle_digests_its_files_keeps_the_identity_lines_and_catches_a_change(
    tmp_path, monkeypatch
):
    """The manifest is the versioned side of an ignored result; `check` fails once a file moves."""
    monkeypatch.setattr(model_identity, "BUNDLES", tmp_path / "bundles")
    log = tmp_path / "result.log"
    log.write_text("model: revision=abc code=1 graph=2 rules=3\nrule: 4 {...}\nsome table\n")
    table = tmp_path / "result.parquet"
    table.write_bytes(b"\x00\x01")
    out = model_identity.bundle("result", [log, table], seeds=6)
    manifest = json.loads(out.read_text())
    assert manifest["seeds"] == 6
    assert manifest["identity"] == ["model: revision=abc code=1 graph=2 rules=3", "rule: 4 {...}"]
    assert set(manifest["files"]) == {log.as_posix(), table.as_posix()}
    assert manifest["files"][table.as_posix()] == hashlib.sha256(b"\x00\x01").hexdigest()
    assert "numpy" in manifest["environment"]
    assert model_identity.check("result") == []
    table.write_bytes(b"\x00\x02")
    assert model_identity.check("result") == [table.as_posix()]
