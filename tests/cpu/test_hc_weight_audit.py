"""CPU-only range checks. No checkpoint code, engine or device is needed."""

import json

import pytest
import torch
from safetensors.torch import save_file

from tools import audit_hc_weights_910a as audit


def test_single_shift_fails_but_two_bands_restore_the_outlier():
    w = torch.zeros((260, 8192), dtype=torch.bfloat16)
    w[69, :3] = torch.tensor([1.0, -(2**-33), 2**-14])
    w[259, 0] = 2**-25
    before = w.clone()
    result = audit.inspect_site(w)
    assert torch.equal(w, before)
    assert result["bad_rows"] == [69]
    assert result["direct_loss"] == 2
    assert result["shift"] == result["band_exponents"] == [0, 19]
    assert result["bands_exact"] and result["min_nonzero"] == 2**-33
    w[69, 1] = 2**-40
    result = audit.inspect_site(w)
    assert not result["bands_exact"] and result["bad_rows"] == [69]


def test_empty_and_bad_matrices_are_not_conflated():
    w = torch.zeros((260, 8192), dtype=torch.bfloat16)
    result = audit.inspect_site(w)
    assert result["bad_rows"] == [] and result["bands_exact"]
    assert result["direct_loss"] == 0 and result["min_nonzero"] is None
    json.dumps(result, allow_nan=False)
    for bad in (w[:256], w.half(), w[:, :-1]):
        with pytest.raises(ValueError, match="BF16"):
            audit.inspect_site(bad)
    w[259, 8191] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        audit.inspect_site(w)


def test_load_merged_weight_from_separate_safetensors(tmp_path):
    prefix = "model.language_model.layers.3.mlp_hyper_connection."
    index = {}
    for i, (part, rows) in enumerate(audit.PARTS):
        key = prefix + part + ".weight"
        name = f"part-{i}.safetensors"
        save_file({key: torch.full((rows, 8192), i, dtype=torch.bfloat16)}, tmp_path / name)
        index[key] = name
    paths = list(audit._paths(index, 3, "mlp"))
    weight = audit._load(tmp_path, paths)
    assert weight.shape == (260, 8192) and weight.dtype == torch.bfloat16
    assert weight[:256].eq(0).all() and weight[256:].eq(1).all()
    key, _, n = paths[1]
    save_file({key: torch.ones((n, 8192), dtype=torch.half)}, tmp_path / "wrong.safetensors")
    with pytest.raises(ValueError, match="BF16"):
        audit._load(tmp_path, [(key, "wrong.safetensors", n)])


@pytest.mark.parametrize("invalid", [None, "../other.safetensors", "/other.safetensors", "a.bin"])
def test_incomplete_target_index_rejected_before_reading_weights(tmp_path, monkeypatch, invalid):
    index = {
        f"model.language_model.layers.{i}.{b}_hyper_connection.{part}.weight": "shard.safetensors"
        for i in range(40)
        for b in audit.BRANCHES
        for part, _ in audit.PARTS
    }
    index["mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"] = "unused.bin"
    path = tmp_path / "model.safetensors.index.json"
    path.write_text(json.dumps({"weight_map": index}))
    seen = []
    monkeypatch.setattr(audit, "_load", lambda root, paths: seen.extend(paths))
    monkeypatch.setattr(audit, "inspect_site", lambda w: dict(direct_loss=1, bad_rows=[], bands_exact=True))
    rows = audit.audit(tmp_path)
    assert len(seen) == 160 and all(name == "shard.safetensors" for _, name, _ in seen)
    rows[7]["bad_rows"] = [69]
    assert audit.summarize(rows) == dict(
        sites=80, direct_loss=80, direct_exact=0, scaled_exact=79, rejected={"3.mlp": [69]}, two_band_exact=80
    )
    with pytest.raises(ValueError, match="distinct"):
        audit.summarize(rows[:-1] + rows[:1])
    seen.clear()
    index["model.language_model.layers.39.mlp_hyper_connection.block_inject_weight.weight"] = invalid
    path.write_text(json.dumps({"weight_map": index}))
    with pytest.raises(ValueError, match="local shard"):
        audit.audit(tmp_path)
    assert not seen
