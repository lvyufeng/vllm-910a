"""Synthetic report metadata, without full model parameters or activations."""

import json
import sys

import pytest

from tools import verify_cube_prefill as verify


def reports(root, *, layers=4, ba=False, chunks=(5,)):
    rows, cube = [], {}

    def add(name, shape, dtype="float16"):
        rows.append(dict(name=name, shape=shape, dtype="torch." + dtype, digest=f"{len(rows):032x}"))

    for c, n in enumerate(chunks):
        add(f"{c}.input_ids", [n], "int32")
        add(f"{c}.positions", [3, n], "int64")
        for i in range(40):
            tag = f"{c}.layer.{i}."
            gdn = i % 4 != 3
            for side in ("attn", "mlp"):
                for field, width in (("norm", 8192), ("down", 256), ("inject", 4)):
                    add(f"{tag}hc.{side}.{field}", [n, width])
            add(tag + "attn.input", [n, 2048])
            add(tag + ("in_proj_qkvz" if gdn else "qkv_proj"), [n, 1536])
            if gdn:
                add(tag + "in_proj_ba", [n, 8])
            add(tag + "attn.core", [n, 512])
            add(tag + "shared.input", [n, 2048])
            add(tag + "shared.gate_up", [n, 128])
            add(tag + "experts.ids", [n, 8], "int32")
            add(tag + "residual", [n, 8192])
            add(tag + "injection", [n, 4])
            if i < layers:
                for branch in ("attn", "mlp", "qkv", "shared", "ba"):
                    if branch == "ba" and not (gdn and ba):
                        continue
                    name = f"{i}.{branch}"
                    cube[name] = dict(
                        calls=chunks,
                        source="f" * 32,
                        split=[69] if name == "3.mlp" else [],
                        max_abs_to_fp64=[0.01] * len(chunks),
                    )
    add(f"{len(chunks) - 1}.head.input", [1, 2048])
    add(f"{len(chunks) - 1}.head.logits", [1, 248320])
    for t in (1, 2):
        folder = root / f"run-{t:03d}"
        folder.mkdir()
        if t == 2:
            for row in rows:
                row["baseline_digest"] = row["digest"]
        for rank in range(8):
            data = dict(rank=rank, chunks=chunks, cube=cube, rows=rows[:-1] if rank else rows)
            (folder / f"rank-{rank}.json").write_text(json.dumps(data))


def test_verify_190_controls_across_chunks(tmp_path):
    reports(tmp_path, layers=40, ba=True, chunks=(4, 1))
    summary = verify.audit(tmp_path, 40, True)
    assert summary["calls"] == 6080
    assert summary["calls_by_family"]["ba"] == 960
    assert summary["repeated_inputs"] == summary["distinct_inputs"] == 380
    assert all(run["byte_changed_sites"] == 0 for run in summary["runs"])
    with pytest.raises(ValueError, match="coverage"):
        verify.audit(tmp_path, 40, False)


@pytest.mark.parametrize(
    "bad,match",
    [
        ("operand", "Same input"),
        ("operand-shape", "reference"),
        ("weight", "Different weights"),
        ("link", "reference"),
        ("history", "prompt"),
        ("duplicate", "duplicated"),
        ("signed-zero", "Same input"),
        ("bad-count", "element count"),
        ("bad-rank", "exactly eight"),
    ],
)
def test_invalid_comparisons_fail_closed(tmp_path, bad, match):
    reports(tmp_path)
    p = tmp_path / "run-002/rank-1.json"
    data = json.loads(p.read_text())
    rows = {r["name"]: r for r in data["rows"]}
    projection = rows["0.layer.3.qkv_proj"]
    if bad == "operand":
        projection.update(changed=1, max_abs=1, digest="c" * 32)
    elif bad == "operand-shape":
        projection["shape"] = [5, 8]
    elif bad == "weight":
        data["cube"]["3.qkv"]["source"] = "c" * 32
    elif bad == "link":
        projection["baseline_digest"] = "c" * 32
    elif bad == "history":
        rows["0.input_ids"].update(changed=1, max_abs=1, digest="c" * 32)
    elif bad == "duplicate":
        for path in p.parent.glob("rank-*.json"):
            other = json.loads(path.read_text())
            other["rows"].insert(1, other["rows"][0])
            path.write_text(json.dumps(other))
        data["rows"].insert(1, data["rows"][0])
    elif bad == "signed-zero":
        projection.update(digest="c" * 32, changed=0)
    elif bad == "bad-count":
        projection.update(changed=10**7, max_abs=1, digest="c" * 32)
    elif bad == "bad-rank":
        (p.parent / "rank-8.json").write_text("{}")
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=match):
        verify.audit(tmp_path)


def test_cli_distinguishes_whole_model_drift_from_matching_controlled_outputs(tmp_path, monkeypatch, capsys):
    reports(tmp_path)
    monkeypatch.setattr(sys, "argv", ["verify_cube_prefill", str(tmp_path)])
    verify.main()
    assert json.loads(capsys.readouterr().out)["calls"] == 256
    p = tmp_path / "run-002/rank-0.json"
    data = json.loads(p.read_text())
    data["rows"][-1].update(digest="e" * 32, changed=1, max_abs=0.5)
    p.write_text(json.dumps(data))
    with pytest.raises(SystemExit) as error:
        verify.main()
    assert error.value.code == 1
    assert json.loads(capsys.readouterr().out)["runs"][1]["logits_max_abs"] == 0.5
    (tmp_path / "stray").write_text("{}")
    with pytest.raises(SystemExit) as error:
        verify.main()
    assert error.value.code == 2
