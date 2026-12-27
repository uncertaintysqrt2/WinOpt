import json
import os
from pathlib import Path

import pytest

from winopt import cli, hardware


def test_analyze_json(tmp_model, capsys):
    p = tmp_model(experts=8, used=2, expert_mb=5)
    assert cli.main(["analyze", str(p), "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["moe"]["experts"] == 8 and d["layers"] == 4


def test_recommend_json(tmp_model, hw16, monkeypatch, capsys):
    monkeypatch.setattr(hardware, "detect", lambda *a, **k: hw16)
    p = tmp_model()
    assert cli.main(["recommend", str(p), "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["placement"] == "all-gpu" and "-ngl 999" in d["command"]


def test_recommend_text_and_bat(tmp_model, hw16, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(hardware, "detect", lambda *a, **k: hw16)
    p = tmp_model()
    bat = tmp_path / "l.bat"
    assert cli.main(["recommend", str(p), "--bat", str(bat)]) == 0
    out = capsys.readouterr().out
    assert "Recommended settings" in out and bat.exists()


def test_missing_model_is_friendly(capsys, monkeypatch):
    monkeypatch.setattr("winopt.model.ollama_blob_path", lambda name: None)
    assert cli.main(["analyze", "Z:\\nope\\missing.gguf"]) == 2
    assert "ERROR" in capsys.readouterr().out


def _real_model_dir():
    env = os.environ.get("WINOPT_REAL_MODELS")
    if env:
        return Path(env)
    from winopt import config
    d = config.ROOT / "models"
    return d if d.is_dir() else Path("__missing__")


@pytest.mark.skipif(not any(_real_model_dir().rglob("*.gguf")), reason="no real models in models/")
def test_real_models_parse():
    from winopt.model import from_gguf
    from winopt.config import is_mmproj, is_primary_split
    found = 0
    for f in _real_model_dir().rglob("*.gguf"):
        if is_mmproj(f) or not is_primary_split(f):
            continue
        m = from_gguf(f)
        assert m.n_layers > 0 and m.params > 0
        found += 1
        if found >= 8:
            break
    assert found > 0


def _fake(label, fresh, copy, pp, est_gb, used_gb, loaded=True):
    from types import SimpleNamespace
    from winopt.bench import BenchResult
    from winopt.model import GB
    r = BenchResult(label=label, args=[], loaded=loaded, gen_tps_fresh=fresh, gen_tps_copy=copy, prompt_tps=pp,
                    vram_before_gb=0.0, vram_used_gb=used_gb)
    p2 = SimpleNamespace(memory=SimpleNamespace(gpu_total=est_gb * GB))
    return (label, None, {}, r, p2)


def test_pick_best_rules(capsys):
    res = [
        _fake("recommended", 60.0, 56.7, 988, 15.22, 15.25),
        _fake("too full", 65.8, 61.4, 295, 15.90, 15.66),       # estimate over the limit -> rejected
        _fake("slow prompt", 61.0, 50.0, 400, 14.0, 14.0),      # prompt reading < 60% of best -> rejected
        _fake("ngram", 60.3, 83.1, 982, 15.22, 15.25),          # same speed, much faster on repeated code
        _fake("failed", None, None, None, 1, 1, loaded=False),
    ]
    best = cli.pick_best(res, 15.93)
    assert best[0] == "ngram"


def test_overrides(tmp_model, hw16, monkeypatch, capsys):
    monkeypatch.setattr(hardware, "detect", lambda *a, **k: hw16)
    p = tmp_model(layers=20, layer_mb=20, experts=16, used=2, expert_mb=1000, ctx=32768)
    assert cli.main(["recommend", str(p), "--n-cpu-moe", "3", "--ub", "1024", "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["settings"]["n_cpu_moe"] == 3 and "--n-cpu-moe 3" in d["command"] and "-ub 1024" in d["command"]
    assert any("by hand" in w for w in d["warnings"])


def _mtp_plan(tmp_model, hw16, mtp=True):
    from winopt.model import from_gguf
    from winopt.planner import make_plan
    extra = {"llama.nextn_predict_layers": 1} if mtp else None
    p = tmp_model(layers=20, layer_mb=20, experts=16, used=2, expert_mb=1000, ctx=32768, extra_meta=extra)
    return make_plan(from_gguf(p), hw16)


def test_tune_adds_mtp_candidates(tmp_model, hw16):
    plan = _mtp_plan(tmp_model, hw16)
    assert plan.placement == "moe-offload"
    v = cli._variants(plan)
    mtp = [x for x in v if x[1].spec == "mtp"]
    assert {x[1].spec_n_max for x in mtp} >= {1, 2, 3}
    for _, st, env in mtp:
        assert st.n_cpu_moe >= plan.settings.n_cpu_moe and st.moe_cache_mib == 0
    assert not any(x[1].spec == "ngram" and x[1].spec_n_max for x in v)   # never MTP+ngram
    assert not any(x[1].spec == "mtp" and x[1].moe_cache_mib for x in v)  # never MTP+expert cache
    from winopt.launch import server_args
    a = server_args(__import__("dataclasses").replace(plan, settings=mtp[0][1]))
    assert "--spec-type" in a and "draft-mtp" in a and "--spec-draft-n-max" in a
    assert "--draft-max" not in a


def test_tune_no_mtp_flag_and_no_heads(tmp_model, hw16):
    plan = _mtp_plan(tmp_model, hw16)
    assert not any(x[1].spec == "mtp" for x in cli._variants(plan, allow_mtp=False))
    plain = _mtp_plan(tmp_model, hw16, mtp=False)
    assert [x[0] for x in cli._variants(plain)] == [x[0] for x in cli._variants(plain, allow_mtp=False)]
    assert not any(x[1].spec == "mtp" for x in cli._variants(plain))


def _fake_mtp(label, fresh, copy, pp, est_gb, used_gb, n=3):
    from winopt.planner import Settings
    r = _fake(label, fresh, copy, pp, est_gb, used_gb)
    return (label, Settings(ctx=4096, spec="mtp", spec_n_max=n), {}, r[3], r[4])


def test_pick_best_mtp_tradeoff(capsys):
    base = _fake("recommended", 83.2, 82.4, 1000, 14.0, 14.0)
    # +37% code, -11% new text: wins on the average and stays above 85% of new text
    win = _fake_mtp("mtp3", 74.0, 113.1, 900, 14.5, 14.6)
    assert cli.pick_best([base, win], 15.93)[0] == "mtp3"
    # -20% new text: below the new-text floor, non-MTP stays
    lose = _fake_mtp("mtp3", 66.0, 130.0, 900, 14.5, 14.6)
    assert cli.pick_best([base, lose], 15.93)[0] == "recommended"
    # fills the card: rejected whatever it scores
    full = _fake_mtp("mtp3", 80.0, 125.0, 900, 14.5, 15.8)
    assert cli.pick_best([base, full], 15.93)[0] == "recommended"
    # no MTP results -> unchanged behaviour
    assert cli.pick_best([base], 15.93)[0] == "recommended"
    best, plain, mtp = cli._choose([base, win], 15.93)
    t = cli._mtp_tradeoff(best, plain, mtp, [base, win])
    assert t["code_change_pct"] > 30 and t["new_text_change_pct"] < -5 and t["chosen"] == "mtp3"
