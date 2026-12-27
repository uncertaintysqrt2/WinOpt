from winopt.model import GB, from_gguf
from winopt.planner import Settings, estimate_memory, make_plan


def test_small_model_all_on_gpu(tmp_model, hw16):
    m = from_gguf(tmp_model(layers=4, layer_mb=100, ctx=32768))
    p = make_plan(m, hw16)
    assert p.placement == "all-gpu"
    assert p.settings.ngl > m.n_layers
    assert p.settings.ctx == 32768
    assert p.memory.gpu_total / GB <= p.budget_gb


def test_user_context_respected(tmp_model, hw16):
    m = from_gguf(tmp_model(ctx=32768))
    p = make_plan(m, hw16, ctx=4096)
    assert p.settings.ctx == 4096


def test_big_moe_offloads_only_experts(tmp_model, hw16):
    m = from_gguf(tmp_model(layers=20, layer_mb=20, experts=16, used=2, expert_mb=1000, ctx=32768))
    p = make_plan(m, hw16)
    assert p.placement == "moe-offload"
    assert 0 < p.settings.n_cpu_moe < m.n_layers
    assert p.settings.ngl > m.n_layers
    assert p.settings.threads == 8
    assert p.memory.gpu_total / GB <= p.budget_gb
    # one fewer expert layer in RAM would not fit
    s = Settings(**{**p.settings.__dict__, "n_cpu_moe": p.settings.n_cpu_moe - 1})
    assert estimate_memory(m, s).gpu_total / GB > p.budget_gb


def test_big_dense_splits_layers(tmp_model, hw16):
    m = from_gguf(tmp_model(layers=30, layer_mb=900, ctx=8192))
    p = make_plan(m, hw16)
    assert p.placement == "partial-layers"
    assert 0 < p.settings.ngl < 30


def test_no_gpu_is_cpu_only(tmp_model, hw_nogpu):
    m = from_gguf(tmp_model())
    p = make_plan(m, hw_nogpu)
    assert p.placement == "cpu-only" and p.settings.ngl == 0


def test_vram_override(tmp_model, hw16):
    m = from_gguf(tmp_model(layers=10, layer_mb=500))
    assert make_plan(m, hw16, vram_gb=2.0).placement == "partial-layers"


def test_mtp_ignored_without_heads(tmp_model, hw16):
    m = from_gguf(tmp_model())
    p = make_plan(m, hw16, spec="mtp")
    assert p.settings.spec is None and p.warnings


def test_speed_estimate_drops_when_offloading(tmp_model, hw16):
    m = from_gguf(tmp_model(layers=20, layer_mb=20, experts=16, used=2, expert_mb=1000, ctx=32768))
    p_off = make_plan(m, hw16)
    p_all = make_plan(m, hw16, vram_gb=40)
    assert p_all.est_tokens_per_s > p_off.est_tokens_per_s

def _moe_mtp(tmp_model, mtp=True):
    extra = {"llama.nextn_predict_layers": 1} if mtp else None
    return tmp_model(layers=20, layer_mb=20, experts=16, used=2, expert_mb=1000, ctx=32768, extra_meta=extra)


def test_mtp_plan_replans_placement(tmp_model, hw16):
    m = from_gguf(_moe_mtp(tmp_model))
    assert m.has_mtp
    base = make_plan(m, hw16)
    p = make_plan(m, hw16, spec="mtp")
    assert p.settings.spec == "mtp" and p.settings.spec_n_max == 3
    assert p.settings.n_cpu_moe >= base.settings.n_cpu_moe     # MTP's ~1.2 GB pushes experts to RAM
    assert p.memory.gpu_total / GB <= p.budget_gb
    s = Settings(**{**base.settings.__dict__, "spec": "mtp"})
    assert estimate_memory(m, s).gpu_total - estimate_memory(m, base.settings).gpu_total == int(1.2 * GB)
