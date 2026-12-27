"""Any-GGUF and portable-install behaviour, using synthetic headers only."""
from pathlib import Path

from winopt import config
from winopt.gguf import write_gguf
from winopt.hardware import GPU, Hardware, detect_other_gpus, vram_budget_gb
from winopt.launch import server_args
from winopt.model import from_gguf, find_mmproj
from winopt.planner import make_plan
from winopt.setup_server import detect_kind, pick_assets


def test_unknown_architecture_and_missing_keys(tmp_path):
    # A brand-new architecture, no block_count / head count. Must not crash.
    path = tmp_path / "weird.gguf"
    write_gguf(path, {"general.architecture": "brand-new-net", "general.name": "weird"},
               [("token_embd.weight", [256, 100], 12, 1000),
                ("blk.0.attn_q.weight", [256, 256], 12, 2000),
                ("blk.1.attn_q.weight", [256, 256], 12, 2000)])
    m = from_gguf(path)
    assert m.arch == "brand-new-net"
    assert m.n_layers == 2
    assert m.n_embd == 256
    assert m.n_ctx_train == 4096
    assert m.notes  # explained the missing header fields


def test_unknown_quant_type_does_not_crash(tmp_model):
    m = from_gguf(tmp_model(file_type=1234, extra_meta={"general.file_type": 1234}))
    # file_type 1234 is not in the table; we still get a label and a plan
    assert "1234" in m.quant or "newer" in m.quant.lower() or m.main_tensor_type


def test_moe_detected_from_tensors_without_expert_count(tmp_path):
    path = tmp_path / "silent-moe.gguf"
    write_gguf(path, {
        "general.architecture": "custommoe",
        "custommoe.block_count": 2,
        "custommoe.embedding_length": 128,
        "custommoe.attention.head_count": 4,
        "custommoe.context_length": 2048,
    }, [
        ("token_embd.weight", [128, 100], 12, 500),
        ("blk.0.attn_q.weight", [128, 128], 12, 500),
        ("blk.0.ffn_up_exps.weight", [8, 128, 64], 12, 4000),
        ("blk.1.attn_q.weight", [128, 128], 12, 500),
        ("blk.1.ffn_up_exps.weight", [8, 128, 64], 12, 4000),
    ])
    m = from_gguf(path)
    assert m.is_moe and m.n_experts >= 2
    assert sum(m.layer_expert_bytes) > 0


def test_tiny_model_is_listed(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    # far under the old 50 MB skip
    write_gguf(models / "tiny.gguf", {"general.architecture": "llama", "llama.block_count": 1,
                                     "llama.embedding_length": 64, "llama.attention.head_count": 2,
                                     "llama.context_length": 128},
               [("token_embd.weight", [64, 32], 0, 200), ("blk.0.attn_q.weight", [64, 64], 0, 200)])
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "winopt.json")
    found = config.list_models({"model_dirs": ["models"]})
    assert len(found) == 1 and found[0].name == "tiny.gguf"


def test_split_gguf_lists_only_first_part_and_sums_size(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    a = models / "big-00001-of-00002.gguf"
    b = models / "big-00002-of-00002.gguf"
    write_gguf(a, {"general.architecture": "llama", "general.name": "big",
                   "llama.block_count": 2, "llama.embedding_length": 64,
                   "llama.attention.head_count": 2, "llama.context_length": 128},
               [("token_embd.weight", [64, 32], 0, 1000), ("blk.0.attn_q.weight", [64, 64], 0, 2000)])
    write_gguf(b, {"general.architecture": "llama", "llama.block_count": 2,
                   "llama.embedding_length": 64, "llama.attention.head_count": 2,
                   "llama.context_length": 128},
               [("blk.1.attn_q.weight", [64, 64], 0, 3000)])
    monkeypatch.setattr(config, "ROOT", tmp_path)
    found = config.list_models({"model_dirs": [str(models)]})
    assert [f.name for f in found] == ["big-00001-of-00002.gguf"]
    m = from_gguf(found[0])
    assert m.file_size == a.stat().st_size + b.stat().st_size
    assert m.n_layers == 2
    assert m.layer_dense_bytes[1] > 0  # tensors from part 2 were merged


def test_mmproj_is_paired_and_not_listed(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    write_gguf(models / "vision-chat-Q4_K_M.gguf",
               {"general.architecture": "llama", "llama.block_count": 1,
                "llama.embedding_length": 64, "llama.attention.head_count": 2,
                "llama.context_length": 128},
               [("token_embd.weight", [64, 32], 0, 200), ("blk.0.attn_q.weight", [64, 64], 0, 200)])
    write_gguf(models / "mmproj-vision-chat-f16.gguf",
               {"general.architecture": "clip", "clip.block_count": 1},
               [("v.block.0.weight", [64, 64], 1, 200)])
    monkeypatch.setattr(config, "ROOT", tmp_path)
    found = config.list_models({"model_dirs": [str(models)]})
    assert len(found) == 1 and "mmproj" not in found[0].name.lower()
    m = from_gguf(found[0])
    assert m.mmproj_path and "mmproj" in m.mmproj_path.name.lower()
    # launcher should pass --mmproj
    hw = Hardware(os="Windows", cpu_name="t", cpu_cores=4, cpu_threads=8, ram_total_gb=16,
                  ram_free_gb=8, ram_speed_mts=3200, ram_sticks=2,
                  gpus=[GPU(0, "NVIDIA GeForce RTX 5060 Ti", 15.93, 0.5, 15.43, "12.0", "610", 14001, 128,
                            vendor="nvidia", backend="cuda")])
    args = " ".join(server_args(make_plan(m, hw)))
    assert "--mmproj" in args and "mmproj-vision-chat-f16.gguf" in args


def test_non_ascii_and_spaces_in_path(tmp_path):
    folder = tmp_path / "模型 folder"
    folder.mkdir()
    path = folder / "my model.gguf"
    write_gguf(path, {"general.architecture": "llama", "llama.block_count": 1,
                      "llama.embedding_length": 32, "llama.attention.head_count": 2,
                      "llama.context_length": 128, "general.name": "spaced"},
               [("token_embd.weight", [32, 16], 0, 100), ("blk.0.attn_q.weight", [32, 32], 0, 100)])
    m = from_gguf(path)
    assert m.name == "spaced" and m.n_layers == 1
    from winopt.launch import command_line
    line = command_line(r"C:\Program Files\llama.cpp\llama-server.exe", ["-m", str(path)])
    assert line.count('"') >= 4


def test_find_server_order(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "winopt.json")
    monkeypatch.delenv("WINOPT_LLAMA_SERVER", raising=False)
    bundled = tmp_path / "llama.cpp" / "llama-server.exe"
    bundled.parent.mkdir()
    bundled.write_bytes(b"x")
    cfg_exe = tmp_path / "from-config.exe"
    cfg_exe.write_bytes(b"x")
    env_exe = tmp_path / "from-env.exe"
    env_exe.write_bytes(b"x")
    override = tmp_path / "from-override.exe"
    override.write_bytes(b"x")

    # bundled only
    assert config.find_llama_server({"llama_server": ""}) == bundled

    # config beats bundled
    assert config.find_llama_server({"llama_server": str(cfg_exe)}) == cfg_exe

    # env is after config
    monkeypatch.setenv("WINOPT_LLAMA_SERVER", str(env_exe))
    assert config.find_llama_server({"llama_server": str(cfg_exe)}) == cfg_exe
    assert config.find_llama_server({"llama_server": ""}) == env_exe

    # override wins
    assert config.find_llama_server({"llama_server": str(cfg_exe)}, override=str(override)) == override


def test_find_server_searches_system_locations(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path / "winopt")
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "winopt" / "winopt.json")
    monkeypatch.delenv("WINOPT_LLAMA_SERVER", raising=False)
    monkeypatch.delenv("LLAMA_CPP_PATH", raising=False)
    (tmp_path / "winopt").mkdir()
    # A llama.cpp install somewhere else on the PC (e.g. another drive).
    elsewhere = tmp_path / "elsewhere" / "llama.cpp"
    elsewhere.mkdir(parents=True)
    exe = elsewhere / "llama-server.exe"
    exe.write_bytes(b"x")
    monkeypatch.setattr(config, "_system_server_folders", lambda: [elsewhere])
    assert config.find_llama_server({"llama_server": ""}) == exe.resolve()
    assert "install locations on this PC" in config.missing_server_message()


def test_missing_server_message_has_releases_link():
    msg = config.missing_server_message()
    assert "github.com" in msg and "llama.cpp" in msg and "Vulkan" in msg and "setup" in msg


def test_other_gpu_detected_without_nvidia():
    gpus = detect_other_gpus([
        {"name": "AMD Radeon RX 7800 XT", "ram": 16 * 1024 ** 3},  # may be truncated by uint32; still named
        {"name": "Microsoft Basic Display Adapter", "ram": 0},
    ])
    assert len(gpus) == 1 and gpus[0].vendor == "amd" and gpus[0].backend == "vulkan"


def test_unknown_vram_is_cpu_plan_unless_override(tmp_model):
    m = from_gguf(tmp_model())
    hw = Hardware(os="Windows", cpu_name="t", cpu_cores=8, cpu_threads=16, ram_total_gb=32,
                  ram_free_gb=20, ram_speed_mts=3200, ram_sticks=2,
                  gpus=[GPU(0, "Intel Arc A770", 0.0, 0.0, 0.0, vendor="intel", backend="vulkan")])
    assert vram_budget_gb(hw)[0] == 0.0
    p = make_plan(m, hw)
    assert p.placement == "cpu-only" and p.settings.ngl == 0 and p.settings.flash_attn == "auto"
    p2 = make_plan(m, hw, vram_gb=8)
    assert p2.placement == "all-gpu"


def test_setup_picks_cuda_and_runtime():
    assets = [
        {"name": "llama-b12599-bin-win-cuda-12.4-x64.zip", "browser_download_url": "http://x/12"},
        {"name": "llama-b12599-bin-win-cuda-13.5-x64.zip", "browser_download_url": "http://x/13"},
        {"name": "cudart-llama-bin-win-cuda-13.5-x64.zip", "browser_download_url": "http://x/rt13"},
        {"name": "llama-b12599-bin-win-vulkan-x64.zip", "browser_download_url": "http://x/vk"},
        {"name": "llama-b12599-bin-win-cpu-x64.zip", "browser_download_url": "http://x/cpu"},
    ]
    hw = Hardware(os="Windows", cpu_name="t", cpu_cores=8, cpu_threads=16, ram_total_gb=32,
                  ram_free_gb=20, ram_speed_mts=None, ram_sticks=None,
                  gpus=[GPU(0, "NVIDIA GeForce RTX 5060 Ti", 15.93, 0, 15.9, vendor="nvidia", backend="cuda")],
                  cuda_driver_version="13.5")
    chosen = pick_assets(assets, "cuda", hw)
    names = [a["name"] for a in chosen]
    assert names[0].endswith("cuda-13.5-x64.zip")
    assert any(n.startswith("cudart") for n in names)
    assert pick_assets(assets, "vulkan", hw)[0]["name"].endswith("vulkan-x64.zip")
    assert detect_kind(hw, None) == "cuda"


def test_list_skips_later_split_and_mmproj_in_subfolder(tmp_path, monkeypatch):
    root_models = tmp_path / "models" / "sub"
    root_models.mkdir(parents=True)
    write_gguf(root_models / "chat.gguf", {"general.architecture": "llama", "llama.block_count": 1,
                                           "llama.embedding_length": 16, "llama.attention.head_count": 2,
                                           "llama.context_length": 64},
               [("token_embd.weight", [16, 8], 0, 50)])
    write_gguf(root_models / "mmproj-chat.gguf", {"general.architecture": "clip"},
               [("v.weight", [16, 16], 1, 50)])
    monkeypatch.setattr(config, "ROOT", tmp_path)
    found = config.list_models({"model_dirs": ["models"]})
    assert [f.name for f in found] == ["chat.gguf"]
