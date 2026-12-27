from winopt import techniques
from winopt.bench import parse_log
from winopt.launch import command_line, ollama_modelfile, server_args, write_bat
from winopt.model import from_gguf
from winopt.planner import make_plan


def _plan(tmp_model, hw, **kw):
    return make_plan(from_gguf(tmp_model(**kw)), hw)


def test_server_args_all_gpu(tmp_model, hw16):
    a = server_args(_plan(tmp_model, hw16), port=8099)
    s = " ".join(a)
    assert "-ngl 999" in s and "-fa on" in s and "--port 8099" in s and "--parallel 1" in s
    assert "--n-cpu-moe" not in s


def test_server_args_moe(tmp_model, hw16):
    p = _plan(tmp_model, hw16, layers=20, layer_mb=20, experts=16, used=2, expert_mb=1000, ctx=32768)
    s = " ".join(server_args(p))
    assert f"--n-cpu-moe {p.settings.n_cpu_moe}" in s and "-t 8" in s


def test_command_quotes_paths_with_spaces():
    assert command_line(r"C:\my dir\llama-server.exe", ["-m", r"D:\GPU OPTIMIZER\x.gguf"]).count('"') == 4


def test_bat_file(tmp_model, hw16, tmp_path):
    p = _plan(tmp_model, hw16)
    out = write_bat(p, tmp_path / "x.bat", r"C:\tools\llama.cpp\llama-server.exe", env={"GGML_CUDA_GRAPH_OPT": "1"})
    text = out.read_text()
    assert text.startswith("@echo off") and "chcp 65001" in text and '"%LLAMA_SERVER%" -m' in text and "GGML_CUDA_GRAPH_OPT=1" in text
    assert r'cd /d "%~dp0\.."' in text
    # Model path in the .bat is absolute, so double-clicking from launchers\ still works.
    assert str(p.model.path.resolve()) in text
    assert b"\r\n" in out.read_bytes() and b"\r\r\n" not in out.read_bytes()


def test_ollama_modelfile(tmp_model, hw16):
    o = ollama_modelfile(_plan(tmp_model, hw16))
    assert "PARAMETER num_ctx" in o["modelfile"] and o["env"]["OLLAMA_FLASH_ATTENTION"] == "1"


def test_ollama_moe_uses_layer_split(tmp_model, hw16):
    p = _plan(tmp_model, hw16, layers=20, layer_mb=20, experts=16, used=2, expert_mb=1000, ctx=32768)
    o = ollama_modelfile(p)
    assert o["note"] and "num_gpu" in o["modelfile"]


def test_techniques_reflect_plan(tmp_model, hw16):
    p = _plan(tmp_model, hw16, layers=20, layer_mb=20, experts=16, used=2, expert_mb=1000, ctx=32768)
    v = {x.id: x for x in techniques.evaluate(p, hw16)}
    assert v["cmoe"].status == "USED" and v["flash_attention"].status == "USED"
    assert v["mtp"].status == "NO"
    assert len(v) >= 20


def test_parse_log():
    log = ("load_tensors: offloaded 49/49 layers to GPU\nload_tensors: CUDA0 model buffer size = 11000.50 MiB\n"
           "llama_kv_cache: size = 1632.00 MiB (32768 cells)\nsched_reserve: CUDA0 compute buffer size = 300.0 MiB\n")
    f = parse_log(log)
    assert f["offloaded"] == "49/49" and f["gpu_model_buffer_mib"] == "11000.5" and f["kv_cache_mib"] == "1632.0"
