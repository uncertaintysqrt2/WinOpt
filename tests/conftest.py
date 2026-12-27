import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from winopt.gguf import write_gguf  # noqa: E402
from winopt.hardware import GPU, Hardware  # noqa: E402

MB = 1_000_000


def make_model(path, arch="llama", layers=4, embd=256, heads=8, kv_heads=2, vocab=1000, ctx=8192,
               experts=0, used=0, layer_mb=10, expert_mb=0, extra_meta=None, output=True, file_type=15):
    meta = {
        "general.architecture": arch,
        "general.name": f"test-{arch}",
        "general.file_type": file_type,
        f"{arch}.block_count": layers,
        f"{arch}.context_length": ctx,
        f"{arch}.embedding_length": embd,
        f"{arch}.attention.head_count": heads,
        f"{arch}.attention.head_count_kv": kv_heads,
        f"{arch}.vocab_size": vocab,
        "tokenizer.ggml.tokens": [f"t{i}" for i in range(5000)],  # long array: must be skipped
    }
    if experts:
        meta[f"{arch}.expert_count"] = experts
        meta[f"{arch}.expert_used_count"] = used
    meta.update(extra_meta or {})
    tensors = [("token_embd.weight", [embd, vocab], 12, 2 * MB)]
    if output:
        tensors.append(("output.weight", [embd, vocab], 14, 3 * MB))
    tensors.append(("output_norm.weight", [embd], 0, embd * 4))
    for i in range(layers):
        tensors.append((f"blk.{i}.attn_q.weight", [embd, embd], 12, layer_mb * MB))
        if experts:
            tensors.append((f"blk.{i}.ffn_up_exps.weight", [embd, 64, experts], 12, expert_mb * MB))
    write_gguf(path, meta, tensors)
    return Path(path)


@pytest.fixture
def tmp_model(tmp_path):
    def _f(name="m.gguf", **kw):
        return make_model(tmp_path / name, **kw)
    return _f


@pytest.fixture
def hw16():
    return Hardware(os="Windows 10", cpu_name="Test CPU", cpu_cores=8, cpu_threads=16, ram_total_gb=32,
                    ram_free_gb=20, ram_speed_mts=3200, ram_sticks=2,
                    gpus=[GPU(0, "NVIDIA GeForce RTX 5060 Ti", 15.93, 0.5, 15.43, "12.0", "610", 14001, 128)],
                    power_plan="High performance")


@pytest.fixture
def hw_nogpu(hw16):
    hw16.gpus = []
    return hw16
