from winopt.gguf import read_gguf
from winopt.model import KV_BYTES, from_gguf

MB = 1_000_000


def test_reads_metadata_and_skips_long_arrays(tmp_model):
    p = tmp_model()
    g = read_gguf(p)
    assert g.arch == "llama"
    assert g.arch_key("block_count") == 4
    assert int(g.get("tokenizer.ggml.tokens")) == 5000      # kept as a length only
    assert len(g.tensors) == 3 + 4 + 1  # + end marker


def test_tensor_sizes_come_from_offsets(tmp_model):
    p = tmp_model(layer_mb=10)
    g = read_gguf(p)
    sizes = {t.name: t.nbytes for t in g.tensors}
    # sizes are padded to 32 bytes; the 10 MB layers stay ~10 MB
    assert abs(sizes["blk.0.attn_q.weight"] - 10 * MB) < 64
    assert g.data_offset % 32 == 0


def test_dense_model_info(tmp_model):
    m = from_gguf(tmp_model(layers=4, layer_mb=10))
    assert m.n_layers == 4 and not m.is_moe
    assert m.quant == "Q4_K_M"
    assert len(m.layer_dense_bytes) == 4 and sum(m.layer_expert_bytes) == 0
    assert m.n_head_kv == [2] * 4
    assert m.key_len == 256 // 8


def test_moe_model_info(tmp_model):
    m = from_gguf(tmp_model(experts=8, used=2, expert_mb=50))
    assert m.is_moe and m.n_experts == 8 and m.n_experts_used == 2
    assert abs(m.layer_expert_bytes[0] - 50 * MB) < 64
    assert m.max_expert_tensor_bytes >= 50 * MB
    assert m.active_params_b < m.params_b


def test_kv_cache_math(tmp_model):
    m = from_gguf(tmp_model(layers=4, embd=256, heads=8, kv_heads=2))
    # 4 layers * 2 kv heads * (32 + 32) dims * 2 bytes * 1024 tokens
    assert m.kv_bytes(1024) == 4 * 2 * 64 * 2 * 1024
    assert m.kv_bytes(1024, "q8_0", "q8_0") < m.kv_bytes(1024) * 0.6
    assert m.kv_bytes(1024, layers=[0, 1]) == m.kv_bytes(1024) // 2


def test_hybrid_model_only_counts_attention_layers(tmp_model):
    m = from_gguf(tmp_model(arch="qwen35", layers=8, extra_meta={
        "qwen35.full_attention_interval": 4, "qwen35.ssm.state_size": 16, "qwen35.ssm.inner_size": 64,
        "qwen35.ssm.conv_kernel": 4, "qwen35.ssm.group_count": 2}))
    assert m.recurrent_layers == 6
    assert sum(1 for x in m.n_head_kv if x) == 2
    assert m.recurrent_state_bytes > 0


def test_sliding_window_layers(tmp_model):
    m = from_gguf(tmp_model(arch="gpt-oss", layers=4, extra_meta={"gpt-oss.attention.sliding_window": 128}))
    assert m.swa_layers == 2
    # at long context the SWA layers stay small
    assert m.kv_bytes(65536) < from_gguf(tmp_model(name="b.gguf", arch="llama", layers=4)).kv_bytes(65536)


def test_tied_embeddings(tmp_model):
    m = from_gguf(tmp_model(output=False))
    assert m.tied_embeddings
    assert m.output_bytes >= m.embd_bytes


def test_kv_types_known():
    assert KV_BYTES["f16"] == 2 and KV_BYTES["q8_0"] < 1.1
