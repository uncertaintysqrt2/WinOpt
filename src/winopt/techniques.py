"""The speed-up catalogue from llm_optimizer, checked against a real plan.

llm_optimizer listed 25 techniques and marked almost all of them "applicable"
for every model. Here each one is judged against the actual model file, the
hardware and the chosen settings, and gets one of these labels:

  USED     - already in the generated command
  TRY      - available on this setup; add the flag and check it with `bench`
  ADVICE   - something you can do outside WinOpt
  NO       - does not apply here (with the reason)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .hardware import Hardware
from .model import GB
from .planner import Plan


@dataclass
class Verdict:
    id: str
    name: str
    status: str
    why: str
    flag: str = ""


def evaluate(plan: Plan, hw: Hardware) -> List[Verdict]:
    m, s = plan.model, plan.settings
    v: List[Verdict] = []
    add = lambda *a, **k: v.append(Verdict(*a, **k))  # noqa: E731
    fits = plan.placement == "all-gpu"

    # --- Fewer bytes -------------------------------------------------------
    if fits:
        add("right_size", "Right-size the model / pick the quant", "USED",
            f"{m.quant} ({m.bits_per_weight:.1f} bits per weight) fits fully on the GPU.")
    else:
        target_gb = max(0.5, plan.budget_gb - (plan.memory.kv_gpu + plan.memory.compute_gpu + plan.memory.overhead_gpu) / GB)
        bpw = target_gb * GB * 8 / max(m.params, 1)
        add("right_size", "Right-size the model / pick the quant", "ADVICE",
            f"This file does not fit in VRAM. A version of about {target_gb:.1f} GB (~{bpw:.1f} bits per weight, "
            f"e.g. {'IQ3_XXS/Q3_K_S' if bpw < 3.6 else 'IQ4_XS/Q4_K_S'}) would fit fully and run faster.")
    add("smarter_quants", "Use smarter quants (imatrix / dynamic / QAT)", "USED" if m.imatrix else "ADVICE",
        "This file was made with an importance matrix." if m.imatrix else
        "No importance-matrix data in this file. imatrix / 'UD-' / QAT versions of the same size are usually more accurate.")
    if m.is_moe:
        add("moe_choose", "Mixture-of-experts model", "USED",
            f"Only {m.n_experts_used} of {m.n_experts} experts run per token (~{m.active_params_b:.1f}B of "
            f"{m.params_b:.1f}B weights), so it is fast for its size.")
        if s.n_cpu_moe:
            add("cmoe", "Move experts to system RAM", "USED",
                f"--n-cpu-moe {s.n_cpu_moe}: only the experts of {s.n_cpu_moe} layers go to RAM. "
                "llm_optimizer used -cmoe, which moves ALL experts and is slower than needed.",
                f"--n-cpu-moe {s.n_cpu_moe}")
            add("cache_experts", "Cache popular experts in VRAM", "TRY",
                "This llama.cpp build has --moe-cache-mib, which keeps recently used RAM experts on the GPU. "
                "It needs spare VRAM, so it trades against --n-cpu-moe. On this RTX 5060 Ti it made "
                "Qwen3-Coder-30B and GLM-4.7-Flash about 2x SLOWER, so it is not used by default; bench --tune re-checks it.",
                "--moe-cache-mib 1024")
        else:
            add("cmoe", "Move experts to system RAM", "NO", "Not needed: the whole model fits on the GPU.")
            add("cache_experts", "Cache popular experts in VRAM", "NO", "Not needed: all experts are already on the GPU.")
    else:
        add("moe_choose", "Mixture-of-experts model", "NO",
            "Dense model: every weight is read for every token. A MoE model of similar quality is often faster.")
        add("cmoe", "Move experts to system RAM", "NO", "Only for mixture-of-experts models.")
        add("cache_experts", "Cache popular experts in VRAM", "NO", "Only for mixture-of-experts models.")
    add("long_context_model", "Model built for long context", "USED" if (m.mla or m.recurrent_layers or m.swa_layers or (max(m.n_head_kv or [0]) < m.n_head)) else "NO",
        f"Attention type: {m.attention_kind}. KV cache: {m.kv_bytes(1024) / 1024 ** 2:.0f} MB per 1,000 tokens at f16.")

    # --- KV cache ----------------------------------------------------------
    add("kv_budget", "Budget for the KV cache", "USED",
        f"KV cache for {s.ctx} tokens = {plan.memory.kv_gpu / GB:.2f} GB on the GPU, counted in the plan.")
    if s.kv_k != "f16":
        add("kv_quant", "Quantize the KV cache", "USED",
            f"-ctk {s.kv_k} -ctv {s.kv_v}: halves KV memory, quality loss is very small.", f"-ctk {s.kv_k} -ctv {s.kv_v}")
    else:
        add("kv_quant", "Quantize the KV cache", "NO" if fits else "TRY",
            "Not needed: full-precision KV already fits." if fits else "Could free VRAM for more layers.",
            "-ctk q8_0 -ctv q8_0")
    add("trim_context", "Trim context and parallel slots", "USED",
        f"-c {s.ctx} --parallel {s.parallel}. Without --parallel, llama-server may open several slots and split the context.",
        f"-c {s.ctx} --parallel {s.parallel}")
    add("prompt_cache", "Prompt caching", "USED",
        "llama-server reuses the cached prompt of the previous request by default (cache_prompt, --cache-ram).")
    add("batch", "Batching for many users", "NO", "One user; extra slots would only cost memory.")

    # --- Fewer passes (speculative decoding) ----------------------------------
    if s.spec == "ngram":
        add("ngram_spec", "N-gram speculation", "USED", "In the command.", "--spec-type ngram-mod")
    else:
        add("ngram_spec", "N-gram speculation", "TRY",
            "Free: guesses tokens from text already in the chat. Helps when the model repeats code (edits, refactors) "
            "and costs nothing on new text, but it depends on the model. Measured here on repeated code: DeepSeek-R1-Qwen3-8B "
            "48 -> 347 tok/s, gpt-oss-20b 122 -> 236, Qwen3-Coder-30B 57 -> 83, but GLM-4.7-Flash 61 -> 52 (slower). "
            "Add --spec ngram and check with bench." + (" Hybrid model: support may be limited." if m.recurrent_layers else ""),
            "--spec-type ngram-mod")
    if m.has_mtp:
        add("mtp", "Multi-token prediction heads", "USED" if s.spec == "mtp" else "TRY",
            "The file contains MTP heads. 'bench --tune' tries it automatically (draft lengths 3, 2, 1, with experts "
            "moved to RAM to make room for its ~1.2 GB) and reports new-text and code speed side by side; "
            "use --no-mtp to skip it.", "--spec-type draft-mtp --spec-draft-n-max 3")
    else:
        add("mtp", "Multi-token prediction heads", "NO",
            "This file has no MTP heads (llm_optimizer guessed this from the model name; WinOpt checks the file).")
    if s.spec == "draft":
        add("draft_model", "Small draft model", "USED", f"-md {s.draft_model}")
    elif m.params_b < 4:
        add("draft_model", "Small draft model", "NO", "The model is already small; a draft model would not pay off.")
    else:
        add("draft_model", "Small draft model", "TRY",
            "Needs a tiny model of the same family (same tokenizer), e.g. a 0.6B-1.7B sibling. Use --draft file.gguf"
            + (" It also needs VRAM, which this setup does not have spare." if not fits else ""),
            "-md draft.gguf -ngld 999")
    add("tune_spec", "Tune speculation", "TRY" if s.spec else "NO",
        "Compare draft lengths with bench." if s.spec else "Only once speculation is on.")

    # --- Faster paths -----------------------------------------------------------
    add("flash_attention", "FlashAttention", "USED" if s.flash_attn == "on" else "NO",
        "-fa on (also required for a quantized V cache)." if s.flash_attn == "on" else "CPU-only run.", "-fa on")
    add("gpu_offload", "Keep layers on the GPU", "USED" if fits else "USED",
        "All layers on the GPU (-ngl 999)." if fits else plan.describe_placement())
    if s.threads:
        add("threads_batch", "Threads and batch size", "USED",
            f"-t {s.threads} (physical cores) because part of the model runs on the CPU; prompt batch -ub {s.ubatch}.",
            f"-t {s.threads} -ub {s.ubatch}")
    else:
        add("threads_batch", "Threads and batch size", "USED" if s.ubatch != 512 else "NO",
            f"Prompt batch -ub {s.ubatch}. Threads barely matter when everything is on the GPU.")
    add("right_kernels", "CUDA graph optimisation", "TRY",
        "Set GGML_CUDA_GRAPH_OPT=1 before starting llama-server; bench --tune measures it.", "set GGML_CUDA_GRAPH_OPT=1")
    add("build_llama_cpp", "Use a current llama.cpp build", "ADVICE",
        "Official CUDA release builds already include your GPU; rebuilding from source rarely adds much on Windows.")
    add("specialised_engine", "Specialised engines (ik_llama.cpp etc.)", "ADVICE",
        "Can be faster for some MoE models but need building from source. Not handled by WinOpt.")
    add("pick_runtime", "Pick the runtime", "USED",
        "llama-server gives full control (expert offload etc.). Ollama is supported with --runtime ollama but cannot do expert offload.")
    plan_name = (hw.power_plan or "").lower()
    add("ram_speed", "RAM speed and power plan", "USED" if ("high" in plan_name or "ultimate" in plan_name) else "ADVICE",
        f"Power plan: {hw.power_plan or 'unknown'}. RAM: {hw.ram_speed_mts or '?'} MT/s x {hw.ram_sticks or '?'} sticks "
        f"(~{hw.ram_bandwidth_gbs or '?'} GB/s)."
        + (" RAM speed matters a lot when experts or layers live in RAM; check XMP/EXPO is on in the BIOS." if not fits else ""))
    add("measure", "Measure, don't guess", "TRY", "Run: winopt bench <model> (add --tune to try variants).")
    return v
