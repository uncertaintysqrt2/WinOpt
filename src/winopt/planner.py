"""Choose llama.cpp settings for a model on this hardware.

The planner works out, in bytes, what has to live in VRAM for a given set of
settings (weights of the layers on the GPU, KV cache, compute buffers) and
searches for the fastest settings that fit:

1. Whole model on the GPU, with the largest sensible context (f16 KV first,
   then 8-bit KV).
2. If it does not fit and the model is a mixture-of-experts: keep everything
   on the GPU except the expert weights of the first N layers
   (--n-cpu-moe N), with N as small as possible.
3. If it is a dense model: put as many layers on the GPU as fit (-ngl N).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Dict, List, Optional

from .hardware import Hardware, vram_budget_gb
from .model import GB, ModelInfo

MB = 1024 ** 2
CUDA_OVERHEAD = 160 * MB      # CUDA context etc. per process (measured ~140 MiB on an RTX 5060 Ti)
AUTO_CTX_LADDER = [131072, 65536, 32768, 16384, 8192, 4096]
MTP_VRAM_GB = 1.2             # extra GPU memory MTP speculation needs (measured: peak 15.2 vs 13.97 GB, same placement, Qwen3.6-35B-A3B)
MTP_DEFAULT_N_MAX = 3         # --spec-draft-n-max; 3 was usually best in measurements


@dataclass
class Settings:
    ctx: int
    kv_k: str = "f16"
    kv_v: str = "f16"
    ngl: int = 999                 # layers on GPU; >= n_layers + 1 means all (+ output)
    n_cpu_moe: int = 0
    ubatch: int = 512
    batch: int = 2048
    threads: Optional[int] = None
    flash_attn: str = "on"
    parallel: int = 1
    spec: Optional[str] = None     # None | "ngram" | "mtp" | "draft"
    spec_n_max: int = 0            # MTP only: --spec-draft-n-max (0 = default, 3)
    draft_model: Optional[str] = None
    moe_cache_mib: int = 0


@dataclass
class MemoryEstimate:
    weights_gpu: float
    kv_gpu: float
    compute_gpu: float
    overhead_gpu: float
    weights_ram: float
    kv_ram: float

    @property
    def gpu_total(self) -> float:
        return self.weights_gpu + self.kv_gpu + self.compute_gpu + self.overhead_gpu

    @property
    def ram_total(self) -> float:
        return self.weights_ram + self.kv_ram

    def as_gb(self) -> Dict[str, float]:
        d = {k: round(v / GB, 2) for k, v in asdict(self).items()}
        d["gpu_total"] = round(self.gpu_total / GB, 2)
        d["ram_total"] = round(self.ram_total / GB, 2)
        return d


@dataclass
class Plan:
    model: ModelInfo
    settings: Settings
    memory: MemoryEstimate
    budget_gb: float
    budget_reason: str
    placement: str                 # "all-gpu" | "moe-offload" | "partial-layers" | "cpu-only"
    est_tokens_per_s: Optional[float]
    max_ctx_all_gpu: Optional[int]
    notes: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def gpu_layers(self) -> int:
        return min(self.settings.ngl, self.model.n_layers)

    def describe_placement(self) -> str:
        m, s = self.model, self.settings
        if self.placement == "all-gpu":
            return "Everything on the graphics card (fastest)."
        if self.placement == "moe-offload":
            return (f"All layers on the graphics card, except the expert weights of the first {s.n_cpu_moe} "
                    f"of {m.n_layers} layers, which stay in system RAM (--n-cpu-moe {s.n_cpu_moe}).")
        if self.placement == "partial-layers":
            if self.gpu_layers >= m.n_layers:
                return (f"All {m.n_layers} layers on the graphics card; only the output layer stays on the CPU "
                        f"(-ngl {s.ngl}) to make room.")
            return (f"{self.gpu_layers} of {m.n_layers} layers on the graphics card, the other "
                    f"{m.n_layers - self.gpu_layers} on the CPU (-ngl {s.ngl}).")
        return "CPU only (no usable GPU)."


# ---------------------------------------------------------------------------
# Memory model
# ---------------------------------------------------------------------------

def estimate_memory(m: ModelInfo, s: Settings) -> MemoryEstimate:
    L = m.n_layers
    n_gpu = max(0, min(s.ngl, L))
    gpu_layers = list(range(L - n_gpu, L))
    gpu_set = set(gpu_layers)
    output_on_gpu = s.ngl > L

    def _b(lst, i):
        return lst[i] if i < len(lst) else 0

    w_gpu = 0.0
    w_ram = float(m.embd_bytes)  # token embeddings always stay in RAM
    any_expert_cpu = False
    for i in range(L):
        d, e = _b(m.layer_dense_bytes, i), _b(m.layer_expert_bytes, i)
        if i in gpu_set:
            w_gpu += d
            if i < s.n_cpu_moe:
                w_ram += e
                any_expert_cpu = any_expert_cpu or e > 0
            else:
                w_gpu += e
        else:
            w_ram += d + e
            any_expert_cpu = any_expert_cpu or e > 0
    if output_on_gpu:
        w_gpu += m.output_bytes
    else:
        w_ram += m.output_bytes

    kv_gpu = m.kv_bytes(s.ctx, s.kv_k, s.kv_v, s.parallel, s.ubatch, layers=gpu_layers) if gpu_layers else 0
    cpu_layers = [i for i in range(L) if i not in gpu_set]
    kv_ram = m.kv_bytes(s.ctx, s.kv_k, s.kv_v, s.parallel, s.ubatch, layers=cpu_layers) if cpu_layers else 0
    if gpu_layers and cpu_layers:
        kv_ram -= m.recurrent_state_bytes * s.parallel  # counted once, on the GPU side

    if n_gpu == 0 and not output_on_gpu:
        compute = 0.0
        overhead = 0.0
    else:
        # Calibrated against llama.cpp b12529 "CUDA0 compute buffer size" on 5 models.
        compute = s.ubatch * m.n_embd * 72.0 + 32 * MB
        if m.recurrent_layers:
            compute += s.ubatch * m.n_embd * 48.0
        if any_expert_cpu and s.ubatch >= 32:
            # big prompt batches copy one expert tensor at a time to the GPU
            compute += m.max_expert_tensor_bytes
        overhead = CUDA_OVERHEAD
    if s.spec == "draft" and s.draft_model:
        overhead += 1.0 * GB  # rough allowance; the draft model size is added by the caller
    if s.spec == "mtp":
        overhead += int(MTP_VRAM_GB * GB)  # MTP draft context + its compute buffers
    if s.moe_cache_mib:
        overhead += s.moe_cache_mib * 1024 * 1024
    return MemoryEstimate(w_gpu, kv_gpu, compute, overhead, w_ram, kv_ram)


def estimate_speed(m: ModelInfo, s: Settings, hw: Hardware) -> Optional[float]:
    """Very rough generation speed (tokens/s) from memory bandwidth."""
    g = hw.gpu
    gpu_bw = (g.bandwidth_gbs if g and g.bandwidth_gbs else 300.0) * 1e9 * 0.88
    ram_bw = (hw.ram_bandwidth_gbs or 40.0) * 1e9 * 0.6
    L = m.n_layers
    n_gpu = max(0, min(s.ngl, L)) if g else 0
    frac = (m.n_experts_used / m.n_experts) if m.is_moe and m.n_experts else 1.0
    gpu_b = cpu_b = 0.0
    for i in range(L):
        on_gpu = i >= L - n_gpu
        d, e = (m.layer_dense_bytes[i] if i < len(m.layer_dense_bytes) else 0),                (m.layer_expert_bytes[i] if i < len(m.layer_expert_bytes) else 0) * frac
        if on_gpu:
            gpu_b += d
            if i < s.n_cpu_moe:
                cpu_b += e
            else:
                gpu_b += e
        else:
            cpu_b += d + e
    if g and s.ngl > L:
        gpu_b += m.output_bytes
    else:
        cpu_b += m.output_bytes
    t = gpu_b / gpu_bw + cpu_b / ram_bw + 0.0012 + (0.004 if cpu_b else 0.0)
    return round(1.0 / t, 1)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def _all_gpu(m: ModelInfo, ctx: int, kv: str, ub: int = 512, parallel: int = 1) -> Settings:
    return Settings(ctx=ctx, kv_k=kv, kv_v=kv, ngl=999, ubatch=ub, batch=max(2048, ub), parallel=parallel)


def make_plan(m: ModelInfo, hw: Hardware, ctx: Optional[int] = None, kv: Optional[str] = None,
              parallel: int = 1, spec: Optional[str] = None, draft_model: Optional[str] = None,
              vram_gb: Optional[float] = None, reserve_gb: float = 0.6,
              plan_as_if_free: Optional[bool] = None) -> Plan:
    notes: List[str] = []
    warns: List[str] = []
    if vram_gb is not None:
        budget_gb, why = vram_gb, "set by you (--vram)"
    else:
        budget_gb, why = vram_budget_gb(hw, reserve_gb, plan_as_if_free)
    budget = budget_gb * GB
    native = m.n_ctx_train or 4096

    if ctx is not None and ctx > native:
        warns.append(f"You asked for {ctx} tokens of context but the model was trained for {native}; "
                     "quality may drop past that.")
    kv_choices = [kv] if kv else ["f16", "q8_0"]

    # --spec mtp needs ~1.2 GB more VRAM, so plan the placement with that included.
    mtp_requested = spec == "mtp" and m.has_mtp

    def fits(s: Settings) -> bool:
        if mtp_requested:
            s = replace(s, spec="mtp")
        return estimate_memory(m, s).gpu_total <= budget

    # Largest context that fits fully on the GPU (information for the user)
    max_ctx_all_gpu = None
    for c in sorted({min(x, native) for x in AUTO_CTX_LADDER + [native]}, reverse=True):
        if fits(_all_gpu(m, c, kv_choices[-1], parallel=parallel)):
            max_ctx_all_gpu = c
            break

    chosen: Optional[Settings] = None
    if hw.gpu is None or budget <= 0:
        c = ctx or min(native, 8192)
        s = Settings(ctx=c, kv_k=kv or "f16", kv_v=kv or "f16", ngl=0, threads=hw.cpu_cores,
                     flash_attn="auto", parallel=parallel)
        mem = estimate_memory(m, s)
        return _finish(m, hw, s, mem, budget_gb, why, "cpu-only", max_ctx_all_gpu, notes, warns, spec, draft_model)

    # 1) whole model on the GPU
    if ctx:
        candidates = [(ctx, k) for k in kv_choices]
    else:
        ladder = sorted({c for c in AUTO_CTX_LADDER if c <= native} | ({native} if native <= 131072 else set()),
                        reverse=True)
        # Big contexts only with full-precision KV; from 32k down try f16 then 8-bit KV.
        candidates = [(c, "f16") for c in ladder if c > 32768 and "f16" in kv_choices]
        for c in ladder:
            if c <= 32768:
                candidates += [(c, k) for k in kv_choices]
    for c, k in candidates:
        s = _all_gpu(m, c, k, parallel=parallel)
        if fits(s):
            chosen = s
            break
    if chosen:
        # spare VRAM -> bigger prompt batches (faster prompt reading)
        bigger = _all_gpu(m, chosen.ctx, chosen.kv_k, ub=1024, parallel=parallel)
        if estimate_memory(m, bigger).gpu_total <= budget - 1.0 * GB:
            chosen = bigger
        mem = estimate_memory(m, chosen)
        return _finish(m, hw, chosen, mem, budget_gb, why, "all-gpu", max_ctx_all_gpu, notes, warns, spec, draft_model)

    # 2/3) does not fit: offload
    c = ctx or min(native, 32768 if m.is_moe else 16384)
    k = kv or "q8_0"
    L = m.n_layers
    if m.is_moe:
        def best_ncmoe(ub: int) -> Optional[Settings]:
            for n in range(0, L + 1):
                s = Settings(ctx=c, kv_k=k, kv_v=k, ngl=999, n_cpu_moe=n, ubatch=ub,
                             batch=max(2048, ub), threads=hw.cpu_cores, parallel=parallel)
                if fits(s):
                    return s
            return None
        s512 = best_ncmoe(512)
        s2048 = best_ncmoe(2048)
        if s512 is not None:
            chosen = s512
            if s2048 is not None and s2048.n_cpu_moe <= s512.n_cpu_moe + 1:
                chosen = s2048
                notes.append("Prompt batch raised to 2048: with experts in RAM, big batches read long "
                             "prompts several times faster for at most one more expert layer in RAM.")
            mem = estimate_memory(m, chosen)
            return _finish(m, hw, chosen, mem, budget_gb, why, "moe-offload", max_ctx_all_gpu, notes, warns, spec, draft_model)
        notes.append("Even with all experts in RAM the rest does not fit; falling back to splitting layers.")

    for n_gpu in range(L, -1, -1):
        s = Settings(ctx=c, kv_k=k, kv_v=k, ngl=n_gpu, ubatch=512, threads=hw.cpu_cores, parallel=parallel)
        if fits(s):
            chosen = s
            break
    if chosen is None:
        chosen = Settings(ctx=c, kv_k=k, kv_v=k, ngl=0, threads=hw.cpu_cores, parallel=parallel)
    mem = estimate_memory(m, chosen)
    placement = "partial-layers" if chosen.ngl > 0 else "cpu-only"
    return _finish(m, hw, chosen, mem, budget_gb, why, placement, max_ctx_all_gpu, notes, warns, spec, draft_model)


def _finish(m: ModelInfo, hw: Hardware, s: Settings, mem: MemoryEstimate, budget_gb: float, why: str,
            placement: str, max_ctx: Optional[int], notes: List[str], warns: List[str],
            spec: Optional[str], draft_model: Optional[str]) -> Plan:
    if spec == "ngram":
        s.spec = "ngram"
        notes.append("N-gram speculation on: reuses text already in the conversation to guess several tokens at "
                     "once. Big win when the model repeats code it has seen; no effect otherwise.")
    elif spec == "mtp":
        if m.has_mtp:
            s.spec = "mtp"
            s.spec_n_max = s.spec_n_max or MTP_DEFAULT_N_MAX
            mem = estimate_memory(m, s)
            notes.append(f"MTP speculation on (draft up to {s.spec_n_max} tokens): needs ~{MTP_VRAM_GB:.1f} GB more VRAM, "
                         "so fewer experts/layers fit on the GPU. Much faster when the model writes code or repeats "
                         "text, a bit slower on new prose; 'bench --tune' measures both.")
        else:
            warns.append("This model file has no multi-token-prediction (MTP) heads, so --spec mtp was ignored.")
    elif spec == "draft" or draft_model:
        if draft_model:
            s.spec = "draft"
            s.draft_model = draft_model
        else:
            warns.append("--spec draft needs --draft <small same-family model.gguf>; ignored.")
    if m.recurrent_layers and s.spec:
        warns.append("This is a hybrid (recurrent) model; llama.cpp support for speculative decoding on these "
                     "is limited. Check it with 'bench' before relying on it.")
    if placement != "all-gpu" and s.threads is None:
        s.threads = hw.cpu_cores
    g = hw.gpu
    if g is not None and (getattr(g, "backend", None) in {"vulkan", "cpu"} or getattr(g, "vendor", None) in {"amd", "intel"}):
        s.flash_attn = "auto"
    elif g is None:
        s.flash_attn = "auto"
    ram_need = mem.ram_total / GB
    if placement in ("moe-offload", "partial-layers", "cpu-only") and ram_need > hw.ram_total_gb - 4:
        warns.append(f"Needs about {ram_need:.1f} GB of system RAM for the parts on the CPU, but you have "
                     f"{hw.ram_total_gb:.0f} GB. Windows will page to disk and it will be very slow.")
    if m.tied_embeddings:
        notes.append("Input and output share one embedding table; a copy is placed on the GPU for the output layer.")
    speed = estimate_speed(m, s, hw)
    return Plan(m, s, mem, budget_gb, why, placement, speed, max_ctx, notes, warns)
