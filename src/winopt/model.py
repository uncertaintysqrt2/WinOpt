"""Analyse a model file: what it is and how much memory each part needs."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import is_mmproj, split_parts
from .gguf import FILE_TYPES, GGUFFile, read_gguf, read_gguf_all_parts

GB = 1024 ** 3   # Windows-style GB (GiB), same unit nvidia-smi/Task Manager use
_BLK = re.compile(r"^blk\.(\d+)\.")

# Bits per element for KV cache types llama.cpp accepts.
KV_BYTES = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32, "q5_1": 24 / 32,
            "q5_0": 22 / 32, "q4_1": 20 / 32, "q4_0": 18 / 32, "iq4_nl": 18 / 32}

# Architectures whose sliding-window layers repeat in a known pattern:
# value = (layers in a period, of which this many are full attention)
_SWA_PATTERN = {"gpt-oss": (2, 1), "gemma2": (2, 1), "gemma3": (6, 1),
                "gemma3n": (5, 1), "cohere2": (4, 1)}


@dataclass
class ModelInfo:
    path: Path
    name: str
    arch: str
    file_size: int
    n_layers: int
    n_ctx_train: int
    n_embd: int
    n_head: int
    n_head_kv: List[int]           # per layer (0 = layer has no KV cache)
    key_len: int
    value_len: int
    n_vocab: int
    n_experts: int = 0
    n_experts_used: int = 0
    n_shared_experts: int = 0
    quant: str = "?"
    main_tensor_type: str = "?"
    params: int = 0
    expert_params: int = 0
    layer_dense_bytes: List[int] = field(default_factory=list)
    layer_expert_bytes: List[int] = field(default_factory=list)
    max_expert_tensor_bytes: int = 0
    output_bytes: int = 0          # output.weight + output_norm (GPU when all layers offloaded)
    embd_bytes: int = 0            # token_embd (llama.cpp keeps it in RAM)
    tied_embeddings: bool = False
    sliding_window: int = 0
    swa_layers: int = 0
    recurrent_layers: int = 0
    recurrent_state_bytes: int = 0  # per sequence
    has_mtp: bool = False
    imatrix: bool = False
    mla: bool = False
    meta: Dict[str, Any] = field(default_factory=dict, repr=False)
    source: str = "gguf"
    ollama_name: Optional[str] = None
    mmproj_path: Optional[Path] = None
    split_parts: List[Path] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    # ---- derived -------------------------------------------------------
    @property
    def is_moe(self) -> bool:
        return self.n_experts > 1

    @property
    def size_gb(self) -> float:
        return self.file_size / GB

    @property
    def params_b(self) -> float:
        return self.params / 1e9

    @property
    def active_params_b(self) -> float:
        if not self.is_moe or not self.n_experts:
            return self.params_b
        dense = self.params - self.expert_params
        return (dense + self.expert_params * self.n_experts_used / self.n_experts) / 1e9

    @property
    def bits_per_weight(self) -> float:
        return self.file_size * 8 / self.params if self.params else 0.0

    @property
    def weights_bytes(self) -> int:
        return sum(self.layer_dense_bytes) + sum(self.layer_expert_bytes) + self.output_bytes + self.embd_bytes

    @property
    def attention_kind(self) -> str:
        if self.mla:
            return "MLA (compressed KV)"
        kv = max(self.n_head_kv) if self.n_head_kv else 0
        if self.recurrent_layers:
            return f"hybrid ({self.recurrent_layers} linear/recurrent + {self.n_layers - self.recurrent_layers} attention layers)"
        if kv == 1:
            kind = "MQA"
        elif kv and kv < self.n_head:
            kind = f"GQA ({self.n_head} query / {kv} KV heads)"
        else:
            kind = "MHA (full KV)"
        if self.swa_layers:
            kind += f", {self.swa_layers} sliding-window layers ({self.sliding_window} tokens)"
        return kind

    def kv_bytes(self, ctx: int, k_type: str = "f16", v_type: str = "f16",
                 n_seq: int = 1, ubatch: int = 512, layers: Optional[List[int]] = None) -> int:
        """KV cache size in bytes for a context length.

        layers: which layer indexes to count (default all), used when only some
        layers are on the GPU.
        """
        kb, vb = KV_BYTES.get(k_type, 2.0), KV_BYTES.get(v_type, 2.0)
        ctx_pad = -(-ctx // 256) * 256
        swa_cells = min(ctx_pad, -(-(self.sliding_window * n_seq + ubatch) // 256) * 256) if self.sliding_window else ctx_pad
        idx = range(self.n_layers) if layers is None else layers
        swa_set = self._swa_layer_set()
        total = 0.0
        for i in idx:
            hk = self.n_head_kv[i] if i < len(self.n_head_kv) else 0
            if not hk:
                continue
            cells = swa_cells if i in swa_set else ctx_pad
            v_len = 0 if self.mla else self.value_len  # MLA: V is a view of the K cache
            total += cells * hk * (self.key_len * kb + v_len * vb)
        rec = self.recurrent_state_bytes * n_seq if (layers is None or layers) else 0
        return int(total + rec)

    def _swa_layer_set(self) -> set:
        if not self.swa_layers:
            return set()
        period, full = _SWA_PATTERN.get(self.arch, (1, 1))
        # Within each period the last `full` layers are full attention.
        return {i for i in range(self.n_layers) if (i % period) < period - full}

    def summary(self) -> Dict[str, Any]:
        return {
            "file": str(self.path), "name": self.name, "architecture": self.arch,
            "file_size_gb": round(self.size_gb, 2), "params_b": round(self.params_b, 2),
            "active_params_b": round(self.active_params_b, 2), "quant": self.quant,
            "main_tensor_type": self.main_tensor_type, "bits_per_weight": round(self.bits_per_weight, 2),
            "layers": self.n_layers, "context_trained": self.n_ctx_train, "embedding": self.n_embd,
            "vocab": self.n_vocab, "attention": self.attention_kind,
            "moe": {"experts": self.n_experts, "used_per_token": self.n_experts_used,
                    "shared": self.n_shared_experts,
                    "expert_weights_gb": round(sum(self.layer_expert_bytes) / GB, 2)} if self.is_moe else None,
            "kv_cache_per_1k_tokens_f16_mb": round(self.kv_bytes(1024) / 1024 ** 2, 1),
            "has_mtp_heads": self.has_mtp, "imatrix_quant": self.imatrix,
            "mmproj": str(self.mmproj_path) if self.mmproj_path else None,
            "split_parts": [str(p) for p in self.split_parts] if self.split_parts else None,
            "notes": self.notes or None,
        }


def _as_int(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _meta_first(g: GGUFFile, *suffixes, default=None):
    """Look up a key under the architecture, then any key that ends with it."""
    for suf in suffixes:
        v = g.arch_key(suf)
        if v is not None:
            return v
        v = g.get(suf)
        if v is not None:
            return v
        for k, val in g.metadata.items():
            if k == suf or k.endswith("." + suf):
                return val
    return default


def find_mmproj(model_path: Path) -> Optional[Path]:
    """A vision projector sitting next to the model, if there is one."""
    folder = model_path.parent
    try:
        cands = [p for p in folder.glob("*.gguf") if is_mmproj(p)]
    except OSError:
        return None
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    stem = model_path.stem.lower()
    # Prefer a file that shares some of the model name (minus -00001-of-... ).
    stem = re.sub(r"-\d+-of-\d+$", "", stem)

    def score(p: Path) -> tuple:
        n = p.stem.lower()
        shared = sum(1 for tok in re.split(r"[-_.]", stem) if len(tok) > 2 and tok in n)
        return (shared, -len(n))

    cands.sort(key=score, reverse=True)
    return cands[0]


def _infer_layers(tensors) -> int:
    last = -1
    for t in tensors:
        m = _BLK.match(t.name)
        if m:
            last = max(last, int(m.group(1)))
    return last + 1 if last >= 0 else 0


def from_gguf(path: str | Path) -> ModelInfo:
    path = Path(path).expanduser()
    try:
        if path.exists():
            path = path.resolve()
    except OSError:
        pass
    g, parts = read_gguf_all_parts(path)
    notes: List[str] = []
    a = g.arch or "llama"
    n_layers = _as_int(_meta_first(g, "block_count"))
    inferred = _infer_layers(g.tensors)
    if n_layers <= 0 and inferred:
        n_layers = inferred
        notes.append(f"Layer count was missing from the file header; counted {n_layers} from the tensor names.")
    elif inferred and inferred > n_layers:
        # Extra tensors past block_count are usually MTP heads; keep block_count.
        pass
    if n_layers <= 0:
        n_layers = 1
        notes.append("Could not tell how many layers this model has; using conservative settings.")

    n_embd = _as_int(_meta_first(g, "embedding_length"))
    if n_embd <= 0:
        for t in g.tensors:
            if t.name.startswith("token_embd") and t.shape:
                n_embd = int(t.shape[-1] if len(t.shape) == 1 else t.shape[0])
                notes.append(f"Embedding size was missing; using {n_embd} from {t.name}.")
                break

    n_head_raw = _meta_first(g, "attention.head_count", default=0)
    if isinstance(n_head_raw, list):
        n_head = max((_as_int(x) for x in n_head_raw), default=0)
    else:
        n_head = _as_int(n_head_raw)
    hkv = _meta_first(g, "attention.head_count_kv", default=n_head)
    if isinstance(hkv, list):
        n_head_kv = [_as_int(x) for x in hkv]
    else:
        n_head_kv = [_as_int(hkv, n_head)] * max(n_layers, 1)
    if len(n_head_kv) < n_layers:
        n_head_kv = n_head_kv + [n_head_kv[-1] if n_head_kv else 0] * (n_layers - len(n_head_kv))
    elif len(n_head_kv) > n_layers:
        n_head_kv = n_head_kv[:n_layers]
    head_dim = n_embd // n_head if n_head else 0
    key_len = _as_int(_meta_first(g, "attention.key_length"), head_dim)
    value_len = _as_int(_meta_first(g, "attention.value_length"), head_dim)

    mla = bool(_meta_first(g, "attention.kv_lora_rank"))

    interval = _as_int(_meta_first(g, "full_attention_interval"))
    recurrent_layers = 0
    rec_state = 0
    if interval > 1 or _meta_first(g, "ssm.state_size") is not None:
        if interval > 1:
            for i in range(n_layers):
                if (i + 1) % interval != 0:
                    n_head_kv[i] = 0
        recurrent_layers = sum(1 for x in n_head_kv if x == 0)
        d_state = _as_int(_meta_first(g, "ssm.state_size"))
        d_inner = _as_int(_meta_first(g, "ssm.inner_size"))
        d_conv = _as_int(_meta_first(g, "ssm.conv_kernel"), 4)
        n_group = _as_int(_meta_first(g, "ssm.group_count"), 1)
        per_layer = 4 * ((d_conv - 1) * (d_inner + 2 * n_group * d_state) + d_state * d_inner)
        rec_state = per_layer * recurrent_layers

    sliding = _as_int(_meta_first(g, "attention.sliding_window"))
    swa_layers = 0
    if sliding and a in _SWA_PATTERN:
        period, full = _SWA_PATTERN[a]
        swa_layers = sum(1 for i in range(n_layers) if (i % period) < period - full)
    elif sliding:
        sliding = 0  # unknown pattern: treat as full attention (safe side)

    n_vocab = _as_int(_meta_first(g, "vocab_size")) or _as_int(g.get("tokenizer.ggml.tokens"))

    dense = [0] * n_layers
    expert = [0] * n_layers
    max_exp = 0
    output = embd = 0
    params = expert_params = 0
    type_bytes: Counter = Counter()
    has_output = False
    for t in g.tensors:
        params += t.n_elements
        type_bytes[t.type_name] += t.nbytes
        m = _BLK.match(t.name)
        if m:
            i = int(m.group(1))
            if i >= n_layers:
                continue
            if "_exps" in t.name or ".exps." in t.name or t.name.endswith("_exps.weight"):
                expert[i] += t.nbytes
                expert_params += t.n_elements
                max_exp = max(max_exp, t.nbytes)
            else:
                dense[i] += t.nbytes
        elif t.name.startswith("token_embd"):
            embd += t.nbytes
        elif t.name.startswith("output"):
            output += t.nbytes
            if t.name == "output.weight":
                has_output = True
        else:
            output += t.nbytes  # small extra tensors (rope factors etc.)
    tied = not has_output
    if tied:
        output += embd  # llama.cpp places a copy of the embeddings for the output layer

    n_experts = _as_int(_meta_first(g, "expert_count", "moe.expert_count"))
    n_experts_used = _as_int(_meta_first(g, "expert_used_count", "moe.expert_used_count"))
    n_shared = _as_int(_meta_first(g, "expert_shared_count", "moe.expert_shared_count"))
    if n_experts <= 1 and sum(expert) > 0:
        # MoE weights are present but the header has no expert_count.
        guessed = 0
        for t in g.tensors:
            if "_exps" in t.name and len(t.shape) >= 3:
                guessed = max(guessed, int(t.shape[0]), int(t.shape[-1]))
        n_experts = guessed or 2
        if n_experts_used <= 0:
            n_experts_used = min(2, n_experts)
        notes.append(f"Expert count was missing; treated this as a mixture-of-experts with {n_experts} experts.")

    ft = g.get("general.file_type")
    big = [(b, n) for n, b in type_bytes.items() if n not in ("F32",)]
    main_type = max(big)[1] if big else "F32"
    quant = FILE_TYPES.get(_as_int(ft, -1)) if ft is not None else None
    if not quant:
        if main_type.startswith("TYPE_"):
            quant = f"{main_type.replace('TYPE_', 'tensor type ')} (newer than WinOpt's table)"
        else:
            quant = main_type

    nextn = _as_int(_meta_first(g, "nextn_predict_layers"))
    name = str(g.get("general.name") or Path(path).stem)

    mmproj = find_mmproj(parts[0] if parts else path)
    if mmproj:
        notes.append(f"Found a vision projector next to the model: {mmproj.name}")
    if len(parts) > 1:
        notes.append(f"This model is split across {len(parts)} files; their sizes were added together.")

    return ModelInfo(
        path=Path(path), name=name, arch=a, file_size=g.file_size, n_layers=n_layers,
        n_ctx_train=_as_int(_meta_first(g, "context_length"), 4096), n_embd=n_embd, n_head=n_head,
        n_head_kv=n_head_kv, key_len=key_len, value_len=value_len, n_vocab=n_vocab,
        n_experts=n_experts, n_experts_used=n_experts_used,
        n_shared_experts=n_shared, quant=quant, main_tensor_type=main_type,
        params=params, expert_params=expert_params, layer_dense_bytes=dense, layer_expert_bytes=expert,
        max_expert_tensor_bytes=max_exp, output_bytes=output, embd_bytes=embd, tied_embeddings=tied,
        sliding_window=sliding, swa_layers=swa_layers, recurrent_layers=recurrent_layers,
        recurrent_state_bytes=rec_state, has_mtp=nextn > 0,
        imatrix=any(k.startswith("quantize.imatrix") for k in g.metadata), mla=mla, meta=g.metadata,
        mmproj_path=mmproj, split_parts=parts if len(parts) > 1 else [], notes=notes,
    )


# ---------------------------------------------------------------------------
# Ollama: find the GGUF blob behind a model name and analyse that.
# ---------------------------------------------------------------------------

def ollama_blob_path(name: str, host: str = "http://127.0.0.1:11434") -> Optional[Path]:
    text = None
    try:
        req = urllib.request.Request(host + "/api/show", data=json.dumps({"model": name}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=10) as r:
            text = json.loads(r.read().decode()).get("modelfile", "")
    except Exception:
        exe = shutil.which("ollama")
        if exe:
            try:
                text = subprocess.run([exe, "show", name, "--modelfile"], capture_output=True,
                                      text=True, timeout=30).stdout
            except Exception:
                text = None
    if not text:
        return None
    for line in text.splitlines():
        if line.startswith("FROM "):
            p = Path(line[5:].strip())
            if p.exists():
                return p
    return None


def analyse(model: str) -> ModelInfo:
    """Analyse a .gguf path or an Ollama model name."""
    p = Path(model.strip('"'))
    if p.exists():
        if p.suffix.lower() != ".gguf":
            raise ValueError(f"{p.name} is not a .gguf file. WinOpt plans llama.cpp/Ollama runs, which use GGUF.")
        return from_gguf(p)
    blob = ollama_blob_path(model)
    if blob:
        info = from_gguf(blob)
        info.source = "ollama"
        info.ollama_name = model
        return info
    raise FileNotFoundError(f"'{model}' is not a file, and Ollama does not know a model by that name.")
