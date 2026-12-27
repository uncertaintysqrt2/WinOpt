"""Start llama-server with a plan's settings and measure real speed.

Only the server started here is stopped afterwards; nothing else is touched.
"""
from __future__ import annotations

import json
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .hardware import detect_gpus

_FUNCS = [
    ("parse_config", "path", "Read a key=value config file into a dict."),
    ("merge_dicts", "a, b", "Merge two dicts, values from b win."),
    ("chunk_list", "items, size", "Split a list into chunks of a given size."),
    ("retry_call", "fn, attempts", "Call fn until it succeeds or attempts run out."),
    ("slugify", "text", "Turn text into a lowercase URL slug."),
    ("flatten", "nested", "Flatten a nested list of lists."),
    ("word_count", "text", "Count words in a text."),
    ("moving_average", "values, window", "Moving average over a window."),
]


def _code_block() -> str:
    parts = ["import os\nimport re\nimport time\n\n"]
    for name, args, doc in _FUNCS:
        parts.append(
            f"def {name}({args}):\n    \"\"\"{doc}\"\"\"\n    result = []\n"
            f"    for index, value in enumerate([{args}]):\n"
            f"        if value is None:\n            continue\n"
            f"        result.append((index, value))\n"
            f"    # {doc.lower()}\n    return result\n\n\n")
    return "".join(parts)


CODE = _code_block() * 2
PROMPT_COPY = ("Below is a Python module.\n\n```python\n" + CODE +
               "```\n\nHere is the same module again, unchanged:\n\n```python\n")
PROMPT_FRESH = "Write a short story about a lighthouse keeper who finds a strange machine on the beach.\n\n"


@dataclass
class BenchResult:
    label: str
    args: List[str]
    loaded: bool = False
    load_seconds: Optional[float] = None
    prompt_tokens: Optional[int] = None
    prompt_tps: Optional[float] = None
    gen_tps_fresh: Optional[float] = None
    gen_tps_copy: Optional[float] = None
    draft_accept_fresh: Optional[float] = None   # share of drafted tokens accepted (speculation only)
    draft_accept_copy: Optional[float] = None
    vram_used_gb: Optional[float] = None
    vram_before_gb: Optional[float] = None
    log_facts: Dict[str, str] = field(default_factory=dict)
    error: Optional[str] = None
    log_file: Optional[str] = None

    def short(self) -> str:
        if not self.loaded:
            return f"{self.label}: FAILED - {self.error}"
        acc = ""
        if self.draft_accept_fresh is not None or self.draft_accept_copy is not None:
            f = lambda v: "-" if v is None else f"{v * 100:.0f}%"  # noqa: E731
            acc = f", draft tokens accepted {f(self.draft_accept_fresh)} (new text) / {f(self.draft_accept_copy)} (code)"
        return (f"{self.label}: generation {self.gen_tps_fresh} tok/s (new text), {self.gen_tps_copy} tok/s "
                f"(repeating code), prompt reading {self.prompt_tps} tok/s, VRAM {self.vram_used_gb} GB"
                f"{acc}, loaded in {self.load_seconds}s")


def _accept(timings: dict) -> Optional[float]:
    """Share of drafted tokens the model accepted (None when nothing was drafted)."""
    n = timings.get("draft_n") or 0
    return round((timings.get("draft_n_accepted") or 0) / n, 3) if n else None


def _post(url: str, body: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _health(base: str) -> Optional[int]:
    try:
        with urllib.request.urlopen(base + "/health", timeout=3) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return None


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    import socket
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


_LOG_PATTERNS = {
    "offloaded": r"offloaded (\d+/\d+) layers to GPU",
    "gpu_model_buffer_mib": r"CUDA0 model buffer size\s*=\s*([\d.]+) MiB",
    "cpu_model_buffer_mib": r"(?:CPU_Mapped|CPU|CUDA_Host) model buffer size\s*=\s*([\d.]+) MiB",
    "kv_cache_mib": r"llama_kv_cache: size\s*=\s*([\d.]+) MiB",
    "gpu_compute_buffer_mib": r"CUDA0 compute buffer size\s*=\s*([\d.]+) MiB",
    "recurrent_mib": r"llama_memory_recurrent: size\s*=\s*([\d.]+) MiB",
    "ctx": r"n_ctx\s*=\s*(\d+)",
    "flash_attn": r"flash_attn\s*=\s*(\w+)",
}


def parse_log(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for k, pat in _LOG_PATTERNS.items():
        hits = re.findall(pat, text)
        if hits:
            if k.endswith("_mib"):
                out[k] = str(round(sum(float(h) for h in hits), 1))
            else:
                out[k] = hits[-1]
    return out


def _vram_used() -> Optional[float]:
    g = detect_gpus()
    return g[0].vram_used_gb if g else None


def run(server: str, args: List[str], label: str, log_dir: Path, port: int,
        n_predict: int = 200, load_timeout: float = 900, env: Optional[Dict[str, str]] = None) -> BenchResult:
    import os
    res = BenchResult(label=label, args=args)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', label)}.log"
    res.log_file = str(log_path)
    if port_in_use(port):
        res.error = f"port {port} is already in use; pick another with --port"
        return res
    res.vram_before_gb = _vram_used()
    full_env = dict(os.environ)
    full_env.update(env or {})
    base = f"http://127.0.0.1:{port}"
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as logf:
        proc = subprocess.Popen([server] + args, stdout=logf, stderr=subprocess.STDOUT, env=full_env,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            while True:
                if proc.poll() is not None:
                    res.error = f"llama-server exited during loading (code {proc.returncode})"
                    break
                if _health(base) == 200:
                    res.loaded = True
                    res.load_seconds = round(time.time() - t0, 1)
                    break
                if time.time() - t0 > load_timeout:
                    res.error = "timed out waiting for the model to load"
                    break
                time.sleep(1.0)
            if res.loaded:
                after = _vram_used()
                if after is not None and res.vram_before_gb is not None:
                    res.vram_used_gb = round(after - res.vram_before_gb, 2)
                # Warm-up: a full prompt pass touches every weight, so parts of the model that
                # are still on disk (memory-mapped) get read in before anything is timed.
                _post(base + "/completion", {"prompt": PROMPT_COPY, "n_predict": 32, "cache_prompt": False})
                fresh = _post(base + "/completion", {"prompt": PROMPT_FRESH, "n_predict": n_predict,
                                                     "temperature": 0, "cache_prompt": False, "ignore_eos": True})
                copy = _post(base + "/completion", {"prompt": PROMPT_COPY, "n_predict": n_predict,
                                                    "temperature": 0, "cache_prompt": False, "ignore_eos": True})
                tf, tc = fresh.get("timings", {}), copy.get("timings", {})
                res.gen_tps_fresh = round(tf.get("predicted_per_second", 0), 1)
                res.gen_tps_copy = round(tc.get("predicted_per_second", 0), 1)
                res.prompt_tps = round(tc.get("prompt_per_second", 0), 1)
                res.prompt_tokens = tc.get("prompt_n")
                res.draft_accept_fresh = _accept(tf)
                res.draft_accept_copy = _accept(tc)
        except Exception as e:  # network errors, server crash mid-run
            res.error = f"{type(e).__name__}: {e}"
            res.loaded = res.loaded and res.gen_tps_fresh is not None
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    res.log_facts = parse_log(text)
    if not res.loaded and not res.error:
        res.error = "did not load"
    if res.error and "exited" in res.error:
        tail = [ln for ln in text.splitlines() if re.search(r"error|failed|out of memory|unknown|invalid", ln, re.I)]
        if tail:
            res.error += ": " + tail[-1].strip()[:300]
    time.sleep(2)  # let the driver release VRAM before the next run
    return res


def to_dict(r: BenchResult) -> dict:
    return asdict(r)
