"""Turn a plan into a llama-server command, a .bat launcher or an Ollama Modelfile."""
from __future__ import annotations

import datetime as _dt
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from .planner import Plan


def _abs(path) -> str:
    """Full path so a launcher still works when you double-click it."""
    try:
        p = Path(path).expanduser()
        return str(p.resolve()) if p.exists() else str(p)
    except (OSError, TypeError, ValueError):
        return str(path)


def server_args(plan: Plan, host: str = "127.0.0.1", port: int = 8080,
                extra: Optional[List[str]] = None) -> List[str]:
    s, m = plan.settings, plan.model
    a: List[str] = ["-m", _abs(m.path), "--host", host, "--port", str(port)]
    if getattr(m, "mmproj_path", None):
        a += ["--mmproj", _abs(m.mmproj_path)]
    a += ["-c", str(s.ctx)]
    a += ["-ngl", "999" if s.ngl > m.n_layers else str(s.ngl)]
    if s.n_cpu_moe:
        a += ["--n-cpu-moe", str(s.n_cpu_moe)]
    a += ["-fa", s.flash_attn]
    if s.kv_k != "f16" or s.kv_v != "f16":
        a += ["-ctk", s.kv_k, "-ctv", s.kv_v]
    if s.ubatch != 512 or s.batch != 2048:
        a += ["-b", str(s.batch), "-ub", str(s.ubatch)]
    if s.threads:
        a += ["-t", str(s.threads)]
    a += ["--parallel", str(s.parallel)]
    if s.moe_cache_mib:
        a += ["--moe-cache-mib", str(s.moe_cache_mib)]
    if s.spec == "ngram":
        a += ["--spec-type", "ngram-mod"]
    elif s.spec == "mtp":
        a += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(s.spec_n_max or 3)]
    elif s.spec == "draft" and s.draft_model:
        a += ["-md", _abs(s.draft_model), "-ngld", "999", "--spec-draft-n-max", "16"]
    if extra:
        a += extra
    return a


def quote(arg: str) -> str:
    if arg == "" or re.search(r'[\s&|<>^()"]', arg):
        return '"' + arg.replace('"', '""') + '"'
    return arg


def command_line(server: str, args: List[str]) -> str:
    return " ".join(quote(x) for x in [server] + args)


def write_bat(plan: Plan, out: Path, server: str, port: int = 8080, host: str = "127.0.0.1",
              env: Optional[Dict[str, str]] = None, measured: Optional[str] = None) -> Path:
    m, s = plan.model, plan.settings
    mem = plan.memory.as_gb()
    lines = [
        "@echo off",
        f"REM Made by WinOpt on {_dt.datetime.now():%Y-%m-%d %H:%M} for {m.path.name}",
        f"REM Plan: {plan.describe_placement()}",
        f"REM Context {s.ctx} tokens, KV cache {s.kv_k}. Estimated VRAM {mem['gpu_total']} GB of {plan.budget_gb} GB budget.",
    ]
    if measured:
        lines.append(f"REM Measured: {measured}")
    server = _abs(server)
    lines += [
        "chcp 65001 >nul",
        r'cd /d "%~dp0\.."',
        f"title {m.path.stem} (llama-server port {port})",
        f'set "LLAMA_SERVER={server}"',
        'if not exist "%LLAMA_SERVER%" (echo llama-server not found: %LLAMA_SERVER% & pause & exit /b 1)',
    ]
    for k, v in (env or {}).items():
        lines.append(f'set "{k}={v}"')
    lines.append(f"echo Starting {m.path.name} - open http://{host}:{port} when it says 'server is listening'")
    args = [x.replace("%", "%%") for x in server_args(plan, host, port)]
    lines.append('"%LLAMA_SERVER%" ' + " ".join(quote(x) for x in args))
    lines.append("pause")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))
    return out


def ollama_modelfile(plan: Plan) -> Dict[str, str]:
    """Ollama equivalent. Ollama cannot keep only the experts in RAM, so a
    model that needs --n-cpu-moe gets a whole-layer split instead (slower)."""
    from .planner import Settings, estimate_memory

    m, s = plan.model, plan.settings
    num_gpu = m.n_layers + 1 if plan.placement == "all-gpu" else min(s.ngl, m.n_layers)
    note = ""
    if plan.placement == "moe-offload":
        # find whole-layer split instead
        from .model import GB
        budget = plan.budget_gb * GB
        num_gpu = 0
        for n in range(m.n_layers, -1, -1):
            t = Settings(ctx=s.ctx, kv_k=s.kv_k, kv_v=s.kv_v, ngl=n)
            if estimate_memory(m, t).gpu_total <= budget:
                num_gpu = n
                break
        note = ("Ollama cannot keep only the expert weights in RAM, so this puts whole layers on the CPU "
                "instead. Expect it to be noticeably slower than the llama-server launcher.")
    src = m.ollama_name or str(m.path)
    mf = "\n".join([f"FROM {src}", f"PARAMETER num_ctx {s.ctx}", f"PARAMETER num_gpu {num_gpu}"]) + "\n"
    env = {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_NUM_PARALLEL": "1"}
    if s.kv_k != "f16":
        env["OLLAMA_KV_CACHE_TYPE"] = s.kv_k
    return {"modelfile": mf, "env": env, "note": note,
            "create": f"ollama create {re.sub(r'[^a-z0-9._-]+', '-', (m.ollama_name or m.path.stem).lower()).strip('-')}-winopt -f Modelfile"}


def server_version(server: str) -> Optional[str]:
    try:
        r = subprocess.run([server, "--version"], capture_output=True, text=True, timeout=30,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        txt = (r.stdout or "") + (r.stderr or "")
        mt = re.search(r"version:\s*(.+)", txt)
        return mt.group(1).strip() if mt else None
    except Exception:
        return None


def server_supports(server: str, flag: str) -> bool:
    try:
        r = subprocess.run([server, "--help"], capture_output=True, text=True, timeout=30,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return flag in ((r.stdout or "") + (r.stderr or ""))
    except Exception:
        return False
