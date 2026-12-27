"""Health checks: can this PC run models on the GPU right now?"""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List

from . import config
from .hardware import Hardware
from .launch import server_version

OK, WARN, FAIL, INFO = "OK", "WARN", "FAIL", "INFO"


@dataclass
class Check:
    status: str
    name: str
    message: str


def _list_devices(server: Path) -> str:
    try:
        r = subprocess.run([str(server), "--list-devices"], capture_output=True, text=True, timeout=60,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return f"error: {e}"


def _torch_cuda() -> str:
    code = "import torch;print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def run(hw: Hardware, with_torch: bool = True) -> List[Check]:
    cfg = config.load()
    out: List[Check] = []
    out.append(Check(INFO, "Python", sys.version.split()[0] + f" ({sys.executable})"))
    g = hw.gpu
    if g:
        out.append(Check(OK, "GPU", f"{g.name}, {g.vram_total_gb:.1f} GB VRAM, compute {g.compute_capability}, "
                                     f"driver {g.driver}, CUDA {hw.cuda_driver_version or '?'}"))
        level = OK if g.vram_free_gb > 0.5 * g.vram_total_gb else WARN
        out.append(Check(level, "Free VRAM", f"{g.vram_free_gb:.1f} GB free of {g.vram_total_gb:.1f} GB"
                         + ("" if level == OK else " - something is already using most of the card")))
    else:
        out.append(Check(WARN, "GPU",
                         "No NVIDIA GPU found. Models can still run on the CPU, or on an AMD/Intel "
                         "card if you use a Vulkan build of llama.cpp. See: start-winopt.bat setup"))
    if hw.gpus and all(getattr(g, "vendor", None) != "nvidia" for g in hw.gpus):
        names = ", ".join(g.name for g in hw.gpus)
        vram = hw.gpu.vram_total_gb if hw.gpu else 0
        msg = f"{names}"
        msg += f", about {vram:.1f} GB video memory" if vram else " (video memory size unknown; pass --vram if you know it)"
        out.append(Check(INFO, "Non-NVIDIA GPU", msg + ". Use a Vulkan build of llama.cpp."))

    if hw.servers:
        for s in hw.servers:
            extra = f", {s.vram_gb} GB VRAM" if s.vram_gb is not None else ""
            out.append(Check(WARN, "Model already running",
                             f"{s.kind} (pid {s.pid or '-'}{extra}): {s.detail[:160]}"))
    else:
        out.append(Check(OK, "Other model servers", "None running"))

    server = config.find_llama_server(cfg)
    if not server:
        out.append(Check(FAIL, "llama-server", "Not found.\n" + config.missing_server_message()))
    else:
        out.append(Check(OK, "llama-server", f"{server} (version {server_version(str(server)) or '?'})"))
        cuda_dlls = list(server.parent.glob("ggml-cuda*.dll"))
        vulkan_dlls = list(server.parent.glob("ggml-vulkan*.dll")) + list(server.parent.glob("ggml-kompute*.dll"))
        nvidia = bool(hw.gpus and any(getattr(g, "vendor", None) == "nvidia" for g in hw.gpus))
        if nvidia:
            out.append(Check(OK if cuda_dlls else FAIL, "CUDA backend file",
                             f"{cuda_dlls[0].name} found" if cuda_dlls else
                             "No ggml-cuda.dll next to llama-server.exe. Download the CUDA build of llama.cpp "
                             "(see start-winopt.bat setup) or models will run on the CPU only."))
        elif cuda_dlls:
            out.append(Check(OK, "CUDA backend file", f"{cuda_dlls[0].name} found"))
        elif vulkan_dlls:
            out.append(Check(OK, "Vulkan backend file", f"{vulkan_dlls[0].name} found"))
        elif hw.gpus:
            out.append(Check(WARN, "GPU backend file",
                             "No ggml-cuda.dll or ggml-vulkan.dll next to llama-server.exe. "
                             "This build may be CPU-only. For AMD/Intel, get the Vulkan zip; "
                             "for NVIDIA, get the CUDA zip."))
        else:
            out.append(Check(INFO, "GPU backend file",
                             "CPU-only is fine when there is no graphics card."))
        dev = _list_devices(server)
        if "CUDA0" in dev:
            line = next((ln.strip() for ln in dev.splitlines() if "CUDA0" in ln), "CUDA0")
            out.append(Check(OK, "llama.cpp sees the GPU", line))
        elif any(tag in dev.upper() for tag in ("VULKAN", "VK0", "GPU0", "HIP", "SYCL")):
            line = next((ln.strip() for ln in dev.splitlines() if ln.strip() and "device" in ln.lower()), dev.strip().splitlines()[0] if dev.strip() else "GPU")
            out.append(Check(OK, "llama.cpp sees the GPU", line[:200]))
        elif nvidia:
            out.append(Check(FAIL, "llama.cpp sees the GPU",
                             "llama-server --list-devices did not list a CUDA device"))
        elif hw.gpus:
            out.append(Check(WARN, "llama.cpp sees the GPU",
                             "llama-server --list-devices did not list a GPU. A Vulkan or CUDA build may be needed."))
        else:
            out.append(Check(INFO, "llama.cpp sees the GPU", "No GPU expected (CPU-only)."))

    if with_torch:
        t = _torch_cuda()
        if not t:
            out.append(Check(INFO, "PyTorch", "Not installed for this Python (not needed for llama.cpp)"))
        else:
            ver, avail, cu = (t.split() + ["?", "?", "?"])[:3]
            out.append(Check(OK if avail == "True" else WARN, "PyTorch CUDA",
                             f"torch {ver}, CUDA {'works' if avail == 'True' else 'NOT available'} (built for CUDA {cu}). "
                             "Only matters for PyTorch tools, not for llama.cpp."))

    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=2) as r:
            ver = json.loads(r.read().decode()).get("version")
        out.append(Check(OK, "Ollama", f"running, version {ver}"))
    except Exception:
        out.append(Check(INFO, "Ollama", "not running (optional)"))

    out.append(Check(INFO, "CPU / RAM", f"{hw.cpu_name}: {hw.cpu_cores} cores / {hw.cpu_threads} threads; "
                                         f"{hw.ram_total_gb:.0f} GB RAM ({hw.ram_free_gb:.0f} GB free), "
                                         f"{hw.ram_speed_mts or '?'} MT/s"))
    pp = (hw.power_plan or "").lower()
    out.append(Check(OK if ("high" in pp or "ultimate" in pp) else WARN, "Power plan",
                     f"{hw.power_plan or 'unknown'}" + ("" if ("high" in pp or "ultimate" in pp) else
                                                       " - 'High performance' helps CPU-side speed")))
    from .config import resolve_model_dirs, ROOT
    resolved = [str(d) for d in resolve_model_dirs(cfg)]
    good = [d for d in resolved if Path(d).is_dir()]
    out.append(Check(OK if good else WARN, "Model folders",
                     ", ".join(good) if good else
                     f"No models folder yet. Create {ROOT / 'models'} and put .gguf files in it."))
    return out
