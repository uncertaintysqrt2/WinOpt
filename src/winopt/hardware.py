"""Detect the hardware that matters for running local models.

Everything here works without PyTorch. nvidia-smi gives the GPU, Windows APIs
give RAM, and one PowerShell call gives CPU cores, RAM speed and any model
servers (llama-server / Ollama) that are already holding VRAM.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

MIB = 1024 ** 2
GIB = 1024 ** 3

# Memory bus width (bits) for common NVIDIA cards, used to estimate bandwidth.
_BUS_WIDTH = [
    (r"5090", 512), (r"5080", 256), (r"5070 ti", 256), (r"5070", 192),
    (r"5060 ti", 128), (r"5060", 128), (r"4090", 384), (r"4080", 256),
    (r"4070 ti super", 256), (r"4070 ti", 192), (r"4070", 192),
    (r"4060 ti", 128), (r"4060", 128), (r"3090", 384), (r"3080", 320),
    (r"3070", 256), (r"3060 ti", 256), (r"3060", 192), (r"2080 ti", 352),
    (r"2080", 256), (r"2070", 256), (r"2060", 192), (r"a6000", 384),
    (r"a4000", 256), (r"a5000", 256), (r"l4", 192),
]


@dataclass
class GPU:
    index: int
    name: str
    vram_total_gb: float
    vram_used_gb: float
    vram_free_gb: float
    compute_capability: Optional[str] = None
    driver: Optional[str] = None
    mem_clock_mhz: Optional[int] = None
    bus_width_bits: Optional[int] = None
    vendor: Optional[str] = None       # "nvidia", "amd", "intel", "other"
    backend: Optional[str] = None      # "cuda", "vulkan", "cpu"

    @property
    def bandwidth_gbs(self) -> Optional[float]:
        if self.mem_clock_mhz and self.bus_width_bits:
            # nvidia-smi reports half the effective data rate for GDDR6/6X/7.
            return round(self.mem_clock_mhz * 2 * self.bus_width_bits / 8 / 1000, 1)
        return None


@dataclass
class ModelServer:
    kind: str           # "llama-server", "ollama-model", ...
    pid: Optional[int]
    detail: str
    vram_gb: Optional[float] = None


@dataclass
class Hardware:
    os: str
    cpu_name: str
    cpu_cores: int
    cpu_threads: int
    ram_total_gb: float
    ram_free_gb: float
    ram_speed_mts: Optional[int]
    ram_sticks: Optional[int]
    gpus: List[GPU] = field(default_factory=list)
    cuda_driver_version: Optional[str] = None
    power_plan: Optional[str] = None
    servers: List[ModelServer] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def gpu(self) -> Optional[GPU]:
        return self.gpus[0] if self.gpus else None

    @property
    def ram_bandwidth_gbs(self) -> Optional[float]:
        if not self.ram_speed_mts:
            return None
        channels = min(self.ram_sticks or 2, 2)
        return round(self.ram_speed_mts * 8 * channels / 1000, 1)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for g, gd in zip(self.gpus, d["gpus"]):
            gd["bandwidth_gbs"] = g.bandwidth_gbs
        d["ram_bandwidth_gbs"] = self.ram_bandwidth_gbs
        return d


def _run(cmd: List[str], timeout: float = 15) -> Optional[str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    return r.stdout


def parse_nvidia_smi_csv(text: str) -> List[GPU]:
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output.

    Memory values from nvidia-smi are MiB; they are converted to GiB here.
    """
    gpus: List[GPU] = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        idx, name, total, used, free, cap, driver, mclk = parts[:8]

        def num(x: str) -> Optional[float]:
            try:
                return float(x)
            except ValueError:
                return None

        gpus.append(GPU(
            index=int(idx) if idx.isdigit() else len(gpus),
            name=name,
            vram_total_gb=round((num(total) or 0) / 1024, 2),
            vram_used_gb=round((num(used) or 0) / 1024, 2),
            vram_free_gb=round((num(free) or 0) / 1024, 2),
            compute_capability=cap or None,
            driver=driver or None,
            mem_clock_mhz=int(num(mclk)) if num(mclk) else None,
            bus_width_bits=bus_width_for(name),
        ))
    return gpus


def bus_width_for(name: str) -> Optional[int]:
    n = name.lower()
    for pat, bits in _BUS_WIDTH:
        if re.search(pat, n):
            return bits
    return None


def _vendor_of(name: str) -> str:
    n = name.lower()
    if any(s in n for s in ("nvidia", "geforce", "quadro", "rtx ", "gtx ", "tesla", "titan")):
        return "nvidia"
    if any(s in n for s in ("amd", "radeon", "rx ", "vega", "instinct")):
        return "amd"
    if any(s in n for s in ("intel", "arc ", "iris", "uhd graphics", "hd graphics")):
        return "intel"
    return "other"


def detect_gpus() -> List[GPU]:
    exe = shutil.which("nvidia-smi")
    if exe:
        out = _run([exe, "--query-gpu=index,name,memory.total,memory.used,memory.free,"
                         "compute_cap,driver_version,clocks.max.memory",
                    "--format=csv,noheader,nounits"])
        if out:
            gpus = parse_nvidia_smi_csv(out)
            for g in gpus:
                g.vendor = "nvidia"
                g.backend = "cuda"
            if gpus:
                return gpus
    return detect_other_gpus()


_SKIP_DISPLAY = (
    "microsoft basic", "remote desktop", "teams ", "virtualbox", "vmware",
    "hyper-v", "citrix", "parsec", "idc ", "standard vga",
)


def detect_other_gpus(controllers: Optional[List[Dict[str, Any]]] = None) -> List[GPU]:
    """AMD / Intel / other adapters from Windows, when nvidia-smi is missing."""
    if controllers is None:
        controllers = []
    gpus: List[GPU] = []
    for i, c in enumerate(controllers):
        name = str(c.get("name") or "").strip()
        if not name or any(s in name.lower() for s in _SKIP_DISPLAY):
            continue
        vendor = _vendor_of(name)
        ram = c.get("ram")
        vram = None
        try:
            if ram:
                vram = int(ram) / GIB
                # Win32 AdapterRAM is a 32-bit field and is often wrong above ~4 GB.
                if vram < 0.25 or vram > 32:
                    vram = None
        except (TypeError, ValueError):
            vram = None
        gpus.append(GPU(
            index=i, name=name,
            vram_total_gb=round(vram, 2) if vram else 0.0,
            vram_used_gb=0.0,
            vram_free_gb=round(vram, 2) if vram else 0.0,
            vendor=vendor,
            backend="vulkan" if vendor in {"amd", "intel", "other"} else None,
        ))
    return gpus


def detect_cuda_driver_version() -> Optional[str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    out = _run([exe]) or ""
    m = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", out)
    return m.group(1) if m else None


class _MEMSTATUS(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]


def detect_ram() -> tuple[float, float]:
    if os.name == "nt":
        st = _MEMSTATUS()
        st.dwLength = ctypes.sizeof(_MEMSTATUS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return round(st.ullTotalPhys / GIB, 1), round(st.ullAvailPhys / GIB, 1)
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        avail = os.sysconf("SC_AVPHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        return round(pages * size / GIB, 1), round(avail * size / GIB, 1)
    except (ValueError, OSError, AttributeError):
        return 0.0, 0.0


_PS_SCRIPT = r"""
$ErrorActionPreference='SilentlyContinue'
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$mem = @(Get-CimInstance Win32_PhysicalMemory)
$procs = @(Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and $_.Name -notmatch '^(powershell|pwsh|cmd|python)' -and ($_.Name -match '^(llama-server|llamafile|ollama|koboldcpp|lms)' -or $_.CommandLine -match 'llama-server|llamafile') } | ForEach-Object { [pscustomobject]@{pid=$_.ProcessId; name=$_.Name; cmd=$_.CommandLine} })
$plan = (powercfg /getactivescheme) -join ' '
$gpus = @(Get-CimInstance Win32_VideoController | ForEach-Object { [pscustomobject]@{name=$_.Name; ram=$_.AdapterRAM} })
[pscustomobject]@{
  cpu_name = $cpu.Name.Trim(); cores = $cpu.NumberOfCores; threads = $cpu.NumberOfLogicalProcessors;
  ram_speed = ($mem | Measure-Object -Property ConfiguredClockSpeed -Maximum).Maximum; ram_sticks = $mem.Count;
  procs = $procs; plan = $plan; gpus = $gpus
} | ConvertTo-Json -Depth 4 -Compress
"""


def _windows_details() -> Dict[str, Any]:
    if os.name != "nt":
        return {}
    out = _run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _PS_SCRIPT], timeout=30)
    if not out:
        return {}
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return {}


def ollama_loaded_models(host: str = "http://127.0.0.1:11434") -> Optional[List[Dict[str, Any]]]:
    """Models Ollama currently holds in memory, or None if Ollama is not reachable."""
    try:
        with urllib.request.urlopen(host + "/api/ps", timeout=2) as r:
            return json.loads(r.read().decode()).get("models", [])
    except Exception:
        return None


def detect(include_servers: bool = True) -> Hardware:
    info = _windows_details()
    total, free = detect_ram()
    logical = os.cpu_count() or 1
    cores = int(info.get("cores") or max(1, logical // 2))
    plan = info.get("plan")
    if plan:
        m = re.search(r"\(([^)]+)\)", plan)
        plan = m.group(1) if m else plan.strip()
    hw = Hardware(
        os=f"{platform.system()} {platform.release()}",
        cpu_name=str(info.get("cpu_name") or platform.processor() or "unknown CPU"),
        cpu_cores=cores,
        cpu_threads=int(info.get("threads") or logical),
        ram_total_gb=total,
        ram_free_gb=free,
        ram_speed_mts=int(info["ram_speed"]) if info.get("ram_speed") else None,
        ram_sticks=int(info["ram_sticks"]) if info.get("ram_sticks") else None,
        gpus=detect_gpus(),
        cuda_driver_version=detect_cuda_driver_version(),
        power_plan=plan,
    )
    if not hw.gpus:
        raw = info.get("gpus") or []
        if isinstance(raw, dict):
            raw = [raw]
        hw.gpus = detect_other_gpus(raw)
    if include_servers:
        procs = info.get("procs") or []
        if isinstance(procs, dict):
            procs = [procs]
        for p in procs:
            name = str(p.get("name") or "")
            cmd = str(p.get("cmd") or "")
            if name.lower().startswith("ollama") and "runner" not in cmd:
                continue  # the Ollama app/service itself holds no model
            hw.servers.append(ModelServer(kind=name, pid=p.get("pid"), detail=cmd[:300]))
        for m in ollama_loaded_models() or []:
            hw.servers.append(ModelServer(kind="ollama-model", pid=None, detail=m.get("name", "?"),
                                          vram_gb=round(m.get("size_vram", 0) / GIB, 2)))
    if not hw.gpus:
        hw.notes.append("No graphics card was found. Plans will use the CPU only.")
    elif all(g.vendor != "nvidia" for g in hw.gpus):
        names = ", ".join(g.name for g in hw.gpus)
        unknown = [g for g in hw.gpus if g.vram_total_gb <= 0]
        if unknown:
            hw.notes.append(
                f"Found a graphics card ({names}) but could not read how much video memory it has. "
                "WinOpt will plan for the CPU unless you pass --vram with the size in GB. "
                "For AMD or Intel, use a Vulkan build of llama.cpp."
            )
        else:
            hw.notes.append(
                f"Found a non-NVIDIA graphics card ({names}). "
                "Use a Vulkan build of llama.cpp (see 'winopt setup' or the llama.cpp releases page)."
            )
    return hw


def vram_budget_gb(hw: Hardware, reserve_gb: float = 0.6, plan_as_if_free: Optional[bool] = None) -> tuple[float, str]:
    """How much VRAM a new model may use, and a plain-language reason.

    If other model servers are running they are assumed to be closed first
    (they would be stopped before starting the new model), unless
    plan_as_if_free is False. Otherwise the currently free VRAM is used.
    """
    g = hw.gpu
    if g is None or g.vram_total_gb <= 0:
        if g is None:
            return 0.0, "no GPU"
        return 0.0, (f"found {g.name} but could not read its video memory; "
                     "pass --vram <GB> if you know the size")
    others = [s for s in hw.servers]
    if plan_as_if_free is None:
        plan_as_if_free = bool(others)
    if plan_as_if_free and others:
        # Windows desktop + apps typically hold 0.5-1.5 GB; keep the reserve
        # plus a desktop allowance.
        desktop = 0.5
        budget = g.vram_total_gb - desktop - reserve_gb
        why = (f"{len(others)} model server(s) are running now and using VRAM; planning as if they "
               f"are closed first ({g.vram_total_gb:.1f} GB total - {desktop} GB desktop - {reserve_gb} GB safety)")
    else:
        budget = g.vram_free_gb - reserve_gb
        why = f"{g.vram_free_gb:.1f} GB free now - {reserve_gb} GB safety"
    return max(0.0, round(budget, 2)), why
