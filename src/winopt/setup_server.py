"""Optional helper: download an official llama.cpp Windows build into this folder."""
from __future__ import annotations

import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from . import config
from .hardware import Hardware

API_LATEST = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
RELEASES = config.LLAMA_CPP_RELEASES
UA = "WinOpt (https://github.com/ggml-org/llama.cpp)"


def _p(msg: str) -> None:
    print(msg, flush=True)


def detect_kind(hw: Optional[Hardware] = None, kind: Optional[str] = None) -> str:
    if kind in {"cuda", "vulkan", "cpu"}:
        return kind
    if hw and hw.gpu:
        name = (hw.gpu.name or "").lower()
        vendor = (getattr(hw.gpu, "vendor", None) or "").lower()
        if vendor == "nvidia" or "nvidia" in name or "geforce" in name or "rtx " in name:
            return "cuda"
        if vendor in {"amd", "intel"} or "radeon" in name or "arc " in name or "iris" in name:
            return "vulkan"
        # A GPU we could see but not classify: Vulkan is the portable GPU build.
        return "vulkan"
    return "cpu"


def _cuda_target(hw: Optional[Hardware]) -> Tuple[int, int]:
    """Highest CUDA major.minor we should ask for, based on the driver."""
    ver = (hw.cuda_driver_version if hw else None) or ""
    m = re.match(r"(\d+)\.(\d+)", ver)
    if m:
        return int(m.group(1)), int(m.group(2))
    return 13, 99  # prefer the newest 13.x zip if the driver version is unknown


def _cuda_score(name: str, target: Tuple[int, int]) -> Optional[Tuple[int, int]]:
    m = re.search(r"win-cuda-(\d+)\.(\d+)-x64\.zip$", name, re.I)
    if not m:
        return None
    major, minor = int(m.group(1)), int(m.group(2))
    if (major, minor) > target:
        return None
    return (major, minor)


def pick_assets(assets: List[dict], kind: str, hw: Optional[Hardware] = None) -> List[dict]:
    """Choose the zip(s) to download from a GitHub release asset list."""
    names = {a.get("name", ""): a for a in assets if a.get("name") and a.get("browser_download_url")}
    if kind == "cpu":
        a = names.get(next((n for n in names if re.search(r"bin-win-cpu-x64\.zip$", n, re.I)), ""))
        return [a] if a else []
    if kind == "vulkan":
        a = names.get(next((n for n in names if re.search(r"bin-win-vulkan-x64\.zip$", n, re.I)), ""))
        return [a] if a else []
    # CUDA: newest zip the driver can run, plus the matching runtime zip.
    target = _cuda_target(hw)
    scored = []
    for n, a in names.items():
        if n.lower().startswith("cudart"):
            continue
        s = _cuda_score(n, target)
        if s:
            scored.append((s, a))
    if not scored:
        return []
    scored.sort(key=lambda x: x[0])
    bin_asset = scored[-1][1]
    chosen = [bin_asset]
    m = re.search(r"win-cuda-(\d+\.\d+)-x64\.zip$", bin_asset["name"], re.I)
    if m:
        tag = m.group(1)
        runtime = next((a for n, a in names.items()
                        if n.lower().startswith("cudart") and f"cuda-{tag}-x64.zip" in n.lower()), None)
        if runtime:
            chosen.append(runtime)
    return chosen


def fetch_latest_release(opener: Optional[Callable] = None) -> dict:
    req = urllib.request.Request(API_LATEST, headers={"User-Agent": UA, "Accept": "application/vnd.github+json"})
    open_fn = opener or urllib.request.urlopen
    with open_fn(req, timeout=30) as r:
        return json.loads(r.read().decode())


def _download(url: str, dest: Path, opener: Optional[Callable] = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    open_fn = opener or urllib.request.urlopen
    with open_fn(req, timeout=300) as r, dest.open("wb") as out:
        while True:
            chunk = r.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)


def _extract(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        # If the zip is a single top-level folder, flatten it into dest.
        names = [n for n in zf.namelist() if n and not n.endswith("/")]
        prefixes = {n.split("/")[0] for n in zf.namelist() if n}
        flatten = len(prefixes) == 1 and all("/" in n or n.endswith("/") for n in zf.namelist() if n)
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if flatten and "/" in name:
                name = name.split("/", 1)[1]
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as out:
                out.write(src.read())


def install(kind: Optional[str] = None, hw: Optional[Hardware] = None, force: bool = False,
            dest: Optional[Path] = None, opener: Optional[Callable] = None) -> Optional[Path]:
    """Download and unzip llama.cpp into dest (default: <WinOpt>/llama.cpp)."""
    dest = dest or (config.ROOT / "llama.cpp")
    existing = config.find_llama_server()
    if existing and dest in existing.parents and not force:
        _p(f"llama-server is already here:\n  {existing}\nUse --force to download again.")
        return existing
    kind = detect_kind(hw, kind)
    _p(f"Looking up the latest official llama.cpp release for a {kind} build...")
    try:
        rel = fetch_latest_release(opener)
    except Exception as exc:
        _p(f"Could not reach GitHub ({exc}).\nDownload a zip by hand from:\n  {RELEASES}")
        return None
    tag = rel.get("tag_name") or rel.get("name") or "latest"
    assets = pick_assets(rel.get("assets") or [], kind, hw)
    if not assets:
        _p(f"No Windows {kind} zip was listed on {tag}. See:\n  {RELEASES}")
        return None
    staging = dest.parent / ".winopt-download"
    if staging.exists():
        import shutil
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        for a in assets:
            name = a["name"]
            _p(f"Downloading {name} ({tag})...")
            zpath = staging / name
            try:
                _download(a["browser_download_url"], zpath, opener)
            except Exception as exc:
                _p(f"Download failed ({exc}).\nGet it by hand from:\n  {RELEASES}")
                return None
            _p(f"Unpacking into {dest}...")
            _extract(zpath, dest)
        server = next(iter(config._bundled_servers()), None)
        # _bundled_servers looks at ROOT, which is dest.parent when dest is ROOT/llama.cpp
        if server is None:
            for name in ("llama-server.exe", "llama-server"):
                p = dest / name
                if p.is_file():
                    server = p
                    break
        if server is None:
            _p("The zip unpacked, but llama-server.exe was not inside it.")
            return None
        _p(f"Ready: {server}")
        if kind == "cuda" and not list(dest.glob("cudart64_*.dll")) and not list(server.parent.glob("cudart64_*.dll")):
            _p("NOTE: the CUDA runtime files (cudart64_*.dll) were not found. "
               "If llama-server fails to start, also unzip the matching "
               "cudart-llama-bin-win-cuda-*-x64.zip into the same folder.")
        return server
    finally:
        import shutil
        shutil.rmtree(staging, ignore_errors=True)


def run_setup(kind: Optional[str] = None, force: bool = False, hw: Optional[Hardware] = None) -> int:
    path = install(kind=kind, hw=hw, force=force)
    return 0 if path else 1
