"""Settings file (winopt.json in the WinOpt folder) and finding llama-server."""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

# Folder that contains start-winopt.bat, models\, src\, ...
ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "winopt.json"
EXAMPLE_CONFIG_PATH = ROOT / "winopt.example.json"

# Relative paths are resolved against ROOT so the project can be moved or cloned.
DEFAULTS: Dict[str, Any] = {
    "llama_server": "",
    "model_dirs": ["models"],
    "bench_port": 8099,
    "serve_port": 8080,
    "vram_reserve_gb": 0.6,
}

LLAMA_CPP_RELEASES = "https://github.com/ggml-org/llama.cpp/releases"

_SERVER_NAMES = ("llama-server.exe", "llama-server")


def load() -> Dict[str, Any]:
    cfg = dict(DEFAULTS)
    cfg["model_dirs"] = list(DEFAULTS["model_dirs"])
    if CONFIG_PATH.exists():
        try:
            loaded = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg.update(loaded)
        except (OSError, json.JSONDecodeError):
            pass
    if not cfg.get("model_dirs"):
        cfg["model_dirs"] = list(DEFAULTS["model_dirs"])
    return cfg


def save(cfg: Dict[str, Any]) -> None:
    out = dict(cfg)
    # Store folders that live inside this project as relative paths.
    dirs = []
    for d in out.get("model_dirs") or []:
        dirs.append(_maybe_relative(d))
    out["model_dirs"] = dirs
    if out.get("llama_server"):
        out["llama_server"] = _maybe_relative(out["llama_server"])
    CONFIG_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def _maybe_relative(value: str) -> str:
    try:
        p = Path(value)
        if p.is_absolute():
            rel = p.resolve().relative_to(ROOT.resolve())
            return str(rel).replace("\\", "/")
    except (ValueError, OSError):
        pass
    return value


def resolve_path(value: str | Path) -> Path:
    p = Path(value)
    if not p.is_absolute():
        p = ROOT / p
    return p


def resolve_model_dirs(cfg: Optional[Dict[str, Any]] = None) -> List[Path]:
    cfg = cfg or load()
    return [resolve_path(d) for d in cfg.get("model_dirs") or []]


def find_llama_server(cfg: Optional[Dict[str, Any]] = None, override: Optional[str] = None) -> Optional[Path]:
    """Locate llama-server.

    Order: the path you passed in, then winopt.json, then the WINOPT_LLAMA_SERVER
    environment variable, then a llama.cpp\\ or bin\\ folder next to this
    program, then common install locations elsewhere on this PC (see
    _system_servers), then PATH.
    """
    cfg = cfg or load()
    candidates: List[Path] = []
    if override:
        candidates.append(Path(override))
    cfg_path = (cfg or {}).get("llama_server") or ""
    if str(cfg_path).strip():
        candidates.append(resolve_path(str(cfg_path).strip()))
    env = os.environ.get("WINOPT_LLAMA_SERVER")
    if env:
        candidates.append(Path(env))
    for c in candidates:
        got = _existing_file(c)
        if got:
            return got
    for c in _bundled_servers():
        got = _existing_file(c)
        if got:
            return got
    for c in _system_servers():
        got = _existing_file(c)
        if got:
            return got
    for name in _SERVER_NAMES:
        w = shutil.which(name)
        if w:
            return _existing_file(Path(w)) or Path(w)
    return None


def _existing_file(p: Path) -> Optional[Path]:
    try:
        if p.is_file():
            return p.resolve()
    except OSError:
        return None
    return None


def _bundled_servers():
    for folder in (ROOT / "llama.cpp", ROOT / "bin"):
        yield from _servers_in(folder)


def _servers_in(folder: Path):
    """Yield llama-server executables in folder and one level of subfolders."""
    if not folder.is_dir():
        return
    search = [folder]
    try:
        search += [p for p in folder.iterdir() if p.is_dir()]
    except OSError:
        pass
    # Common layout from a manual source build.
    search.append(folder / "build" / "bin" / "Release")
    search.append(folder / "build" / "bin")
    for d in search:
        for name in _SERVER_NAMES:
            p = d / name
            if p.is_file():
                yield p


def _system_server_folders() -> List[Path]:
    """Likely llama.cpp install folders elsewhere on this PC (fast, no deep scan)."""
    folders: List[Path] = []
    seen = set()

    def add(p: Path) -> None:
        try:
            key = str(p).lower()
        except Exception:
            return
        if key not in seen:
            seen.add(key)
            folders.append(p)

    # LLAMA_CPP_PATH if the user already points tools at a build.
    env_dir = os.environ.get("LLAMA_CPP_PATH")
    if env_dir:
        add(Path(env_dir))

    # llama.cpp next to, or a few levels above, WinOpt / the working folder.
    # Covers a zip unzipped as e.g. C:\\WinOpt-main\\WinOpt-main\\ with a
    # llama.cpp folder sitting beside the outer folder.
    for base in (ROOT, Path.cwd()):
        cur: Optional[Path] = base
        for _ in range(4):
            if cur is None:
                break
            add(cur / "llama.cpp")
            add(cur / "bin")
            add(cur)
            if cur.parent == cur:
                break
            cur = cur.parent

    # Home folder install and typical download/unzip spots.
    home = Path.home()
    for rel in ("llama.cpp", "Downloads/llama.cpp", "Desktop/llama.cpp", "Documents/llama.cpp"):
        add(home / rel)

    # Drive roots and Program Files on every drive that exists.
    for letter in "CDEFGHIJKLMNOPQRSTUVWXYZAB":
        drive = Path(f"{letter}:/")
        try:
            if not drive.exists():
                continue
        except OSError:
            continue
        add(drive / "llama.cpp")
        add(drive / "Program Files" / "llama.cpp")
        add(drive / "Program Files (x86)" / "llama.cpp")
        # Top-level folders on the drive whose name mentions llama, plus a
        # llama.cpp folder inside such a folder (the double-nested zip case).
        try:
            entries = [p for p in drive.iterdir() if p.is_dir() and "llama" in p.name.lower()]
        except OSError:
            entries = []
        for entry in entries:
            add(entry)
            add(entry / "llama.cpp")
            add(entry / "bin")
    return folders


def _system_servers():
    for folder in _system_server_folders():
        yield from _servers_in(folder)


def missing_server_message() -> str:
    return (
        "WinOpt needs llama-server, the llama.cpp program that actually runs the model.\n"
        "\n"
        "It looked in this order:\n"
        "  1. the path you passed with --server\n"
        "  2. \"llama_server\" in winopt.json (your local settings file)\n"
        "  3. the WINOPT_LLAMA_SERVER environment variable\n"
        f"  4. a llama.cpp or bin folder here: {ROOT}\n"
        "  5. common install locations on this PC (a llama.cpp folder on any\n"
        "     drive, in Program Files, your home folder, or beside/a few\n"
        "     folders above the WinOpt folder, and LLAMA_CPP_PATH)\n"
        "  6. your PATH\n"
        "\n"
        "Nothing was found. Download an official Windows build from:\n"
        f"  {LLAMA_CPP_RELEASES}\n"
        "\n"
        "Pick one zip (x64, unless you have a Windows-on-ARM PC):\n"
        "  - NVIDIA graphics card: llama-b*-bin-win-cuda-13.*-x64.zip if your\n"
        "    driver is CUDA 13, otherwise the cuda-12.4 zip. Also grab the\n"
        "    matching cudart-llama-bin-win-cuda-*-x64.zip and unzip it into\n"
        "    the same folder (it holds the CUDA runtime files).\n"
        "  - AMD or Intel graphics card (Vulkan): llama-b*-bin-win-vulkan-x64.zip\n"
        "  - No graphics card: llama-b*-bin-win-cpu-x64.zip\n"
        "\n"
        f"Unzip into:\n  {ROOT / 'llama.cpp'}\n"
        "\n"
        "Or run:  start-winopt.bat setup\n"
        "which can download the right zip for this PC."
    )


# Names like model-00002-of-00003.gguf are later parts of a split model.
_SPLIT = re.compile(r"^(.*)-(\d+)-of-(\d+)\.gguf$", re.IGNORECASE)


def is_mmproj(path: Path) -> bool:
    return "mmproj" in path.name.lower()


def is_primary_split(path: Path) -> bool:
    m = _SPLIT.match(path.name)
    return (not m) or int(m.group(2)) == 1


def split_parts(path: Path) -> List[Path]:
    """All pieces of a split GGUF, starting with the first part. One item if not split."""
    m = _SPLIT.match(path.name)
    if not m:
        return [path]
    prefix, idx_s, total_s = m.group(1), m.group(2), m.group(3)
    width = len(idx_s)
    total = int(total_s)
    parts: List[Path] = []
    for i in range(1, total + 1):
        p = path.with_name(f"{prefix}-{i:0{width}d}-of-{total_s}.gguf")
        if p.is_file():
            parts.append(p)
    return parts or [path]


def list_models(cfg: Optional[Dict[str, Any]] = None) -> List[Path]:
    """GGUF files in the configured model folders.

    Subfolders are included. Vision projectors (mmproj) and later parts of a
    split model (00002-of-0000N) are skipped so each model appears once.
    """
    cfg = cfg or load()
    out: List[Path] = []
    seen = set()
    for folder in resolve_model_dirs(cfg):
        if not folder.is_dir():
            continue
        try:
            files = sorted(folder.rglob("*.gguf"))
        except OSError:
            continue
        for f in files:
            try:
                if is_mmproj(f) or not is_primary_split(f):
                    continue
            except OSError:
                continue
            key = str(f.resolve()).lower() if f.exists() else str(f).lower()
            if key not in seen:
                seen.add(key)
                out.append(f)
    return out
