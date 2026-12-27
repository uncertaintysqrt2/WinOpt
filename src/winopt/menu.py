"""Interactive menu: pick a model from a numbered list, then pick what to do."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from . import config
from .model import GB


def _ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        return "q"


def _pick_model() -> str | None:
    models = config.list_models()
    print("\nModels found:")
    if not models:
        folders = config.resolve_model_dirs()
        print("  (none yet)")
        print("  Put .gguf model files in:")
        for d in folders:
            print(f"    {d}")
        print("  Subfolders are fine.")
    for i, m in enumerate(models, 1):
        try:
            size = m.stat().st_size / GB
        except OSError:
            size = 0
        print(f"  {i:2}. {m.name:60} {size:6.2f} GB   ({m.parent})")
    print("  Or type a full .gguf path or an Ollama model name.  Q = quit")
    while True:
        a = _ask("Model number: ").strip('"')
        if a.lower() in ("q", "quit", "exit"):
            return None
        if a.isdigit() and 1 <= int(a) <= len(models):
            return str(models[int(a) - 1])
        if a:
            return a


def run_menu() -> int:
    from .cli import main as cli_main

    print("=" * 70)
    print(" WinOpt - pick the fastest llama.cpp settings for a model on this PC")
    print("=" * 70)
    while True:
        print("\n  1. Show my hardware\n  2. Check everything works (diagnose)\n"
              "  3. Pick a model\n  4. Download llama.cpp (if it is not installed)\n  Q. Quit")
        c = _ask("Choice: ").lower()
        if c in ("q", "quit", "exit"):
            return 0
        if c == "1":
            cli_main(["profile"])
        elif c == "2":
            cli_main(["diagnose"])
        elif c == "4":
            cli_main(["setup"])
        elif c == "3":
            model = _pick_model()
            if not model:
                continue
            while True:
                print(f"\nModel: {model}")
                print("  1. Show recommended settings\n  2. Save a launcher (.bat)\n"
                      "  3. Benchmark the recommended settings\n  4. Benchmark variants and save the fastest launcher\n"
                      "  5. Start this model now (new window)\n  B. Back")
                a = _ask("Choice: ").lower()
                if a == "1":
                    cli_main(["recommend", model])
                elif a == "2":
                    cli_main(["recommend", model, "--bat"])
                elif a == "3":
                    cli_main(["bench", model])
                elif a == "4":
                    cli_main(["bench", model, "--tune", "--save-bat"])
                elif a == "5":
                    bat = config.ROOT / "launchers" / f"{Path(model).stem}.bat"
                    if not bat.exists():
                        cli_main(["recommend", model, "--bat"])
                    if bat.exists() and os.name == "nt":
                        subprocess.Popen(["cmd", "/c", "start", "", str(bat)])
                        print(f"Started {bat.name} in a new window.")
                else:
                    break
