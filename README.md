# WinOpt

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

WinOpt looks at your PC and a model file, picks the fastest settings to run that model, and can write a ready-to-run starter or time the real speed.

You drop any `.gguf` model file into the `models` folder, run `start-winopt.bat`, and pick the model from a list. Subfolders are fine.

It uses only what comes with Python (3.10 or later). There is nothing to pip-install.

## What you need

1. **Python 3.10+** on your PATH (or set `WINOPT_PYTHON` to `python.exe`).
2. **llama-server**, the llama.cpp program that runs the model. You can:
   - run `start-winopt.bat setup` and let WinOpt download the official build that matches this PC, or
   - download a zip yourself from [the llama.cpp releases page](https://github.com/ggml-org/llama.cpp/releases) and unzip it into a `llama.cpp` folder next to this README.
3. **Model files.** Put `.gguf` files in `models\`.

Which llama.cpp zip to get, if you download it by hand:

- NVIDIA graphics card: the `win-cuda-13.*-x64` zip if your driver is CUDA 13, otherwise `win-cuda-12.4-x64`. Also unzip the matching `cudart-llama-bin-win-cuda-*-x64.zip` into the same folder.
- AMD or Intel graphics card: `win-vulkan-x64`.
- No graphics card: `win-cpu-x64`.

## Quick start

1. Copy or clone this folder to your PC.
2. Put one or more `.gguf` model files in `models\` (subfolders are OK).
3. Double-click `start-winopt.bat`. If llama-server is not installed yet, choose "Download llama.cpp" (menu item 4), or run `start-winopt.bat setup`.
4. Pick a model, then show the recommended settings, save a starter, or run a speed test.

Or from a command prompt in this folder:

```bat
start-winopt.bat list
start-winopt.bat recommend "models\my-model.gguf" --bat
start-winopt.bat bench     "models\my-model.gguf" --tune --save-bat
start-winopt.bat setup
```

`python -m winopt ...` also works if `src` is on `PYTHONPATH` (the `.bat` file sets that for you).

Starters are saved in `launchers\`. Double-click one to start that model, then open http://127.0.0.1:8080 in a browser.

## Commands

| Command | What it does |
|---|---|
| `profile` | What hardware this PC has, and how much video memory is free. |
| `diagnose` | Checks that Python, llama-server, and (if you have one) the graphics card are ready. |
| `list` | Model files in `models\`. |
| `analyze MODEL` | What is inside a model file (size, layers, compression, experts). |
| `recommend MODEL` | Best settings, a ready-to-run command, and optionally a `.bat` starter (`--bat`). |
| `bench MODEL` | Start the model and measure tokens per second. `--tune` tries a few variants and keeps the fastest (including MTP speculation when the model file has MTP heads; `--no-mtp` skips that). `--save-bat` writes a starter with those settings. |
| `setup` | Download an official llama.cpp build into `llama.cpp\`. |
| `config` | Show or change local settings (`--server PATH`, `--add-dir DIR`). These are saved in `winopt.json` on this PC only. |
| `menu` | The interactive menu (also what you get with no arguments). |

Useful options for `recommend` and `bench`: `--ctx N` (context length), `--kv f16|q8_0`, `--vram GB` (plan for a given amount of video memory), `--server PATH`, `--use-free-vram` (plan around models that are already loaded).

## How it picks settings

- If the whole model fits in video memory, it runs entirely on the graphics card, with the largest context that still fits.
- If a mixture-of-experts model is too big, the expert weights of some layers stay in ordinary RAM (`--n-cpu-moe`). That is usually much faster than stuffing the leftovers into slow shared memory.
- If a regular (dense) model is too big, as many layers as will fit go on the card (`-ngl`).
- If there is no usable graphics card, it plans for the CPU only.

A built-in speed test can try a few of these options and keep the winner. Filling the card to the brim is rejected, because Windows then spills into shared memory and reading the prompt gets much slower.

## Example results (measured on an RTX 5060 Ti 16 GB)

These numbers came from a real with/without test on 20 November 2026, using llama.cpp on this kind of card. "Without" is a plain start. "With" is what WinOpt picked. Speeds are tokens per second, writing new text or repeating code, plus how fast the prompt was read.

| Model | New text, plain | New text, WinOpt | Repeated code, plain | Repeated code, WinOpt | Prompt, plain | Prompt, WinOpt |
|---|---:|---:|---:|---:|---:|---:|
| GLM-4.7-Flash (too big for 16 GB) | base 12.8 | **67.5** (5.3×) | 7.9 | **64.6** (8.2×) | 107 | **1184** (11×) |
| Qwen3-Coder-30B (too big for 16 GB) | base 14.9 | **62.8** (4.2×) | 11.7 | **60.0** (5.1×) | 163 | **1062** (6.5×) |
| Muse-Glimmer-30B (barely fits) |base  20.6 | 21.6 (0.93×) | 20.4 | **131.2** (6.4×) | 190 | **899** (4.7×) |
| gpt-oss-20b | base 123.1 | 124.8 | 122.3 | 174.2 (1.4×) | 4824 | 4810 |
| gemma-4-E4B Q8_0 | base 67.8 | 69.1 | 67.8 | **397.5** (5.9×) | 4792 | 7060 |
| Bonsai-27B | base 67.8 | 68.1 | 67.3 | **283.6** (4.2×) | 1071 | 1060 |
| Qwen3.5-9B | base 63.2 | 63.8 | 63.3 | 113.0 (1.8×) | 2972 | 3010 |
| DeepSeek-R1-Qwen3-8B | base 48.5 | 49.2 | 47.8 | **351.3** (7.3×) | 3793 | 3837 |

On models that already fit, new-text speed barely changes. The big gains are: keeping too-big models out of slow shared memory, and a guessing trick for repeated text (such as rewriting code). Your speed will differ on a different card.

## Settings on this PC

The first time you run `config --server` or `setup`, WinOpt may write a `winopt.json` next to this README. That file is only for this computer (it is not uploaded with the project). A starter template is in `winopt.example.json`.

```json
{
  "llama_server": "",
  "model_dirs": ["models"],
  "bench_port": 8099,
  "serve_port": 8080,
  "vram_reserve_gb": 0.6
}
```

`llama_server` can be left blank if llama-server is in `llama.cpp\` or on your PATH. You can also set the `WINOPT_LLAMA_SERVER` environment variable. Raise `vram_reserve_gb` if the screen is plugged into the same card, or you use the card for other things while a model runs.

## Limitations

- GGUF files only (the format llama.cpp uses). A HuggingFace folder of `.safetensors` files will not run until it is converted to GGUF.
- One graphics card is planned for. Multi-card splits are not planned.
- NVIDIA cards are detected in detail (memory used and free). AMD and Intel cards are detected by name; if their memory size cannot be read, pass `--vram` or use the CPU plan. For those cards, install a Vulkan build of llama.cpp.
- Ollama can be used as a source or a target, but Ollama cannot keep only the expert weights in RAM, so a big mixture-of-experts model is usually slower there than with the WinOpt starter.
- The speed guess is rough. Trust `bench` for real numbers.
- Close other model windows before a speed test. WinOpt never stops other programs.

## Tests

```bat
cd /d path\to\winopt
python -m pytest tests
```

The tests build tiny fake model files, so they do not need a graphics card. If you have real models in `models\`, one extra test will read those too.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## HuggingFace Downloader

This repo includes a HuggingFace downloader utility. You can download compatible models directly using:

 Windows - double click the bat file. A gui will open and the url the model on Huggingface can be enetered to download the models. 
links to models tested :

https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/tree/main
https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/tree/main
https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/main


```bat
python -m winopt hf-download "model-id" [--output-dir models]
```

or run:

```bat
start-winopt.bat hf-download "model-id"
```

from the interactive menu (option available in the `menu` command). This downloads GGUF-converted models from Hugging Face Hub and places them in the `models\` folder, ready for WinOpt to profile and benchmark.

Supported models are those already converted to GGUF format on Hugging Face Hub (e.g., via `unsloth` or `llama.cpp` conversion scripts). The downloader handles cache management, progress display, and placing files in the correct directory.

See the `src/winopt/hf_downloader.py` module for the implementation, or type `start-winopt.bat hf-download --help` for command-line options.

## MTP speculation in `bench --tune`

If a model file contains multi-token-prediction (MTP) heads (`nextn_predict_layers` > 0 in the GGUF), `bench --tune` also measures
`--spec-type draft-mtp --spec-draft-n-max N` for N = 3, 2 and 1. MTP needs about 1.2 GB more video memory, so those candidates are
re-planned with more experts in RAM (`--n-cpu-moe` stepped up until the estimate fits; probes with one and two expert layers fewer in RAM are also
tried, and the measured VRAM still has to clear the usual 0.15 GB spill guard). MTP is never combined with n-gram speculation or the expert cache.

MTP is fast on code and repeated text but can be slower on new prose, so it is judged against the best non-MTP variant: it is chosen only if
its new-text/code average (geometric mean) is at least 5% better **and** its new-text speed is at least 85% of the best non-MTP variant's.
The summary prints both numbers side by side (and how many drafted tokens were accepted), and the same figures go into `results.json`
(`mtp_tradeoff`) and into the comment of the saved `.bat`. Non-MTP variants are judged exactly as before. Add `--no-mtp` to skip all of this.
