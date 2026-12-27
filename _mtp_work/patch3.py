from pathlib import Path
R = Path(r"D:\winopt")
def S(path, old, new, count=1):
    p = R / path
    t = p.read_bytes().decode("utf-8")
    nl = "\r\n" if "\r\n" in t else "\n"
    old2 = old.replace("\n", nl); new2 = new.replace("\n", nl)
    assert t.count(old2) == count, (path, old[:70], t.count(old2))
    p.write_bytes(t.replace(old2, new2).encode("utf-8"))
cli = r"src\winopt\cli.py"
S(cli, "import json\nimport re\n", "import json\nimport math\nimport re\n")
S(cli, "from .planner import Plan, estimate_memory, estimate_speed, make_plan", "from .planner import MTP_DEFAULT_N_MAX, Plan, Settings, estimate_memory, estimate_speed, make_plan")

# README
S("README.md", "| `bench MODEL` | Start the model and measure tokens per second. `--tune` tries a few variants and keeps the fastest. `--save-bat` writes a starter with those settings. |",
"| `bench MODEL` | Start the model and measure tokens per second. `--tune` tries a few variants and keeps the fastest (including MTP speculation when the model file has MTP heads; `--no-mtp` skips that). `--save-bat` writes a starter with those settings. |")
t=(R/"README.md").read_bytes().decode()
nl = "\r\n" if "\r\n" in t else "\n"
add = nl.join(["", "## MTP speculation in `bench --tune`", "",
"If a model file contains multi-token-prediction (MTP) heads (`nextn_predict_layers` > 0 in the GGUF), `bench --tune` also measures",
"`--spec-type draft-mtp --spec-draft-n-max N` for N = 3, 2 and 1. MTP needs about 1.2 GB more video memory, so those candidates are",
"re-planned with more experts in RAM (`--n-cpu-moe` stepped up until the estimate fits; one probe with one expert layer fewer is also",
"tried, and the measured VRAM still has to clear the usual 0.15 GB spill guard). MTP is never combined with n-gram speculation or the expert cache.",
"",
"MTP is fast on code and repeated text but can be slower on new prose, so it is judged against the best non-MTP variant: it is chosen only if",
"its new-text/code average (geometric mean) is at least 5% better **and** its new-text speed is at least 85% of the best non-MTP variant's.",
"The summary prints both numbers side by side (and how many drafted tokens were accepted), and the same figures go into `results.json`",
"(`mtp_tradeoff`) and into the comment of the saved `.bat`. Non-MTP variants are judged exactly as before. Add `--no-mtp` to skip all of this.",
""])
(R/"README.md").write_bytes((t.rstrip("\r\n") + nl + add).encode())
print("ok")
