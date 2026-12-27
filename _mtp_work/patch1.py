import re, sys
from pathlib import Path
R = Path(r"D:\winopt")
def sub(path, old, new, count=1):
    p = R / path
    t = p.read_text(encoding="utf-8")
    assert t.count(old) == count, (path, old[:60], t.count(old))
    p.write_text(t.replace(old, new), encoding="utf-8", newline="")  # keep content; newline handled below
    
def rd(path): return (R/path).read_text(encoding="utf-8")
# detect newline style
crlf = "\r\n" in rd(r"src\winopt\cli.py")
print("crlf", crlf)
def S(path, old, new, count=1):
    p = R / path
    t = p.read_bytes().decode("utf-8")
    nl = "\r\n" if "\r\n" in t else "\n"
    old2 = old.replace("\n", nl); new2 = new.replace("\n", nl)
    assert t.count(old2) == count, (path, old[:70], t.count(old2))
    p.write_bytes(t.replace(old2, new2).encode("utf-8"))

# ---------------- planner.py
pl = r"src\winopt\planner.py"
S(pl, "from dataclasses import asdict, dataclass, field", "from dataclasses import asdict, dataclass, field, replace")
S(pl, "AUTO_CTX_LADDER = [131072, 65536, 32768, 16384, 8192, 4096]\n",
"""AUTO_CTX_LADDER = [131072, 65536, 32768, 16384, 8192, 4096]
MTP_VRAM_GB = 1.2             # extra GPU memory MTP speculation needs (measured: peak 15.2 vs 13.97 GB, same placement, Qwen3.6-35B-A3B)
MTP_DEFAULT_N_MAX = 3         # --spec-draft-n-max; 3 was usually best in measurements
""")
S(pl, "    spec: Optional[str] = None     # None | \"ngram\" | \"mtp\" | \"draft\"\n",
"    spec: Optional[str] = None     # None | \"ngram\" | \"mtp\" | \"draft\"\n    spec_n_max: int = 0            # MTP only: --spec-draft-n-max (0 = default, 3)\n")
S(pl, "    if s.moe_cache_mib:\n        overhead += s.moe_cache_mib * 1024 * 1024\n",
"    if s.spec == \"mtp\":\n        overhead += int(MTP_VRAM_GB * GB)  # MTP draft context + its compute buffers\n    if s.moe_cache_mib:\n        overhead += s.moe_cache_mib * 1024 * 1024\n")
S(pl, "    def fits(s: Settings) -> bool:\n        return estimate_memory(m, s).gpu_total <= budget\n",
"""    # --spec mtp needs ~1.2 GB more VRAM, so plan the placement with that included.
    mtp_requested = spec == "mtp" and m.has_mtp

    def fits(s: Settings) -> bool:
        if mtp_requested:
            s = replace(s, spec="mtp")
        return estimate_memory(m, s).gpu_total <= budget
""")
S(pl, """        if m.has_mtp:
            s.spec = "mtp"
""", """        if m.has_mtp:
            s.spec = "mtp"
            s.spec_n_max = s.spec_n_max or MTP_DEFAULT_N_MAX
            mem = estimate_memory(m, s)
            notes.append(f"MTP speculation on (draft up to {s.spec_n_max} tokens): needs ~{MTP_VRAM_GB:.1f} GB more VRAM, "
                         "so fewer experts/layers fit on the GPU. Much faster when the model writes code or repeats "
                         "text, a bit slower on new prose; 'bench --tune' measures both.")
""")
# ---------------- launch.py
S(r"src\winopt\launch.py", """        a += ["--spec-type", "draft-mtp"]\n""",
"""        a += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(s.spec_n_max or 3)]\n""")

# ---------------- bench.py
b = r"src\winopt\bench.py"
S(b, "    gen_tps_copy: Optional[float] = None\n    vram_used_gb",
"    gen_tps_copy: Optional[float] = None\n    draft_accept_fresh: Optional[float] = None   # share of drafted tokens accepted (speculation only)\n    draft_accept_copy: Optional[float] = None\n    vram_used_gb")
S(b, """        return (f"{self.label}: generation {self.gen_tps_fresh} tok/s (new text), {self.gen_tps_copy} tok/s "
                f"(repeating code), prompt reading {self.prompt_tps} tok/s, VRAM {self.vram_used_gb} GB, "
                f"loaded in {self.load_seconds}s")
""", """        acc = ""
        if self.draft_accept_fresh is not None or self.draft_accept_copy is not None:
            f = lambda v: "-" if v is None else f"{v * 100:.0f}%"  # noqa: E731
            acc = f", draft tokens accepted {f(self.draft_accept_fresh)} (new text) / {f(self.draft_accept_copy)} (code)"
        return (f"{self.label}: generation {self.gen_tps_fresh} tok/s (new text), {self.gen_tps_copy} tok/s "
                f"(repeating code), prompt reading {self.prompt_tps} tok/s, VRAM {self.vram_used_gb} GB"
                f"{acc}, loaded in {self.load_seconds}s")
""")
S(b, """                res.prompt_tokens = tc.get("prompt_n")
""", """                res.prompt_tokens = tc.get("prompt_n")
                res.draft_accept_fresh = _accept(tf)
                res.draft_accept_copy = _accept(tc)
""")
S(b, "def _post(url: str, body: dict, timeout: float = 600) -> dict:",
"""def _accept(timings: dict) -> Optional[float]:
    \"\"\"Share of drafted tokens the model accepted (None when nothing was drafted).\"\"\"
    n = timings.get("draft_n") or 0
    return round((timings.get("draft_n_accepted") or 0) / n, 3) if n else None


def _post(url: str, body: dict, timeout: float = 600) -> dict:""")

# ---------------- techniques.py
S(r"src\winopt\techniques.py", """            "The file contains MTP heads.", "--spec-type draft-mtp")""",
"""            "The file contains MTP heads. 'bench --tune' tries it automatically (draft lengths 3, 2, 1, with experts "
            "moved to RAM to make room for its ~1.2 GB) and reports new-text and code speed side by side; "
            "use --no-mtp to skip it.", "--spec-type draft-mtp --spec-draft-n-max 3")""")
print("part1 ok")
