from pathlib import Path
p = Path(r"D:\winopt\src\winopt\cli.py")
t = p.read_bytes().decode()
for o,n in [("def _safe(results, vram_total_gb: float, ok=None):", "def _safe(results, vram_total_gb: float, strict: bool = False):"),
            ("    ok = [x for x in results if x[3].loaded and x[3].gen_tps_fresh] if ok is None else ok\n", "    ok = [x for x in results if x[3].loaded and x[3].gen_tps_fresh]\n"),
            ("        ok = safe or ok\n    return ok\n", "        ok = safe if (safe or strict) else ok  # strict: a challenger that spills is dropped, not kept\n    return ok\n"),
            ("    cands = _safe(mtp, vram_total_gb)\n", "    cands = _safe(mtp, vram_total_gb, strict=True)\n")]:
    assert t.count(o)==1, o
    t = t.replace(o,n)
p.write_bytes(t.encode())
