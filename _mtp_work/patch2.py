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

# ---- _variants
S(cli, '''def _variants(plan: Plan) -> List[tuple]:
    """(label, settings, env) variants for --tune."""
    s, m = plan.settings, plan.model''', '''MTP_N_MAX_TRY = (3, 2, 1)   # draft lengths to try (3 was usually best; 1 and 2 win on some models)


def _mtp_variants(plan: Plan, allow: bool = True) -> List[tuple]:
    """MTP speculation candidates for --tune (only when the GGUF has MTP heads).

    MTP needs ~1.2 GB more VRAM, so the placement is re-planned: start from the plan's placement and
    step --n-cpu-moe up (or the GPU layer count down) until the estimate fits the VRAM budget again.
    MTP is never combined with n-gram speculation or the expert cache (both measured clearly worse).
    """
    s, m = plan.settings, plan.model
    if not allow or not m.has_mtp or plan.placement == "cpu-only":
        return []
    budget = plan.budget_gb * GB
    base = dataclasses.replace(s, spec=None, spec_n_max=0, moe_cache_mib=0, draft_model=None)

    def fits(st: Settings) -> bool:
        return estimate_memory(m, st).gpu_total <= budget

    placed = None
    if plan.placement == "moe-offload":
        for n in range(base.n_cpu_moe, m.n_layers + 1):
            st = dataclasses.replace(base, spec="mtp", n_cpu_moe=n)
            if fits(st):
                placed = st
                break
        what = lambda st: f", --n-cpu-moe {st.n_cpu_moe}"  # noqa: E731
    elif plan.placement == "partial-layers":
        for g in range(base.ngl, -1, -1):
            st = dataclasses.replace(base, spec="mtp", ngl=g)
            if fits(st):
                placed = st
                break
        what = lambda st: f", {st.ngl} GPU layers"  # noqa: E731
    else:  # all-gpu: only if the extra 1.2 GB still fits (8-bit KV is the other thing to give up)
        for kv in dict.fromkeys([base.kv_k, "q8_0"]):
            st = dataclasses.replace(base, spec="mtp", kv_k=kv, kv_v=kv)
            if fits(st):
                placed = st
                break
        what = lambda st: f", KV {st.kv_k}"  # noqa: E731
    if placed is None:
        return []
    out = []
    for n in MTP_N_MAX_TRY:
        st = dataclasses.replace(placed, spec_n_max=n)
        if st != s:
            out.append((f"MTP speculation, draft up to {n} tokens{what(st)}", st, {}))
    # The estimate is conservative: probe one more expert layer on the GPU (measured peak decides).
    if plan.placement == "moe-offload" and placed.n_cpu_moe - 1 > base.n_cpu_moe:
        st = dataclasses.replace(placed, n_cpu_moe=placed.n_cpu_moe - 1, spec_n_max=MTP_DEFAULT_N_MAX)
        out.append((f"MTP speculation, draft up to {st.spec_n_max} tokens{what(st)} (one more expert layer on GPU)", st, {}))
    return out


def _variants(plan: Plan, allow_mtp: bool = True) -> List[tuple]:
    """(label, settings, env) variants for --tune."""
    s, m = plan.settings, plan.model''')
S(cli, '''        out.append(("expert cache 1024 MiB + 2 more expert layers in RAM",
                    rep(s, n_cpu_moe=min(m.n_layers, s.n_cpu_moe + 2), moe_cache_mib=1024), {}))''',
'''        if s.spec != "mtp":  # the expert cache hurt with MTP; never combined
            out.append(("expert cache 1024 MiB + 2 more expert layers in RAM",
                        rep(s, n_cpu_moe=min(m.n_layers, s.n_cpu_moe + 2), moe_cache_mib=1024), {}))''')
S(cli, '''        out.append(("n-gram speculation", rep(s, spec="ngram"), {}))
    return out
''', '''        out.append(("n-gram speculation", rep(s, spec="ngram", spec_n_max=0), {}))  # replaces MTP, never added to it
    out += _mtp_variants(plan, allow_mtp)
    return out
''')

# ---- pick_best
S(cli, '''def pick_best(results, vram_total_gb: float):
    """Choose the best measured variant.

    1. It must have loaded, and neither the estimate nor the measurement may come
       within 0.15 GB of the card's total VRAM (past that Windows silently spills
       into shared system memory and things slow down).
    2. Its prompt reading must be at least 60% of the best prompt reading.
    3. Among those, the fastest at generating new text wins; within 3% of it,
       faster repetition of code (speculation) and then faster prompt reading win.
    """
    ok = [x for x in results if x[3].loaded and x[3].gen_tps_fresh]
    if vram_total_gb:
        lim = vram_total_gb - 0.15
        safe = [x for x in ok if max(x[4].memory.gpu_total / GB,
                                     (x[3].vram_before_gb or 0) + (x[3].vram_used_gb or 0)) <= lim]
        dropped = [x[0] for x in ok if x not in safe]
        if dropped:
            _p("Not chosen (fills the card to the brim; Windows would spill into slow shared memory): " + "; ".join(dropped))
        ok = safe or ok
    if not ok:
        return None
''', '''MTP_MIN_GAIN = 1.05       # MTP must beat the best non-MTP variant by 5% on the new-text/code average...
MTP_MIN_NEW_TEXT = 0.85   # ...without losing more than 15% on new text


def _is_mtp(x) -> bool:
    return getattr(x[1], "spec", None) == "mtp"


def _mix(r) -> float:
    """Average of new-text and repeating-code speed (geometric mean)."""
    return math.sqrt((r.gen_tps_fresh or 0) * (r.gen_tps_copy or r.gen_tps_fresh or 0))


def _safe(results, vram_total_gb: float, ok=None):
    """Loaded variants, minus those too close to the card's VRAM limit."""
    ok = [x for x in results if x[3].loaded and x[3].gen_tps_fresh] if ok is None else ok
    if vram_total_gb:
        lim = vram_total_gb - 0.15
        safe = [x for x in ok if max(x[4].memory.gpu_total / GB,
                                     (x[3].vram_before_gb or 0) + (x[3].vram_used_gb or 0)) <= lim]
        dropped = [x[0] for x in ok if x not in safe]
        if dropped:
            _p("Not chosen (fills the card to the brim; Windows would spill into slow shared memory): " + "; ".join(dropped))
        ok = safe or ok
    return ok


def pick_best(results, vram_total_gb: float):
    """Choose the best measured variant (see _choose)."""
    return _choose(results, vram_total_gb)[0]


def _choose(results, vram_total_gb: float):
    """Returns (best, best_without_mtp, best_mtp).

    The non-MTP variants are judged exactly as before (_pick_plain). MTP trades new-text speed for
    code/repetition speed, so it is a challenger: it wins only if its new-text/code average beats the
    best non-MTP variant by MTP_MIN_GAIN and its new-text speed stays above MTP_MIN_NEW_TEXT of it,
    with the same VRAM-spill and prompt-reading guards as everything else.
    """
    plain = [x for x in results if not _is_mtp(x)]
    mtp = [x for x in results if _is_mtp(x)]
    best = _pick_plain(plain, vram_total_gb)
    if not mtp:
        return best, best, None
    cands = _safe(mtp, vram_total_gb)
    if best is not None:
        cands = [x for x in cands if (x[3].prompt_tps or 0) >= 0.6 * (best[3].prompt_tps or 0)]
    if not cands:
        return best, best, None
    top = max(cands, key=lambda x: _mix(x[3]))
    if best is None:
        return top, None, top
    wins = (top[3].gen_tps_fresh >= MTP_MIN_NEW_TEXT * best[3].gen_tps_fresh
            and _mix(top[3]) >= MTP_MIN_GAIN * _mix(best[3]))
    return (top if wins else best), best, top


def _pick_plain(results, vram_total_gb: float):
    """The original rules:

    1. It must have loaded, and neither the estimate nor the measurement may come
       within 0.15 GB of the card's total VRAM (past that Windows silently spills
       into shared system memory and things slow down).
    2. Its prompt reading must be at least 60% of the best prompt reading.
    3. Among those, the fastest at generating new text wins; within 3% of it,
       faster repetition of code (speculation) and then faster prompt reading win.
    """
    ok = _safe(results, vram_total_gb)
    if not ok:
        return None
''')

# ---- cmd_bench
S(cli, "    variants = _variants(plan) if args.tune else [(\"recommended\", plan.settings, {})]\n",
'''    variants = _variants(plan, allow_mtp=not args.no_mtp) if args.tune else [("recommended", plan.settings, {})]
    if args.tune and m.has_mtp:
        if args.no_mtp:
            _p("This model has MTP heads, but --no-mtp was given: no MTP candidates will be tried.")
        elif any(v[1].spec == "mtp" for v in variants):
            _p("This model has MTP heads: adding MTP speculation candidates (draft lengths 3, 2, 1; "
               "experts moved to RAM to make room for ~1.2 GB).")
        else:
            _p("This model has MTP heads, but MTP does not fit this card even with more moved to RAM; skipped.")
''')
S(cli, '''    best = None
    best = pick_best(results, g.vram_total_gb if g else 0)
    if best:
        _p(f"\\nBest: {best[0]} - {best[3].gen_tps_fresh} tokens/s generating, {best[3].prompt_tps} tokens/s reading the prompt")
''', '''    best, best_plain, best_mtp = _choose(results, g.vram_total_gb if g else 0)
    tradeoff = _mtp_tradeoff(best, best_plain, best_mtp, results)
    if best:
        _p(f"\\nBest: {best[0]} - {best[3].gen_tps_fresh} tokens/s new text, {best[3].gen_tps_copy} tokens/s repeating code, "
           f"{best[3].prompt_tps} tokens/s reading the prompt, VRAM {best[3].vram_used_gb} GB")
    for line in (tradeoff or {}).get("lines", []):
        _p(line)
    if best:
''')
S(cli, '''        "model": m.summary(), "hardware": hw.to_dict(), "budget_gb": plan.budget_gb,
''', '''        "model": m.summary(), "hardware": hw.to_dict(), "budget_gb": plan.budget_gb,
        "mtp_tradeoff": tradeoff, "chosen": best[0] if best else None,
''')
S(cli, '''                         measured=f"{r.gen_tps_fresh} tok/s generating, {r.prompt_tps} tok/s prompt ({label}, {stamp})")''',
'''                         measured=(f"{r.gen_tps_fresh} tok/s new text, {r.gen_tps_copy} tok/s repeating code, "
                                   f"{r.prompt_tps} tok/s prompt ({label}, {stamp})"
                                   + (f"; {tradeoff['summary']}" if tradeoff and _is_mtp(best) else "")))''')

# helper before cmd_bench
S(cli, "def cmd_bench(args) -> int:", '''def _pct(a, b) -> str:
    return "n/a" if not b else f"{(a / b - 1) * 100:+.0f}%"


def _mtp_tradeoff(best, best_plain, best_mtp, results):
    """Side-by-side of the best MTP variant vs the best non-MTP one (None when MTP was not tried)."""
    if not any(_is_mtp(x) for x in results):
        return None
    if best_mtp is None or best_plain is None:
        failed = [x[0] for x in results if _is_mtp(x) and not x[3].loaded]
        return {"lines": ["MTP: no MTP variant produced a usable result" + (f" (failed to load: {'; '.join(failed)})" if failed else "")
                          + " (or it was rejected for filling the card)."],
                "summary": "MTP not usable"}
    a, b = best_mtp[3], best_plain[3]
    chosen = "MTP" if best is best_mtp else "the non-MTP variant"
    why = ("MTP wins on the new-text/code average and keeps new text above "
           f"{MTP_MIN_NEW_TEXT:.0%} of non-MTP" if best is best_mtp else
           f"MTP did not clear the bar (average gain of at least {MTP_MIN_GAIN - 1:.0%} with new text no worse than "
           f"-{(1 - MTP_MIN_NEW_TEXT):.0%})")
    acc = ""
    if a.draft_accept_fresh is not None or a.draft_accept_copy is not None:
        f = lambda v: "-" if v is None else f"{v * 100:.0f}%"  # noqa: E731
        acc = f" Draft tokens accepted: {f(a.draft_accept_fresh)} on new text, {f(a.draft_accept_copy)} on code."
    summary = (f"MTP vs best non-MTP: code {_pct(a.gen_tps_copy, b.gen_tps_copy)}, new text "
               f"{_pct(a.gen_tps_fresh, b.gen_tps_fresh)}")
    lines = [f"\\nMTP tradeoff - best MTP ({best_mtp[0]}) vs best non-MTP ({best_plain[0]}):",
             f"  new text      : {a.gen_tps_fresh} vs {b.gen_tps_fresh} tok/s ({_pct(a.gen_tps_fresh, b.gen_tps_fresh)})",
             f"  repeating code: {a.gen_tps_copy} vs {b.gen_tps_copy} tok/s ({_pct(a.gen_tps_copy, b.gen_tps_copy)})",
             f"  prompt reading: {a.prompt_tps} vs {b.prompt_tps} tok/s ({_pct(a.prompt_tps, b.prompt_tps)})",
             f"  VRAM          : {a.vram_used_gb} vs {b.vram_used_gb} GB",
             f"  Chosen: {chosen} - {why}.{acc}",
             "  If you mostly write new text/prose, the non-MTP variant is the faster pick; for coding/editing, MTP is."]
    return {"lines": lines, "summary": summary, "best_mtp": best_mtp[0], "best_non_mtp": best_plain[0],
            "chosen": best[0] if best else None,
            "code_change_pct": round((a.gen_tps_copy / b.gen_tps_copy - 1) * 100, 1) if b.gen_tps_copy else None,
            "new_text_change_pct": round((a.gen_tps_fresh / b.gen_tps_fresh - 1) * 100, 1) if b.gen_tps_fresh else None,
            "draft_accept_fresh": a.draft_accept_fresh, "draft_accept_copy": a.draft_accept_copy}


def cmd_bench(args) -> int:''')
S(cli, '''    p.add_argument("--save-bat", action="store_true", help="save a launcher with the fastest measured settings")''',
'''    p.add_argument("--save-bat", action="store_true", help="save a launcher with the fastest measured settings")
    p.add_argument("--no-mtp", action="store_true",
                   help="with --tune: do not try MTP speculation even if the model file has MTP heads")''')
print("ok")
