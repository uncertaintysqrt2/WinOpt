"""WinOpt command line.

  winopt profile                 what hardware this PC has
  winopt diagnose                is everything wired up for GPU inference
  winopt list                    models in your model folders
  winopt analyze MODEL           what is inside a model file
  winopt recommend MODEL         best settings + ready-to-run command / .bat
  winopt bench MODEL [--tune]    start llama-server with those settings and measure tokens/s
  winopt setup                   download an official llama.cpp build (optional)
  winopt menu                    pick a model from a list and go
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import re
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__, bench, config, diagnose, hardware, launch, techniques
from .model import GB, analyse
from .planner import MTP_DEFAULT_N_MAX, Plan, Settings, estimate_memory, estimate_speed, make_plan


def _p(*a) -> None:
    print(*a, flush=True)


def _rule(title: str = "") -> None:
    _p("\n" + ("-- " + title + " " if title else "") + "-" * max(4, 70 - len(title)))


# ---------------------------------------------------------------------------
def cmd_profile(args) -> int:
    hw = hardware.detect()
    if args.json:
        _p(json.dumps(hw.to_dict(), indent=2))
        return 0
    _rule("Hardware")
    _p(f"OS        : {hw.os}")
    _p(f"CPU       : {hw.cpu_name} - {hw.cpu_cores} cores / {hw.cpu_threads} threads")
    _p(f"RAM       : {hw.ram_total_gb:.1f} GB total, {hw.ram_free_gb:.1f} GB free, "
       f"{hw.ram_speed_mts or '?'} MT/s x {hw.ram_sticks or '?'} sticks (~{hw.ram_bandwidth_gbs or '?'} GB/s)")
    if hw.gpus:
        for g in hw.gpus:
            _p(f"GPU {g.index}     : {g.name}")
            _p(f"  VRAM    : {g.vram_total_gb:.1f} GB total, {g.vram_used_gb:.1f} GB used, {g.vram_free_gb:.1f} GB free")
            _p(f"  CUDA    : compute capability {g.compute_capability}, driver {g.driver}, CUDA {hw.cuda_driver_version or '?'}")
            _p(f"  Speed   : ~{g.bandwidth_gbs or '?'} GB/s memory bandwidth")
    else:
        _p("GPU       : none found (nvidia-smi not available)")
    _p(f"Power plan: {hw.power_plan or 'unknown'}")
    if hw.servers:
        _rule("Already running")
        for s in hw.servers:
            _p(f"  {s.kind} pid {s.pid or '-'}"
               + (f" ({s.vram_gb} GB VRAM)" if s.vram_gb is not None else "") + f": {s.detail[:150]}")
    budget, why = hardware.vram_budget_gb(hw, config.load()["vram_reserve_gb"])
    _p(f"\nVRAM WinOpt will plan with: {budget:.1f} GB ({why})")
    for n in hw.notes:
        _p("NOTE: " + n)
    return 0


def cmd_diagnose(args) -> int:
    hw = hardware.detect()
    checks = diagnose.run(hw, with_torch=not args.no_torch)
    _rule("Diagnose")
    for c in checks:
        _p(f"[{c.status:4}] {c.name}: {c.message}")
    bad = [c for c in checks if c.status == "FAIL"]
    _p("\nResult: " + ("GPU inference with llama.cpp is ready." if not bad else
                       f"{len(bad)} problem(s) - see FAIL lines above."))
    return 1 if bad else 0


def cmd_list(args) -> int:
    cfg = config.load()
    models = config.list_models(cfg)
    if not models:
        folders = config.resolve_model_dirs(cfg)
        _p("No .gguf model files found.")
        _p("Put your model files (they end in .gguf) in:")
        for d in folders:
            _p(f"  {d}")
        _p("Subfolders are fine. Then run this again.")
        return 1
    for i, m in enumerate(models, 1):
        _p(f"{i:3}. {m.stat().st_size / GB:6.2f} GB  {m}")
    return 0


def _print_model(m) -> None:
    s = m.summary()
    _rule("Model")
    _p(f"File      : {m.path}  ({s['file_size_gb']} GB)")
    if m.ollama_name:
        _p(f"Ollama    : {m.ollama_name}")
    _p(f"Name      : {m.name}  [architecture: {m.arch}]")
    _p(f"Size      : {s['params_b']}B parameters, quantization {m.quant} "
       f"(~{s['bits_per_weight']} bits/weight, mostly {m.main_tensor_type})")
    if m.is_moe:
        _p(f"Experts   : {m.n_experts} experts, {m.n_experts_used} used per token"
           + (f", {m.n_shared_experts} shared" if m.n_shared_experts else "")
           + f" -> ~{s['active_params_b']}B active per token; expert weights {s['moe']['expert_weights_gb']} GB")
    _p(f"Layers    : {m.n_layers}, trained context {m.n_ctx_train} tokens, vocab {m.n_vocab}")
    _p(f"Attention : {m.attention_kind}")
    _p(f"KV cache  : {s['kv_cache_per_1k_tokens_f16_mb']} MB per 1,000 tokens (f16)")
    if m.has_mtp:
        _p("Extras    : has multi-token-prediction heads")
    if getattr(m, "mmproj_path", None):
        _p(f"Vision    : {m.mmproj_path}")
    if getattr(m, "split_parts", None) and len(m.split_parts) > 1:
        _p(f"Split     : {len(m.split_parts)} files")
    for n in getattr(m, "notes", None) or []:
        _p("NOTE: " + n)


def cmd_analyze(args) -> int:
    m = analyse(args.model)
    if args.json:
        _p(json.dumps(m.summary(), indent=2))
        return 0
    _print_model(m)
    return 0


def _plan_from_args(args, hw=None) -> tuple:
    cfg = config.load()
    hw = hw or hardware.detect()
    m = analyse(args.model)
    plan = make_plan(m, hw, ctx=args.ctx, kv=args.kv, parallel=args.parallel, spec=args.spec,
                     draft_model=args.draft, vram_gb=args.vram, reserve_gb=cfg["vram_reserve_gb"],
                     plan_as_if_free=False if args.use_free_vram else None)
    plan = apply_overrides(plan, hw, args)
    return cfg, hw, m, plan


def apply_overrides(plan: Plan, hw, args) -> Plan:
    s = plan.settings
    ch = {}
    if getattr(args, "n_cpu_moe", None) is not None:
        ch["n_cpu_moe"] = max(0, args.n_cpu_moe)
        ch["ngl"] = 999
    if getattr(args, "ngl", None) is not None:
        ch["ngl"] = args.ngl
    if getattr(args, "ub", None):
        ch["ubatch"] = args.ub
        ch["batch"] = max(2048, args.ub)
    if not ch:
        return plan
    s2 = dataclasses.replace(s, **ch)
    m = plan.model
    if s2.ngl > m.n_layers:
        placement = "moe-offload" if s2.n_cpu_moe else "all-gpu"
    else:
        placement = "partial-layers" if s2.ngl > 0 else "cpu-only"
    if placement != "all-gpu" and not s2.threads:
        s2 = dataclasses.replace(s2, threads=hw.cpu_cores)
    mem = estimate_memory(m, s2)
    warns = list(plan.warnings) + ["Settings changed by hand (--n-cpu-moe/--ngl/--ub)."]
    if mem.gpu_total / GB > plan.budget_gb:
        warns.append(f"These settings need ~{mem.gpu_total / GB:.2f} GB of VRAM, more than the {plan.budget_gb} GB budget.")
    return dataclasses.replace(plan, settings=s2, memory=mem, placement=placement,
                               est_tokens_per_s=estimate_speed(m, s2, hw), warnings=warns)


def _print_plan(plan: Plan, hw) -> None:
    s, mem = plan.settings, plan.memory.as_gb()
    _rule("Recommended settings")
    _p(f"Placement : {plan.describe_placement()}")
    _p(f"Context   : {s.ctx} tokens"
       + (f" (the most that fits fully on the GPU is {plan.max_ctx_all_gpu})" if plan.max_ctx_all_gpu and plan.placement != 'all-gpu' else ""))
    _p(f"KV cache  : {s.kv_k}" + ("  (8-bit: half the memory, tiny quality cost)" if s.kv_k == "q8_0" else ""))
    _p(f"Flash attn: {s.flash_attn}   Prompt batch: -b {s.batch} -ub {s.ubatch}   Threads: {s.threads or 'auto'}   Slots: {s.parallel}")
    if s.spec:
        _p(f"Speculation: {s.spec}")
    _p(f"VRAM use  : ~{mem['gpu_total']} GB of {plan.budget_gb} GB budget "
       f"(weights {mem['weights_gpu']}, KV {mem['kv_gpu']}, buffers {round(mem['compute_gpu'] + mem['overhead_gpu'], 2)})")
    _p(f"            budget = {plan.budget_reason}")
    if mem["ram_total"] > 0.05:
        _p(f"RAM use   : ~{mem['ram_total']} GB (embeddings" + (", offloaded weights" if plan.placement != 'all-gpu' else "") + ")")
    _p(f"Speed     : roughly {plan.est_tokens_per_s} tokens/s (estimate from memory bandwidth; run 'bench' for the real number)")
    for n in plan.notes:
        _p("NOTE: " + n)
    for w in plan.warnings:
        _p("WARNING: " + w)


def _default_bat_path(plan: Plan) -> Path:
    return config.ROOT / "launchers" / f"{plan.model.path.stem}.bat"


def cmd_recommend(args) -> int:
    cfg, hw, m, plan = _plan_from_args(args)
    if args.json:
        out = {"model": m.summary(), "hardware": hw.to_dict(), "settings": dataclasses.asdict(plan.settings),
               "placement": plan.placement, "memory_gb": plan.memory.as_gb(), "budget_gb": plan.budget_gb,
               "estimated_tokens_per_s": plan.est_tokens_per_s, "notes": plan.notes, "warnings": plan.warnings,
               "techniques": [dataclasses.asdict(v) for v in techniques.evaluate(plan, hw)]}
        server = config.find_llama_server(cfg, args.server)
        out["command"] = launch.command_line(str(server or "llama-server"), launch.server_args(plan, port=args.port))
        _p(json.dumps(out, indent=2, default=str))
        return 0
    _print_model(m)
    _print_plan(plan, hw)

    _rule("Speed-ups (from llm_optimizer's list, checked for this model)")
    order = {"USED": 0, "TRY": 1, "ADVICE": 2, "NO": 3}
    verdicts = sorted(techniques.evaluate(plan, hw), key=lambda v: order[v.status])
    for v in verdicts:
        if v.status == "NO" and not args.all:
            continue
        _p(f"[{v.status:6}] {v.name}: {v.why}")
    if not args.all:
        _p(f"({sum(1 for v in verdicts if v.status == 'NO')} more marked 'does not apply' - add --all to see them)")

    if args.runtime == "ollama":
        o = launch.ollama_modelfile(plan)
        _rule("Ollama")
        _p("Modelfile:\n" + o["modelfile"])
        _p("Set these (System > Environment Variables, then restart Ollama):")
        for k, v in o["env"].items():
            _p(f"  {k}={v}")
        _p("Then run: " + o["create"])
        if o["note"]:
            _p("NOTE: " + o["note"])
        if args.bat:
            mf = config.ROOT / "launchers" / f"{m.path.stem}.Modelfile"
            mf.parent.mkdir(parents=True, exist_ok=True)
            mf.write_text(o["modelfile"], encoding="utf-8")
            _p(f"Saved {mf}")
        return 0

    server = config.find_llama_server(cfg, args.server)
    _rule("Command")
    _p(launch.command_line(str(server or "llama-server.exe"), launch.server_args(plan, port=args.port)))
    if not server:
        _p("WARNING: llama-server was not found.\n" + config.missing_server_message())
    if args.bat is not None:
        out = Path(args.bat) if args.bat else _default_bat_path(plan)
        launch.write_bat(plan, out, str(server or "llama-server.exe"), port=args.port)
        _p(f"\nSaved launcher: {out}  (double-click it to start the model, then open http://127.0.0.1:{args.port})")
    return 0


MTP_N_MAX_TRY = (3, 2, 1)   # draft lengths to try (3 was usually best; 1 and 2 win on some models)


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
    # The estimate is conservative (it was ~2 expert layers too cautious on Qwen3.6-35B-A3B): probe one and
    # two more expert layers on the GPU; the measured peak and the spill guard decide.
    if plan.placement == "moe-offload":
        for k in (1, 2):
            if placed.n_cpu_moe - k > base.n_cpu_moe:
                st = dataclasses.replace(placed, n_cpu_moe=placed.n_cpu_moe - k, spec_n_max=MTP_DEFAULT_N_MAX)
                out.append((f"MTP speculation, draft up to {st.spec_n_max} tokens{what(st)} (probe: {k} more expert layer"
                            f"{'s' if k > 1 else ''} on GPU)", st, {}))
    return out


def _variants(plan: Plan, allow_mtp: bool = True) -> List[tuple]:
    """(label, settings, env) variants for --tune."""
    s, m = plan.settings, plan.model
    rep = dataclasses.replace
    out = [("recommended", s, {})]
    if plan.placement == "moe-offload":
        if s.n_cpu_moe >= 2:
            out.append((f"n-cpu-moe {s.n_cpu_moe - 2} (more experts on GPU)", rep(s, n_cpu_moe=s.n_cpu_moe - 2), {}))
        out.append((f"n-cpu-moe {s.n_cpu_moe + 2} (fewer experts on GPU)", rep(s, n_cpu_moe=min(m.n_layers, s.n_cpu_moe + 2)), {}))
        alt = 512 if s.ubatch != 512 else 2048
        out.append((f"prompt batch {alt}", rep(s, ubatch=alt, batch=max(2048, alt)), {}))
        if s.spec != "mtp":  # the expert cache hurt with MTP; never combined
            out.append(("expert cache 1024 MiB + 2 more expert layers in RAM",
                        rep(s, n_cpu_moe=min(m.n_layers, s.n_cpu_moe + 2), moe_cache_mib=1024), {}))
    elif plan.placement == "all-gpu":
        out.append(("KV cache " + ("q8_0" if s.kv_k == "f16" else "f16"),
                    rep(s, kv_k="q8_0" if s.kv_k == "f16" else "f16", kv_v="q8_0" if s.kv_k == "f16" else "f16"), {}))
        out.append(("CUDA graph opt", s, {"GGML_CUDA_GRAPH_OPT": "1"}))
    elif plan.placement == "partial-layers":
        out.append((f"{max(0, s.ngl - 2)} GPU layers", rep(s, ngl=max(0, s.ngl - 2)), {}))
    if s.spec != "ngram":
        out.append(("n-gram speculation", rep(s, spec="ngram", spec_n_max=0), {}))  # replaces MTP, never added to it
    out += _mtp_variants(plan, allow_mtp)
    return out


MTP_MIN_GAIN = 1.05       # MTP must beat the best non-MTP variant by 5% on the new-text/code average...
MTP_MIN_NEW_TEXT = 0.85   # ...without losing more than 15% on new text


def _is_mtp(x) -> bool:
    return getattr(x[1], "spec", None) == "mtp"


def _mix(r) -> float:
    """Average of new-text and repeating-code speed (geometric mean)."""
    return math.sqrt((r.gen_tps_fresh or 0) * (r.gen_tps_copy or r.gen_tps_fresh or 0))


def _safe(results, vram_total_gb: float, strict: bool = False):
    """Loaded variants, minus those too close to the card's VRAM limit."""
    ok = [x for x in results if x[3].loaded and x[3].gen_tps_fresh]
    if vram_total_gb:
        lim = vram_total_gb - 0.15
        safe = [x for x in ok if max(x[4].memory.gpu_total / GB,
                                     (x[3].vram_before_gb or 0) + (x[3].vram_used_gb or 0)) <= lim]
        dropped = [x[0] for x in ok if x not in safe]
        if dropped:
            _p("Not chosen (fills the card to the brim; Windows would spill into slow shared memory): " + "; ".join(dropped))
        ok = safe if (safe or strict) else ok  # strict: a challenger that spills is dropped, not kept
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
    cands = _safe(mtp, vram_total_gb, strict=True)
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
    pp_best = max(x[3].prompt_tps or 0 for x in ok)
    keep = [x for x in ok if (x[3].prompt_tps or 0) >= 0.6 * pp_best]
    if len(keep) < len(ok):
        _p("Not chosen (prompt reading much slower): " + "; ".join(x[0] for x in ok if x not in keep))
    top = max(x[3].gen_tps_fresh for x in keep)
    close = [x for x in keep if x[3].gen_tps_fresh >= top * 0.97]
    return max(close, key=lambda x: (x[3].gen_tps_copy or 0, x[3].prompt_tps or 0))


def _pct(a, b) -> str:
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
    lines = [f"\nMTP tradeoff - best MTP ({best_mtp[0]}) vs best non-MTP ({best_plain[0]}):",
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


def cmd_bench(args) -> int:
    cfg, hw, m, plan = _plan_from_args(args)
    server = config.find_llama_server(cfg, args.server)
    if not server:
        _p(config.missing_server_message())
        return 2
    others = [s for s in hw.servers]
    g = hw.gpu
    if others and g and plan.memory.gpu_total / GB > g.vram_free_gb - 0.3 and not args.force:
        _p("Another model server is holding VRAM right now:")
        for s in others:
            _p(f"  {s.kind} pid {s.pid or '-'}: {s.detail[:150]}")
        _p(f"This plan needs ~{plan.memory.gpu_total / GB:.1f} GB but only {g.vram_free_gb:.1f} GB is free. "
           "Close it first (WinOpt never stops other programs), or re-run with --force.")
        return 3
    _print_model(m)
    _print_plan(plan, hw)
    port = args.port or cfg["bench_port"]
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = config.ROOT / "runs" / f"{stamp}_{re.sub(r'[^A-Za-z0-9_.-]+', '_', m.path.stem)}"
    variants = _variants(plan, allow_mtp=not args.no_mtp) if args.tune else [("recommended", plan.settings, {})]
    if args.tune and m.has_mtp:
        if args.no_mtp:
            _p("This model has MTP heads, but --no-mtp was given: no MTP candidates will be tried.")
        elif any(v[1].spec == "mtp" for v in variants):
            _p("This model has MTP heads: adding MTP speculation candidates (draft lengths 3, 2, 1; "
               "experts moved to RAM to make room for ~1.2 GB).")
        else:
            _p("This model has MTP heads, but MTP does not fit this card even with more moved to RAM; skipped.")
    results = []
    for label, st, env in variants:
        p2 = dataclasses.replace(plan, settings=st, memory=estimate_memory(m, st))
        a = launch.server_args(p2, port=port, extra=["-lv", "4"])  # -lv 4: log buffer sizes
        _rule(f"Benchmark: {label}")
        _p(launch.command_line(str(server), a))
        if env:
            _p("env: " + " ".join(f"{k}={v}" for k, v in env.items()))
        _p(f"(estimated VRAM {p2.memory.gpu_total / GB:.2f} GB, estimated speed {estimate_speed(m, st, hw)} tok/s) loading...")
        r = bench.run(str(server), a, label, run_dir, port, n_predict=args.tokens, env=env)
        _p(r.short())
        if r.log_facts:
            f = r.log_facts
            mib = lambda k: float(f.get(k, 0) or 0)  # noqa: E731
            actual = (mib("gpu_model_buffer_mib") + mib("kv_cache_mib") + mib("gpu_compute_buffer_mib")
                      + mib("recurrent_mib")) / 1024
            _p(f"llama.cpp reports: layers on GPU {f.get('offloaded', '?')}, GPU weights {mib('gpu_model_buffer_mib') / 1024:.2f} GB, "
               f"KV {mib('kv_cache_mib') / 1024:.2f} GB, compute {mib('gpu_compute_buffer_mib') / 1024:.2f} GB "
               f"-> {actual:.2f} GB (WinOpt estimated {(p2.memory.gpu_total - p2.memory.overhead_gpu) / GB:.2f} GB for these)")
        results.append((label, st, env, r, p2))
    ok = [x for x in results if x[3].loaded and x[3].gen_tps_fresh]
    _rule("Summary")
    for label, st, env, r, p2 in results:
        _p(("  " if r.loaded else "X ") + r.short())
    best, best_plain, best_mtp = _choose(results, g.vram_total_gb if g else 0)
    tradeoff = _mtp_tradeoff(best, best_plain, best_mtp, results)
    if best:
        _p(f"\nBest: {best[0]} - {best[3].gen_tps_fresh} tokens/s new text, {best[3].gen_tps_copy} tokens/s repeating code, "
           f"{best[3].prompt_tps} tokens/s reading the prompt, VRAM {best[3].vram_used_gb} GB")
    for line in (tradeoff or {}).get("lines", []):
        _p(line)
    if best:
        if any(x[0] == "n-gram speculation" for x in ok):
            ng = next(x for x in ok if x[0] == "n-gram speculation")[3]
            base = results[0][3]
            if base.loaded and base.gen_tps_copy:
                _p(f"N-gram speculation when the model repeats code: {ng.gen_tps_copy} vs {base.gen_tps_copy} tok/s without.")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.json").write_text(json.dumps({
        "model": m.summary(), "hardware": hw.to_dict(), "budget_gb": plan.budget_gb,
        "mtp_tradeoff": tradeoff, "chosen": best[0] if best else None,
        "runs": [{"label": l, "settings": dataclasses.asdict(st), "env": env,
                  "estimated_vram_gb": round(p2.memory.gpu_total / GB, 2),
                  "estimated_tps": estimate_speed(m, st, hw), "result": bench.to_dict(r)}
                 for l, st, env, r, p2 in results]}, indent=2, default=str), encoding="utf-8")
    _p(f"Logs and results: {run_dir}")
    if best and args.save_bat:
        label, st, env, r, p2 = best
        out = _default_bat_path(p2)
        launch.write_bat(p2, out, str(server), port=cfg["serve_port"], env=env,
                         measured=(f"{r.gen_tps_fresh} tok/s new text, {r.gen_tps_copy} tok/s repeating code, "
                                   f"{r.prompt_tps} tok/s prompt ({label}, {stamp})"
                                   + (f"; {tradeoff['summary']}" if tradeoff and _is_mtp(best) else "")))
        _p(f"Saved launcher with the best settings: {out}")
    return 0 if best else 1


def cmd_config(args) -> int:
    cfg = config.load()
    if args.server:
        cfg["llama_server"] = args.server
    if args.add_dir:
        cfg.setdefault("model_dirs", [])
        if args.add_dir not in cfg["model_dirs"]:
            cfg["model_dirs"].append(args.add_dir)
    if args.server or args.add_dir:
        config.save(cfg)
        _p(f"Saved local settings to {config.CONFIG_PATH}")
        _p("(This file stays on this PC; it is not part of the shared project.)")
    _p(json.dumps(cfg, indent=2))
    return 0


def cmd_setup(args) -> int:
    from . import setup_server
    hw = hardware.detect()
    return setup_server.run_setup(kind=args.kind, force=args.force, hw=hw)


def cmd_menu(args) -> int:
    from .menu import run_menu
    return run_menu()


def _add_plan_opts(p) -> None:
    p.add_argument("model", help="path to a .gguf file, or an Ollama model name (e.g. llama3.2)")
    p.add_argument("--ctx", type=int, help="context length in tokens (default: chosen automatically)")
    p.add_argument("--kv", choices=["f16", "q8_0", "q5_1", "q5_0", "q4_0"], help="KV cache type (default: automatic)")
    p.add_argument("--parallel", type=int, default=1, help="number of simultaneous chats (default 1)")
    p.add_argument("--spec", choices=["ngram", "mtp", "draft"], help="speculative decoding to add")
    p.add_argument("--draft", help="small draft model .gguf (same family) for --spec draft")
    p.add_argument("--vram", type=float, help="plan for this many GB of VRAM instead of detecting")
    p.add_argument("--use-free-vram", action="store_true",
                   help="plan around models that are already running instead of assuming they get closed")
    p.add_argument("--server", help="path to llama-server.exe (default: from winopt.json)")
    p.add_argument("--n-cpu-moe", type=int, dest="n_cpu_moe", help="override: expert layers kept in RAM")
    p.add_argument("--ngl", type=int, help="override: layers on the GPU (999 = all)")
    p.add_argument("--ub", type=int, help="override: prompt batch size (-ub; -b is raised to match)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="winopt", description="Pick the fastest llama.cpp settings for a model on this PC.")
    ap.add_argument("--version", action="version", version=f"winopt {__version__}")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("profile", help="show the hardware")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_profile)
    p = sub.add_parser("diagnose", help="check GPU, drivers, llama.cpp, Ollama")
    p.add_argument("--no-torch", action="store_true", help="skip the PyTorch check (faster)")
    p.set_defaults(func=cmd_diagnose)
    p = sub.add_parser("list", help="list models in the configured folders")
    p.set_defaults(func=cmd_list)
    p = sub.add_parser("analyze", help="show what is inside a model file")
    p.add_argument("model")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_analyze)
    p = sub.add_parser("recommend", help="best settings and a ready-to-run command")
    _add_plan_opts(p)
    p.add_argument("--runtime", choices=["llama.cpp", "ollama"], default="llama.cpp")
    p.add_argument("--port", type=int, default=None, help="port for the generated command (default 8080)")
    p.add_argument("--bat", nargs="?", const="", default=None,
                   help="also save a .bat launcher (default: launchers\\<model>.bat)")
    p.add_argument("--all", action="store_true", help="also list speed-ups that do not apply")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_recommend)
    p = sub.add_parser("bench", help="start llama-server with the settings and measure tokens/s")
    _add_plan_opts(p)
    p.add_argument("--port", type=int, default=None, help="port for the test server (default 8099)")
    p.add_argument("--tune", action="store_true", help="also try a few variants and report the fastest")
    p.add_argument("--tokens", type=int, default=200, help="tokens to generate per test (default 200)")
    p.add_argument("--save-bat", action="store_true", help="save a launcher with the fastest measured settings")
    p.add_argument("--no-mtp", action="store_true",
                   help="with --tune: do not try MTP speculation even if the model file has MTP heads")
    p.add_argument("--force", action="store_true", help="run even if another model server holds VRAM")
    p.set_defaults(func=cmd_bench)
    p = sub.add_parser("config", help="show or change winopt.json")
    p.add_argument("--server", help="set the llama-server.exe path")
    p.add_argument("--add-dir", help="add a model folder")
    p.set_defaults(func=cmd_config)
    p = sub.add_parser("setup", help="download an official llama.cpp build into this folder")
    p.add_argument("--kind", choices=["cuda", "vulkan", "cpu"],
                   help="which build to get (default: chosen from this PC's graphics card)")
    p.add_argument("--force", action="store_true", help="download even if llama-server is already here")
    p.set_defaults(func=cmd_setup)
    p = sub.add_parser("menu", help="interactive: pick a model from a list")
    p.set_defaults(func=cmd_menu)
    return ap


def main(argv: Optional[list] = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = build_parser()
    args = ap.parse_args(argv)
    if not getattr(args, "func", None):
        return cmd_menu(args)
    if getattr(args, "port", "x") is None:
        args.port = config.load()["serve_port"] if args.cmd == "recommend" else None
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as e:
        _p(f"ERROR: {e}")
        return 2
    except KeyboardInterrupt:
        _p("\nStopped.")
        return 130
