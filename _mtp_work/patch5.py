from pathlib import Path
p = Path(r"D:\winopt\src\winopt\cli.py")
t = p.read_bytes().decode()
o = '''    # The estimate is conservative: probe one more expert layer on the GPU (measured peak decides).
    if plan.placement == "moe-offload" and placed.n_cpu_moe - 1 > base.n_cpu_moe:
        st = dataclasses.replace(placed, n_cpu_moe=placed.n_cpu_moe - 1, spec_n_max=MTP_DEFAULT_N_MAX)
        out.append((f"MTP speculation, draft up to {st.spec_n_max} tokens{what(st)} (one more expert layer on GPU)", st, {}))
'''
n = '''    # The estimate is conservative (it was ~2 expert layers too cautious on Qwen3.6-35B-A3B): probe one and
    # two more expert layers on the GPU; the measured peak and the spill guard decide.
    if plan.placement == "moe-offload":
        for k in (1, 2):
            if placed.n_cpu_moe - k > base.n_cpu_moe:
                st = dataclasses.replace(placed, n_cpu_moe=placed.n_cpu_moe - k, spec_n_max=MTP_DEFAULT_N_MAX)
                out.append((f"MTP speculation, draft up to {st.spec_n_max} tokens{what(st)} (probe: {k} more expert layer"
                            f"{'s' if k > 1 else ''} on GPU)", st, {}))
'''.replace("\r","")
assert t.count(o)==1
t=t.replace(o,n); p.write_bytes(t.encode())
r = Path(r"D:\winopt\README.md"); s = r.read_bytes().decode()
a="one probe with one expert layer fewer is also"; assert a in s
s=s.replace(a,"probes with one and two expert layers fewer in RAM are also"); r.write_bytes(s.encode())
