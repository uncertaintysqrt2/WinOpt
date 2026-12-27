from winopt.hardware import ModelServer, parse_nvidia_smi_csv, vram_budget_gb


def test_nvidia_smi_mib_converted_to_gb():
    g = parse_nvidia_smi_csv("0, NVIDIA GeForce RTX 5060 Ti, 16311, 14323, 1730, 12.0, 610.88, 14001\n")[0]
    assert g.vram_total_gb == 15.93      # not 16311 "GB"
    assert g.vram_free_gb == 1.69
    assert g.bus_width_bits == 128
    assert g.bandwidth_gbs == 448.0


def test_budget_uses_free_vram(hw16):
    b, why = vram_budget_gb(hw16, 0.6)
    assert b == round(15.43 - 0.6, 2)


def test_budget_assumes_running_server_will_be_closed(hw16):
    hw16.gpus[0].vram_free_gb = 1.7
    hw16.servers = [ModelServer("llama-server.exe", 1, "x")]
    b, why = vram_budget_gb(hw16, 0.6)
    assert b > 14
    b2, _ = vram_budget_gb(hw16, 0.6, plan_as_if_free=False)
    assert b2 < 1.2


def test_no_gpu_budget_zero(hw_nogpu):
    assert vram_budget_gb(hw_nogpu)[0] == 0.0
