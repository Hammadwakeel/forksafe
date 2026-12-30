from forksafe.tegrastats import parse_line, summarize

LINE = (
    "12-30-2026 16:16:22 RAM 3109/7620MB (lfb 3x2MB) SWAP 92/3810MB (cached 0MB) CPU [10%@1728,20%@729,"
    "30%@729,0%@729,0%@729,0%@729] EMC_FREQ 5%@665 GR3D_FREQ 40%@[305] NVDEC 99%@524 NVJPG off VIC off "
    "OFA off APE 200 cpu@46.687C VDD_IN 5555mW/5364mW VDD_CPU_GPU_CV 1267mW/1186mW VDD_SOC 1745mW/1669mW"
)


def test_parse_line_root_format():
    r = parse_line(LINE)
    assert r["ram_mb"] == 3109 and r["cpu_pct"] == 10.0
    assert r["nvdec_pct"] == 99 and r["nvdec_mhz"] == 524
    assert r["gr3d_pct"] == 40 and r["gr3d_mhz"] == 305 and r["emc_pct"] == 5
    assert r["vic_pct"] == 0 and r["vdd_in_mw"] == 5555


def test_parse_line_user_format_and_summary(tmp_path):
    user = "RAM 2871/7620MB (lfb 110x4MB) CPU [1%@729,1%@729] GR3D_FREQ 0% VDD_IN 3080mW/3080mW"
    assert parse_line(user)["gr3d_pct"] == 0 and "nvdec_pct" not in parse_line(user)
    p = tmp_path / "t.log"
    p.write_text("\n".join([LINE] * 12))
    s = summarize(p)
    assert s["samples"] == 8 and s["nvdec_pct"] == 99 and s["ram_mb_max"] == 3109
