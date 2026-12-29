"""Analyze FEM mesh refinement & object-focused adaptive mesh results on 1 STEP5_32 sample."""
import csv
import json
from pathlib import Path

import numpy as np

STUDY_DIR = Path(__file__).resolve().parent
RESULTS_DIR = STUDY_DIR / "results"


def load_vec(name: str, kind: str) -> np.ndarray:
    return np.loadtxt(RESULTS_DIR / f"{name}_{kind}.csv", dtype=np.float64)


def compare_pair(vec: np.ndarray, ref: np.ndarray) -> dict:
    diff = vec - ref
    rel_l2 = float(np.linalg.norm(diff) / np.linalg.norm(ref))
    max_abs = float(np.max(np.abs(diff)))
    max_rel_to_peak = float(max_abs / np.max(np.abs(ref)))
    corr = float(np.corrcoef(vec, ref)[0, 1])
    cos_sim = float(np.dot(vec, ref) / (np.linalg.norm(vec) * np.linalg.norm(ref)))
    snr_db = float(20.0 * np.log10(np.linalg.norm(ref) / max(np.linalg.norm(diff), 1e-18)))
    return {
        "rel_l2_pct": 100.0 * rel_l2,
        "max_abs_err": max_abs,
        "max_err_pct_of_peak": 100.0 * max_rel_to_peak,
        "pearson_r": corr,
        "cosine_sim": cos_sim,
        "snr_db": snr_db,
    }


def main():
    raw = json.loads((RESULTS_DIR / "raw_results.json").read_text(encoding="utf-8"))
    cases = raw["cases"]
    dvs = {c["name"]: load_vec(c["name"], "dV") for c in cases}
    vhs = {c["name"]: load_vec(c["name"], "vh") for c in cases}

    # Reference 1: finest uniform mesh (uniform_003)
    ref_u03 = "uniform_003"
    # Reference 2: adaptive conforming object mesh (adaptive_bg005_obj002)
    ref_adp = "adaptive_bg005_obj002"

    # Typical EIT hardware noise level for context (0.1% - 0.5% of |vh|)
    vh_ref = vhs[ref_u03]
    dv_ref = dvs[ref_u03]
    noise_01_l2 = float(np.linalg.norm(0.001 * np.abs(vh_ref)))
    noise_05_l2 = float(np.linalg.norm(0.005 * np.abs(vh_ref)))
    noise_01_pct_of_dv = 100.0 * noise_01_l2 / float(np.linalg.norm(dv_ref))
    noise_05_pct_of_dv = 100.0 * noise_05_l2 / float(np.linalg.norm(dv_ref))

    rows = []
    for c in cases:
        name = c["name"]
        m_dv_u03 = compare_pair(dvs[name], dvs[ref_u03])
        m_vh_u03 = compare_pair(vhs[name], vhs[ref_u03])
        m_dv_adp = compare_pair(dvs[name], dvs[ref_adp])
        row = {
            "name": name,
            "mode": c["mode"],
            "bg_h": c["bg_h"],
            "obj_h": c["obj_h"] if c["obj_h"] is not None else "",
            "n_nodes": c["n_nodes"],
            "n_elems": c["n_elems"],
            "n_obj_elems": c["n_obj_elems"],
            "vol_err_pct": round(c["vol_err_pct"], 3),
            "build_sec": round(c["build_sec"], 2),
            "solve_sec": round(c["solve_sec"], 2),
            "dV_l2": c["dV_l2"],
            "dV_rel_l2_vs_u003_pct": round(m_dv_u03["rel_l2_pct"], 4),
            "dV_corr_vs_u003": round(m_dv_u03["pearson_r"], 6),
            "dV_snr_vs_u003_db": round(m_dv_u03["snr_db"], 2),
            "vh_rel_l2_vs_u003_pct": round(m_vh_u03["rel_l2_pct"], 4),
            "dV_rel_l2_vs_adaptive_pct": round(m_dv_adp["rel_l2_pct"], 4),
        }
        rows.append(row)

    summary = {
        "sample_id": raw["sample_id"],
        "geometry": raw["geometry"],
        "protocol_id": raw["protocol_id"],
        "hardware_noise_reference": {
            "noise_0.1pct_vh_as_pct_of_dV": round(noise_01_pct_of_dv, 2),
            "noise_0.5pct_vh_as_pct_of_dV": round(noise_05_pct_of_dv, 2),
        },
        "cases": rows,
    }
    (RESULTS_DIR / "analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (RESULTS_DIR / "analysis_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # Generate comparison chart if matplotlib is available
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=130)

        # 1. dV signal overlay (first 120 channels for clarity)
        ax = axes[0, 0]
        idx = np.arange(1, 121)
        for c in cases:
            nm = c["name"]
            ax.plot(idx, dvs[nm][:120] * 1e6, label=nm, linewidth=1.2)
        ax.set_title("Tín hiệu ΔV (120 kênh đầu, µV)")
        ax.set_xlabel("Kênh đo (1..120)")
        ax.set_ylabel("ΔV (µV)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 2. Channel-wise difference vs uniform_003 across all 928 channels
        ax = axes[0, 1]
        idx_all = np.arange(1, 929)
        for c in cases:
            nm = c["name"]
            if nm == ref_u03:
                continue
            ax.plot(idx_all, (dvs[nm] - dvs[ref_u03]) * 1e6, label=f"{nm} - {ref_u03}", linewidth=0.9, alpha=0.85)
        ax.set_title("Sai lệch ΔV so với mốc uniform_003 (928 kênh, µV)")
        ax.set_xlabel("Kênh đo (1..928)")
        ax.set_ylabel("ΔV - ΔV_ref (µV)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 3. Element count & solve time
        ax = axes[1, 0]
        names = [r["name"] for r in rows]
        elems_k = [r["n_elems"] / 1000.0 for r in rows]
        solves = [r["solve_sec"] for r in rows]
        x = np.arange(len(names))
        bars = ax.bar(x, elems_k, color=["#4c78a8", "#4c78a8", "#1f4e79", "#f58518", "#e45756"])
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8)
        ax.set_ylabel("Số phần tử FEM (nghìn)")
        ax.set_title("Số phần tử FEM & thời gian giải thuận (s)")
        for b, s in zip(bars, solves):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.1f}k\n({s:.2f}s)",
                    ha="center", va="bottom", fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

        # 4. Relative L2 error vs uniform_003 & volume error
        ax = axes[1, 1]
        dv_errs = [r["dV_rel_l2_vs_u003_pct"] for r in rows]
        vol_errs = [abs(r["vol_err_pct"]) for r in rows]
        w = 0.36
        ax.bar(x - w / 2, dv_errs, width=w, label="Sai số L2 của ΔV vs u003 (%)", color="#54a24b")
        ax.bar(x + w / 2, vol_errs, width=w, label="|Sai số thể tích vật FEM| (%)", color="#b279a2")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8)
        ax.set_ylabel("Phần trăm (%)")
        ax.set_title("Sai lệch tín hiệu ΔV & sai số thể tích hình học")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

        fig.suptitle(f"Khảo sát lưới FEM trên {raw['sample_id']} (STEP5_32, 928 kênh)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        out_png = RESULTS_DIR / "mesh_comparison.png"
        fig.savefig(out_png)
        print(f"Saved plot -> {out_png}")
    except Exception as exc:
        print(f"Plot skipped: {exc}")


if __name__ == "__main__":
    main()
