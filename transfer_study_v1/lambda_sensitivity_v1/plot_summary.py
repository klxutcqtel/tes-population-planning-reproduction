"""Generate the supplementary line figure from the sensitivity summary."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent


def write_latex_table(rows):
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\small",
        r"\caption{Sensitivity across four off-target weights. Current, layout and unresolved counts refer to 200 common-group plans per weight. Percentages in panel B describe the median fraction of continuous recovery achieved at a 0.01 mA step. Changes are relative to the quantized original at the same weight.}",
        r"\label{tab:lambda}",
        r"\begin{tabular}{lrrccc}",
        r"\toprule",
        r"\multicolumn{6}{l}{\textbf{A. Common-group recovery}}\\",
        r"$\lambda$ & \shortstack{Mean current\\recovery} & \shortstack{Mean layout\\recovery} & \shortstack{Current\\greater} & \shortstack{Layout\\greater} & Unresolved\\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{float(row['lambda']):g} & {float(row['group_mean_current']):.4f} & "
            f"{float(row['group_mean_layout']):.4f} & {row['group_current_dominant']} & "
            f"{row['group_layout_dominant']} & {row['group_unresolved']}" + r"\\"
        )
    lines.extend([
        r"\midrule",
        r"\multicolumn{6}{l}{\textbf{B. Individual recovery and field changes}}\\",
        r"$\lambda$ & \shortstack{Current greater\\/1600} & \shortstack{Fixed-layout\\recovery (\%)} & \shortstack{Free-layout\\recovery (\%)} & \shortstack{$\Delta$ target RMSE\\(mV/m)} & \shortstack{$\Delta$ off-target RMS\\(mV/m)}\\",
        r"\midrule",
    ])
    for row in rows:
        lines.append(
            f"{float(row['lambda']):g} & {row['individual_current_dominant']} & "
            f"{float(row['individual_fixed_fraction_median'])*100:.1f} & "
            f"{float(row['individual_free_fraction_median'])*100:.1f} & "
            + "$" + f"{float(row['mean_target_rmse_change_mV_m']):+.3f}" + "$ & "
            + "$" + f"{float(row['mean_offtarget_rms_change_mV_m']):+.3f}" + r"$\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (HERE / "lambda_table.tex").write_text("\n".join(lines)+"\n")


def main():
    with (HERE / "results/summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    weights = [float(row["lambda"]) for row in rows]
    assert weights == [0.005, 0.01, 0.05, 0.1]
    write_latex_table(rows)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.55), layout="constrained")
    blue, orange = "#176787", "#b55429"
    for axis in axes:
        axis.set_xscale("log")
        axis.set_xticks(weights, [f"{weight:g}" for weight in weights])
        axis.minorticks_off()
        axis.set_xlabel(r"Off-target weight $\lambda$")
        axis.axvline(.01, color="#a3aab0", linestyle=":", zorder=0)
        axis.grid(axis="y", color="#e9edf0")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)

    def series(axis, field, label, color, marker, scale=1):
        axis.plot(weights, [float(row[field])*scale for row in rows], marker=marker,
                  label=label, color=color, linewidth=1.8, markersize=5)

    components, dominance, fields = axes
    series(components, "group_mean_current", "Current adjustment", blue, "o")
    series(components, "group_mean_layout", "Subsequent layout change", orange, "s")
    components.set_ylabel("Mean recovery (loss units)")
    components.set_title("A   Group recovery", loc="left", fontweight="bold")
    components.legend(frameon=False, fontsize=8)

    series(dominance, "group_current_dominant", "Common-group analyses", blue, "o", 1/200)
    series(dominance, "individual_current_dominant", "Individual analyses", orange, "s", 1/1600)
    dominance.set_ylabel("Fraction with greater current recovery")
    dominance.yaxis.set_major_formatter(PercentFormatter(1))
    dominance.set_ylim(0, 1.05)
    dominance.set_title("B   Current versus layout", loc="left", fontweight="bold")
    dominance.legend(frameon=False, fontsize=8, loc="lower left")

    series(fields, "mean_target_rmse_change_mV_m", "Target RMSE", blue, "o")
    series(fields, "mean_offtarget_rms_change_mV_m", "Off-target RMS", orange, "s")
    fields.set_ylabel("Adapted − original (mV/m)")
    fields.axhline(0, color="#59636d", linewidth=.7)
    fields.set_title("C   Individual field changes", loc="left", fontweight="bold")
    fields.legend(frameon=False, fontsize=8)
    fig.savefig(HERE / "lambda_sensitivity.pdf")
    fig.savefig(HERE / "lambda_sensitivity.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
