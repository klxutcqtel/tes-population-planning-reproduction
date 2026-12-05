"""Plot common eight-model recovery stages and the matched budget contrasts."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent

with (HERE.parent / "results/plans.csv").open() as source:
    plans = list(csv.DictReader(source))

stages = ("W0", "S", "F", "O")
labels = ("Original\nplan", "Amplitude\nscaling", "Current\nredistribution", "Layout and\ncurrent")
by_budget = {budget: [row for row in plans if int(row["K"]) == budget] for budget in (4, 6)}
key_fields = ("repeat", "n_train", "target")
paired = {
    budget: {tuple(row[field] for field in key_fields): row for row in rows}
    for budget, rows in by_budget.items()
}
assert len(paired[4]) == len(paired[6]) == 100 and paired[4].keys() == paired[6].keys()

raw_deltas, reoptimized_deltas = [], []
certified_favors_six = 0
for key, four in paired[4].items():
    six = paired[6][key]
    raw_deltas.append(float(six["W0"]) - float(four["W0"]))
    reoptimized_deltas.append(float(six["F"]) - float(four["F"]))
    certified_favors_six += float(six["F_upper"]) < float(four["F_lower"])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
fig, (trend, pairs) = plt.subplots(1, 2, figsize=(8.1, 3.45), layout="constrained")
for budget, color, marker in ((4, "#276887", "o"), (6, "#b75024", "s")):
    losses = [mean(float(row[stage]) for row in by_budget[budget]) for stage in stages]
    trend.plot(range(len(stages)), losses, color=color, marker=marker, linewidth=1.8,
               label=f"At most {budget} electrodes")
trend.set_xticks(range(len(stages)), labels)
trend.set_ylabel("Mean worst-model loss across plans")
trend.set_title("a   Four-stage recovery", loc="left", fontweight="bold")
trend.legend(frameon=False)

pairs.scatter(raw_deltas, reoptimized_deltas, s=22, alpha=0.65, color="#4c5874", edgecolors="none")
pairs.axhline(0, c="#67717b", lw=0.8)
pairs.axvline(0, c="#67717b", lw=0.8)
pairs.set_xlabel("Original-plan loss difference (6 − 4)")
pairs.set_ylabel("Reoptimized-current loss difference (6 − 4)")
pairs.set_title("b   Matched test sets (100 pairs)", loc="left", fontweight="bold")
direct_favors_six = sum(delta < 0 for delta in raw_deltas)
pairs.text(0.98, 0.97, f"6-electrode budget favored in\n{direct_favors_six}/100 original pairs\n"
           f"{certified_favors_six}/100 reoptimized pairs",
           transform=pairs.transAxes, va="top", ha="right",
           bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92})
for axis in (trend, pairs):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e7ebee", linewidth=0.6)
    axis.set_axisbelow(True)

fig.savefig(HERE / "common_group_recovery_stages.pdf")
fig.savefig(HERE / "common_group_recovery_stages.png", dpi=200)
plt.close(fig)
