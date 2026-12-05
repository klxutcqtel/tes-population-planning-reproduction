"""Plot shared-scale cortical maps and signed change from the original plan."""

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "review_addendum"))
from plot_representative_cortical_fields import load_archive, project_surface

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np


def main():
    xyz, faces, distance, _, magnitude, metadata = load_archive()
    view = np.array([0.72, 0.06, 0.69])
    view /= np.linalg.norm(view)
    horizontal = np.cross([0, 0, 1.0], view)
    horizontal /= np.linalg.norm(horizontal)
    vertical = np.cross(view, horizontal)
    coords = np.einsum("vi,ai->va", xyz, np.stack([horizontal, vertical, view]))
    mid = (coords[:, :2].max(axis=0) + coords[:, :2].min(axis=0))/2
    size = 820
    coords[:, :2] = (coords[:, :2]-mid)*(size-30)/np.ptp(coords[:, :2], axis=0).max()+size/2
    changes = magnitude[1:] - magnitude[0]
    surface = project_surface(coords, faces, np.vstack([magnitude, changes, distance]), size)
    max_magnitude = float(5*np.ceil(np.quantile(magnitude, 0.995)/5))
    max_change = float(2*np.ceil(np.quantile(np.abs(changes), 0.985)/2))
    absolute_norm = Normalize(0, max_magnitude)
    change_norm = TwoSlopeNorm(vmin=-max_change, vcenter=0, vmax=max_change)
    fig = plt.figure(figsize=(10.3, 6.2), layout="constrained")
    grid = fig.add_gridspec(2, 4, width_ratios=(1, 1, 1, .047))
    visible = np.isfinite(surface[-1])
    yrange, xrange = np.where(visible)
    xlim = (xrange.min()-10, xrange.max()+10)
    ylim = (yrange.min()-13, yrange.max()+13)

    def draw(axis, data, palette, norm):
        im = axis.imshow(data, cmap=palette, norm=norm, origin="lower", interpolation="nearest")
        for color, width in (("black", 1.5), ("white", .72)):
            axis.contour(surface[-1], [metadata["target_radius_mm"]], colors=[color], linewidths=width)
        axis.set(xlim=xlim, ylim=ylim, xticks=[], yticks=[])
        for spine in axis.spines.values():
            spine.set_visible(False)
        return im

    names = ("Original (quantized)", "Overall amplitude", "Individual redistribution")
    for index, name in enumerate(names):
        axis = fig.add_subplot(grid[0, index])
        absolute = draw(axis, surface[index], "viridis", absolute_norm)
        axis.set_title(name, fontsize=11, fontweight="bold", pad=6)
    for index in (1, 2):
        axis = fig.add_subplot(grid[1, index])
        delta = draw(axis, surface[index+2], "PuOr_r", change_norm)
        axis.set_title(f"{('Amplitude', 'Redistribution')[index-1]} − original", fontsize=10, fontweight="bold")
    stats = fig.add_subplot(grid[1, 0])
    stats.set_axis_off()
    stats.set_title("Case metrics (mV/m)", loc="left", fontsize=10, fontweight="bold", pad=10)
    row_names = ("Original", "Amplitude", "Redistribution")
    values = [[name, f"{row['target_directional_rmse_mV_per_m']:.2f}",
               f"{row['off_target_field_rms_mV_per_m']:.2f}"]
              for name, row in zip(row_names, metadata["stages"])]
    table = stats.table(cellText=values, colLabels=["", "Target\nRMSE", "Off-target\nRMS"],
                        colWidths=[.43, .25, .28], bbox=[0, .24, 1, .63],
                        cellLoc="center", edges="horizontal")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#c7cdd3")
        cell.set_linewidth(.45)
        if row == 0:
            cell.set_text_props(weight="bold")
        if col == 0:
            cell.get_text().set_ha("left")
    stats.text(0, .14, "Outline marks the 10 mm target.", fontsize=9, va="top", color="#444b54")
    for row, im, label, extend in ((0, absolute, "Field magnitude (mV/m)", "max"),
                                   (1, delta, "Change in magnitude (mV/m)", "both")):
        bar = fig.colorbar(im, cax=fig.add_subplot(grid[row, 3]), extend=extend)
        bar.set_label(label, fontsize=9)
        bar.ax.tick_params(labelsize=8)
    fig.suptitle("Cortical field changes on the same electrode layout", fontsize=15, fontweight="bold")
    fig.savefig(HERE / "cortical_fields_with_changes.pdf")
    fig.savefig(HERE / "cortical_fields_with_changes.png", dpi=245)
    metadata["comparison"] = "signed difference in vertex field magnitude, adapted minus quantized original"
    metadata["shared_absolute_limits_mV_per_m"] = [0, max_magnitude]
    metadata["shared_delta_limits_mV_per_m"] = [-max_change, max_change]
    metadata["delta_full_surface_min_max_mV_per_m"] = [[float(row.min()), float(row.max())] for row in changes]
    (HERE / "cortical_fields_with_changes_verification.json").write_text(json.dumps(metadata, indent=2)+"\n")


if __name__ == "__main__":
    main()
