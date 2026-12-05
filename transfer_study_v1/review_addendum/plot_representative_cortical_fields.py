"""Reconstruct and plot the archived cortical fields for the median-recovery MRI case."""
import csv
import hashlib
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np
from numba import njit
from simnibs.mesh_tools import mesh_io

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = HERE.parent
EXTERNAL = ROOT / "external_replication_v1"
SUBJECT = "sub-control03"
CASE = "rep05_n20_right_motor_k4"
TARGET = "right_motor"
STEP_MA = 0.01


def read(path):
    return json.loads(path.read_text())


def load_archive():
    audit = read(EXTERNAL / "cloud_queue_v3/cloud_results_20260928/LEADFIELD_TRANSFER_AUDIT_2026-09-28.json")
    record = next(row for row in audit["rows"] if row["subject"] == SUBJECT)
    path = Path(record["path"])
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    assert digest == record["sha256"] == record["expected_sha256"]
    print("Archived leadfield hash verified", flush=True)

    anatomy_path, = EXTERNAL.glob("**/sub-control03_anatomy_QA.json")
    anatomy = read(anatomy_path)
    center = np.asarray(next(row["subject_mm"] for row in anatomy["targets"] if row["target"] == TARGET))
    n_cortical = sum(row["vertices"] for row in anatomy["surfaces"])
    mesh = mesh_io.Msh.read_hdf5(str(path), "mesh_leadfield", load_data=False)
    xyz = mesh.nodes.node_coord[:n_cortical]
    area = mesh.nodes_areas().value[:n_cortical]
    inward = -mesh.nodes_normals().value[:n_cortical]
    faces = mesh.elm.node_number_list[mesh.elm.elm_type == 2, :3] - 1
    faces = faces[np.all((faces >= 0) & (faces < n_cortical), axis=1)]
    assert len(np.unique(faces)) == n_cortical
    distance = np.linalg.norm(xyz - center, axis=1)

    mri = STUDY / "mri_adaptation_v1/results"
    command = next(
        row for row in read(mri / "current_commands.json")
        if row["case_id"] == CASE and row["subject"] == SUBJECT and row["step_mA"] == STEP_MA
    )
    assert command["target"] == TARGET
    score_path = HERE / "mri_0p01mA_field_metrics.csv"
    with score_path.open() as source:
        scores = {
            row["stage"]: row for row in csv.DictReader(source)
            if row["case_id"] == CASE and row["subject"] == SUBJECT
        }
    stages = {
        "baseline": command["baseline_units"],
        "amplitude_with_fallback": (
            command["amplitude_units"] if float(scores["amplitude_with_fallback"]["composite_loss"])
            < float(scores["baseline"]["composite_loss"]) - 1e-12 else command["baseline_units"]
        ),
        "adapted": command["adapted_units"],
    }
    with (mri / "evaluations.csv").open() as source:
        runs = [row for row in csv.DictReader(source) if float(row["step_mA"]) == STEP_MA]
    recovery = np.array([float(row["full_recovery"]) for row in runs])
    median = float(np.median(recovery))
    nearest = min(runs, key=lambda row: (abs(float(row["full_recovery"]) - median),
                                          row["case_id"], row["subject"]))
    assert (nearest["case_id"], nearest["subject"]) == (CASE, SUBJECT)
    print("Reconstructing three field maps from the original electrode basis", flush=True)
    with h5py.File(path) as source:
        basis = source["mesh_leadfield/leadfields/tdcs_leadfield"]
        assert basis.attrs["reference_electrode"] == "Cz"
        assert basis.attrs["current"] == "1A" and basis.attrs["units"] == "V/m"
        assert basis.attrs["field"] == "E" and basis.attrs["d_type"] == "node_data"
        names = [e.decode() if isinstance(e, bytes) else str(e) for e in basis.attrs["electrode_names"]]
        allowed = command["allowed_layout"]
        candidates = command["candidate_names"]
        assert names[0] == candidates[0] == "Cz"
        fields = np.zeros((len(stages), n_cortical, 3))
        for j in allowed:
            if j == 0:
                continue
            # A basis is in V/m for 1 A. Multiplying by current in mA gives mV/m.
            vector = basis[names.index(candidates[j]) - 1, :n_cortical]
            fields += np.array([row[j] for row in stages.values()])[:, None, None] * STEP_MA * vector
    protocol = read(STUDY / "data/protocol_v2.json")
    reference = protocol["g"] * 1000
    off_weight = protocol["lambda"]
    qa_path, = EXTERNAL.glob("**/sub-control03_field_QA.json")
    qa = next(row for row in read(qa_path)["targets"] if row["target"] == TARGET)
    radius = read(EXTERNAL / "protocol.json")["target_radius_mm"]
    mask = distance <= radius
    assert int(mask.sum()) == qa["target_vertices"]
    normal = np.einsum("svc,vc->sv", fields, inward)
    magnitude = np.linalg.norm(fields, axis=2)
    comparisons = []
    for index, (stage, units) in enumerate(stages.items()):
        assert sum(units) == 0 and sum(abs(i) for i in units) <= 200
        assert max(map(abs, units)) <= 100
        assert {j for j, v in enumerate(units) if v} <= set(allowed)
        target_error = np.sqrt(np.average((normal[index, mask] - reference)**2, weights=area[mask]))
        target_mean = np.average(normal[index, mask], weights=area[mask])
        off_rms = np.sqrt(np.average(magnitude[index, ~mask]**2, weights=area[~mask]))
        loss = (target_error**2 + off_weight * off_rms**2) / reference**2
        values = dict(target_mean_normal_mV_per_m=target_mean, target_directional_rmse_mV_per_m=target_error,
                      off_target_field_rms_mV_per_m=off_rms, composite_loss=loss)
        for key, val in values.items():
            assert abs(val - float(scores[stage][key])) < 1e-9, (stage, key, val, scores[stage][key])
        comparisons.append(dict(stage=stage, **values))
    metadata = dict(subject=SUBJECT, case=CASE, target=TARGET, leadfield_sha256=digest,
                    selection="closest scene to the median full-layout recovery at 0.01 mA",
                    full_layout_recovery=float(nearest["full_recovery"]), overall_median=median,
                    target_center_mm=center.tolist(), target_radius_mm=radius,
                    target_vertices=int(mask.sum()), cortical_vertices=n_cortical,
                    values_reconciled_to_archived_field_metrics=True, stages=comparisons)
    return xyz, faces, distance, normal, magnitude, metadata


@njit
def project_surface(xyz, faces, quantities, size):
    """Orthographic z-buffer with barycentric interpolation of vertex fields."""
    depth = np.full((size, size), -np.inf)
    pixels = np.full((quantities.shape[0], size, size), np.nan)
    for a, b, c in faces:
        x0, y0, z0 = xyz[a]
        x1, y1, z1 = xyz[b]
        x2, y2, z2 = xyz[c]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-10:
            continue
        for y in range(max(0, int(np.ceil(min(y0, y1, y2)))), min(size - 1, int(max(y0, y1, y2))) + 1):
            for x in range(max(0, int(np.ceil(min(x0, x1, x2)))), min(size - 1, int(max(x0, x1, x2))) + 1):
                u = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / den
                v = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / den
                w = 1 - u - v
                if min(u, v, w) < -1e-10:
                    continue
                z = u*z0 + v*z1 + w*z2
                if z > depth[y, x]:
                    depth[y, x] = z
                    for j in range(quantities.shape[0]):
                        pixels[j, y, x] = u*quantities[j, a] + v*quantities[j, b] + w*quantities[j, c]
    return pixels


def plot(xyz, faces, distance, normal, magnitude, metadata):
    viewpoint = np.array([0.72, 0.06, 0.69])
    viewpoint /= np.linalg.norm(viewpoint)
    horiz = np.cross([0, 0, 1.0], viewpoint)
    horiz /= np.linalg.norm(horiz)
    vert = np.cross(viewpoint, horiz)
    proj = np.einsum("vi,ai->va", xyz, np.stack([horiz, vert, viewpoint]))
    assert np.isfinite(proj).all()
    center = (np.max(proj[:, :2], axis=0) + np.min(proj[:, :2], axis=0)) / 2
    size = 820
    proj[:, :2] = (proj[:, :2] - center) * ((size-22) / np.ptp(proj[:, :2], axis=0).max()) + size/2
    pixels = project_surface(proj, faces, np.vstack([normal, magnitude, distance]), size)
    assert np.count_nonzero(pixels[-1] <= metadata["target_radius_mm"]) > 50
    normal_limit = 5*np.ceil(np.quantile(np.abs(normal), 0.995) / 5)
    magnitude_limit = 5*np.ceil(np.quantile(magnitude, 0.995) / 5)
    metadata["viewpoint_from_model_xyz"] = viewpoint.tolist()
    metadata["colorbar_limits_mV_per_m"] = dict(inward_normal=[-normal_limit, normal_limit],
                                               magnitude=[0, magnitude_limit])
    metadata["colorbar_policy"] = "shared across stages per row; limits from pooled 99.5th percentile rounded up"
    fig = plt.figure(figsize=(10.45, 7.1))
    grid = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, .047], left=.105, right=.89,
                           bottom=.115, top=.895, hspace=.035, wspace=.038)
    labels = ["Original plan (quantized)", "Amplitude adjustment", "Individual current adaptation"]
    norms = [TwoSlopeNorm(vmin=-normal_limit, vcenter=0, vmax=normal_limit),
             Normalize(vmin=0, vmax=magnitude_limit)]
    cmaps = ["RdBu_r", "viridis"]
    for row in range(2):
        for column, stage in enumerate(metadata["stages"]):
            ax = fig.add_subplot(grid[row, column])
            im = ax.imshow(pixels[3*row+column], cmap=cmaps[row], norm=norms[row], origin="lower",
                           interpolation="nearest")
            ax.contour(pixels[-1], [metadata["target_radius_mm"]], colors=["black"], linewidths=2.0)
            ax.contour(pixels[-1], [metadata["target_radius_mm"]], colors=["white"], linewidths=1.0)
            ax.set_axis_off()
            if row == 0:
                ax.set_title(labels[column], fontweight="bold", fontsize=10, pad=1)
                annotation = f"Target RMSE {stage['target_directional_rmse_mV_per_m']:.2f} mV/m"
            else:
                annotation = f"Off-target RMS {stage['off_target_field_rms_mV_per_m']:.2f} mV/m"
            ax.text(.5, -.012, annotation, transform=ax.transAxes, ha="center", va="top", fontsize=9)
        cax = fig.add_subplot(grid[row, 3])
        box = cax.get_position()
        cax.set_position([box.x0 + .018, box.y0 + .04, box.width, box.height - .08])
        bar = fig.colorbar(im, cax=cax, extend="both" if row == 0 else "max")
        bar.set_label("mV/m", fontsize=9)
        bar.ax.tick_params(labelsize=8)
    fig.text(.058, .707, "Inward normal field", rotation=90, ha="center", va="center", fontweight="bold")
    fig.text(.058, .31, "Field magnitude", rotation=90, ha="center", va="center", fontweight="bold")
    fig.text(.105, .974, "Cortical electric fields before and after current adjustment",
             ha="left", va="top", fontweight="bold", fontsize=15)
    fig.text(.105, .93, "Right motor target · same head model and electrode positions · 0.01 mA step",
             ha="left", va="top", fontsize=10, color="#414b55")
    fig.text(.105, .038, "Outline: target region (10 mm radius). Metrics summarize the full cortical regions.",
             ha="left", va="bottom", fontsize=9, color="#414b55")
    fig.savefig(HERE / "representative_mri_cortical_fields.pdf")
    fig.savefig(HERE / "representative_mri_cortical_fields.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    xyz, faces, distance, normal, magnitude, metadata = load_archive()
    plot(xyz, faces, distance, normal, magnitude, metadata)
    (HERE / "representative_mri_cortical_fields_verification.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(json.dumps(metadata, indent=2), flush=True)

