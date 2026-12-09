"""Cine cardiac MRI segmentation with CineMA.

The model (the vendored ConvUNetR under :mod:`medmcp_cardiac._cinema`) labels the
right ventricle, the left-ventricular myocardium and the left-ventricular cavity on
every frame of a short-axis cine stack (3D model) or of a four-chamber long-axis cine
(2D model). Weights are baked into the container image, so a call never reaches the
network.
"""

import csv
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict, cast

from medmcp_cardiac import _outputs
from medmcp_cardiac.tools import checkpoints
from medmcp_cardiac.tools._cardiac import (
    DESC_CINEMA,
    STACK,
    Device,
    cuda_unavailable_note,
    input_warnings,
    lax_input_warnings,
    read_volume_info,
    resolve_device,
)
from medmcp_cardiac.tools.function import (
    FunctionMetrics,
    function_warnings,
    load_label_map,
    render_function_rules,
    volume_curves,
    write_function_outputs,
)
from medmcp_cardiac.tools.function import compute_function as derive_function

# Tail of the subprocess's stderr quoted back when a run fails. Enough to carry a
# torch OOM or a model trace; short enough not to flood the chat.
_ERROR_TAIL_LINES: int = 25

# Kept in sync with server_config()'s tool_timeout_sec and the Dockerfile label: a
# cine of 30 frames is well under a minute on a GPU, but on CPU each frame is a few
# forward passes of a 100M-parameter network and the whole series can take an hour.
SUBPROCESS_TIMEOUT_SEC: float = 3600.0


class SegmentationResult(TypedDict):
    """A completed short-axis cine segmentation run."""

    input_path: str
    segmentation_path: str
    labels_path: str
    n_frames: int
    n_slices: int
    checkpoint: str
    device: str
    ed_frame: int | None
    es_frame: int | None
    ed_image_path: str | None
    ed_segmentation_path: str | None
    es_image_path: str | None
    es_segmentation_path: str | None
    ed_labels_path: str | None
    es_labels_path: str | None
    function: FunctionMetrics | None
    volumes_path: str | None
    function_path: str | None
    sidecar_paths: list[str]
    warnings: list[str]
    _render: str


class LaxMetrics(TypedDict):
    """Area-based function from one four-chamber plane."""

    plane: int
    n_frames: int
    ed_frame: int
    es_frame: int
    lv_eda_mm2: float
    lv_esa_mm2: float
    lv_fac_percent: float
    rv_eda_mm2: float
    rv_esa_mm2: float
    rv_fac_percent: float


class LaxSegmentationResult(TypedDict):
    """A completed long-axis cine segmentation run."""

    input_path: str
    segmentation_path: str
    labels_path: str
    n_frames: int
    n_planes: int
    checkpoint: str
    device: str
    ed_frame: int | None
    es_frame: int | None
    ed_image_path: str | None
    ed_segmentation_path: str | None
    es_image_path: str | None
    es_segmentation_path: str | None
    ed_labels_path: str | None
    es_labels_path: str | None
    metrics: LaxMetrics | None
    areas_path: str | None
    sidecar_paths: list[str]
    warnings: list[str]
    _render: str


class AreaCurves(TypedDict):
    """Per-frame areas (mm^2) of one plane."""

    left_ventricle: list[float]
    myocardium: list[float]
    right_ventricle: list[float]


def write_label_table(segmentation: Path) -> Path:
    """Write the ``index``/``name`` table beside a label map (``X_dseg.tsv``), the viewer's key."""
    return _outputs.write_label_table(segmentation, checkpoints.LABELS)


class _FrameExport(TypedDict):
    """One cardiac phase exported as a 3D image + label map pair."""

    image: Path
    segmentation: Path
    labels: Path
    sidecars: list[Path]


def _export_frame(
    image_path: Path,
    segmentation_path: Path,
    labels: Any,
    frame: int,
    phase: str,
    output_dir: Path | None,
    tool: str,
) -> _FrameExport:
    """Write one phase of the cine and its label map as 3D volumes the viewer can overlay.

    The viewer shows one frame of a 4D volume at a time and cannot yet pair a 4D label
    map with it, so ED and ES are exported beside the cine as
    ``<stem>_phase-ED_desc-cinema.nii.gz`` + ``<stem>_phase-ED_desc-cinema_dseg.nii.gz``
    (with its ``_dseg.tsv``; ``phase-ES`` likewise), each with a ``.json`` sidecar.
    """
    import nibabel as nib
    import numpy as np

    load_image = cast(Callable[[str], Any], nib.load)  # pyright: ignore[reportUnknownMemberType]
    img = load_image(str(image_path))
    frame_data: Any = np.asarray(img.dataobj[..., frame])
    entities = {"phase": phase}
    image_out = _outputs.derived_path(
        image_path, desc=DESC_CINEMA, entities=entities, ext=".nii.gz", output_dir=output_dir
    )
    nib.save(nib.Nifti1Image(frame_data, img.affine), str(image_out))  # pyright: ignore[reportUnknownMemberType]

    label_data: Any = np.asarray(labels[..., frame], dtype=np.uint8)
    label_out = _outputs.derived_path(
        image_path,
        desc=DESC_CINEMA,
        entities=entities,
        suffix="dseg",
        ext=".nii.gz",
        output_dir=output_dir,
    )
    nib.save(nib.Nifti1Image(label_data, img.affine), str(label_out))  # pyright: ignore[reportUnknownMemberType]
    table = write_label_table(label_out)
    parameters: dict[str, object] = {"phase": phase, "frame": frame}
    sidecars = [
        _outputs.write_sidecar(
            image_out, stack=STACK, tool=tool, sources=[image_path], parameters=parameters
        ),
        _outputs.write_sidecar(
            label_out,
            stack=STACK,
            tool=tool,
            sources=[image_path, segmentation_path],
            parameters=parameters,
        ),
    ]
    return {"image": image_out, "segmentation": label_out, "labels": table, "sidecars": sidecars}


def _segmentation_output(input_path: Path, output_dir: Path | None) -> Path:
    """``<stem>_desc-cinema_dseg.nii.gz`` beside the input (or in the folder asked for)."""
    return _outputs.derived_path(
        input_path, desc=DESC_CINEMA, suffix="dseg", ext=".nii.gz", output_dir=output_dir
    )


def _device_warnings(resolved: str, n_frames: int, n_planes: int) -> list[str]:
    """What a CPU fallback means for this run."""
    if resolved != "cpu":
        return []
    warnings: list[str] = []
    note = cuda_unavailable_note()
    if note:
        warnings.append(note)
    work = n_frames * n_planes
    warnings.append(
        f"Running on CPU: {work} frame(s) to segment can take many minutes (seconds on a GPU)."
    )
    return warnings


def _run_model(
    input_path: Path,
    output: Path,
    info: checkpoints.CheckpointInfo,
    resolved: str,
) -> dict[str, Any]:
    """Run the inference subprocess for one series and return its result record."""
    is_sax = info["view"] == "sax"
    with tempfile.TemporaryDirectory(prefix="medmcp_cardiac_") as scratch:
        scratch_dir = Path(scratch)
        request = {
            "input_path": str(input_path),
            "output": str(output),
            "view": info["view"],
            "hf_repo_id": checkpoints.HF_REPO_ID,
            "weights": info["weights"],
            "config": info["config"],
            "device": resolved,
            "target_spacing_mm": list(
                checkpoints.TARGET_SPACING_MM if is_sax else checkpoints.LAX_TARGET_SPACING_MM
            ),
            "patch_size": list(checkpoints.PATCH_SIZE if is_sax else checkpoints.LAX_PATCH_SIZE),
        }
        request_file = scratch_dir / "request.json"
        result_file = scratch_dir / "result.json"
        request_file.write_text(json.dumps(request))

        try:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "medmcp_cardiac.tools._run_cinema",
                    str(request_file),
                    str(result_file),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=SUBPROCESS_TIMEOUT_SEC,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"CineMA timed out after {SUBPROCESS_TIMEOUT_SEC:.0f} s on {input_path.name} "
                f"(device {resolved})."
            ) from exc
        if completed.returncode != 0 or not result_file.exists():
            tail = "\n".join(completed.stderr.strip().splitlines()[-_ERROR_TAIL_LINES:])
            raise RuntimeError(f"CineMA failed on {input_path.name}:\n{tail}")
        return cast(dict[str, Any], json.loads(result_file.read_text()))


def segment_cine_sax(
    input_path: Path,
    output_dir: Path | None = None,
    checkpoint: checkpoints.Checkpoint = checkpoints.DEFAULT_CHECKPOINT,
    device: Device = "auto",
    compute_function: bool = True,
    height_cm: float | None = None,
    weight_kg: float | None = None,
    heart_rate_bpm: float | None = None,
) -> SegmentationResult:
    """Segment the ventricles on a short-axis cine cardiac MRI and measure function.

    Labels the right ventricle (1), the left-ventricular myocardium (2) and the
    left-ventricular cavity (3) on every frame of a short-axis (SAX) cine stack with
    CineMA, a cardiac MRI foundation model fine-tuned for segmentation. The input is
    a 4D NIfTI (x, y, slices, frames); convert DICOM with the DICOM stack first.

    Writes a single multilabel volume (one label map per frame) with its label table,
    and by default also the ventricular function report: end-diastolic and
    end-systolic volumes, stroke volume and ejection fraction for both ventricles, and
    LV mass (``compute_function``). The ED and ES phases are exported as 3D image +
    label pairs so the workspace viewer can show them as overlays.

    Where it writes (MedMCP's file convention), for an input ``sub-01_cine.nii.gz``:

    - beside the input: ``sub-01_cine_desc-cinema_dseg.nii.gz`` with its label table
      ``sub-01_cine_desc-cinema_dseg.tsv`` (``index``, ``name``), and the ED/ES pairs
      ``sub-01_cine_phase-ED_desc-cinema.nii.gz`` +
      ``sub-01_cine_phase-ED_desc-cinema_dseg.nii.gz`` (``phase-ES`` likewise);
    - the tables in ``results/medmcp/cardiac/`` under the input's folders:
      ``sub-01_cine_volume-curves.csv`` and ``sub-01_cine_ventricular-function.csv``;
    - a ``.json`` sidecar beside every file saying what made it.

    Running it again on the same input replaces these files.

    Three checkpoints are available, all producing the same labels: ``"mnms2"``
    (default; multi-vendor, multi-disease training data), ``"mnms"`` and ``"acdc"``.

    Args:
        input_path: Short-axis cine NIfTI (``.nii`` or ``.nii.gz``), 4D. A 3D volume
            is segmented as a single frame, without function.
        output_dir: A folder the user asked for: every output goes into it as is,
            with the names above. Leave empty to write the images beside the input
            and the tables to ``results/medmcp/cardiac/``.
        checkpoint: Which fine-tuned weights to use.
        device: ``"auto"`` (default), ``"cuda"``, ``"mps"`` or ``"cpu"``.
        compute_function: Also derive volumes and ejection fraction from the
            segmentation (needs a 4D input).
        height_cm: Patient height, to index volumes to body surface area.
        weight_kg: Patient weight, to index volumes to body surface area.
        heart_rate_bpm: Heart rate during the acquisition, for cardiac output.

    Returns:
        Paths to the segmentation, its label table, the ED/ES exports (with their
        label tables), the CSVs and every sidecar; the function metrics (or
        ``None``), the resolved device, and any warnings worth relaying.

    Raises:
        FileNotFoundError: if ``input_path`` does not exist.
        ValueError: if the checkpoint is unknown or the input is not a 3D/4D volume.
        RuntimeError: if the segmentation itself fails.
    """
    input_path = Path(input_path).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input volume not found: {input_path}")
    info = checkpoints.checkpoint_info(checkpoint, "sax")
    if (height_cm is None) != (weight_kg is None):
        raise ValueError("height_cm and weight_kg must be given together")

    volume = read_volume_info(input_path)

    resolved = resolve_device(device)
    warnings = _device_warnings(resolved, volume["n_frames"], 1)
    warnings.extend(input_warnings(input_path, volume))

    output = _segmentation_output(input_path, output_dir)
    _run_model(input_path, output, info, resolved)
    labels_path = write_label_table(output)
    sidecars = [
        _outputs.write_sidecar(
            output,
            stack=STACK,
            tool="segment_cine_sax",
            sources=[input_path],
            parameters={"model": "CineMA", "view": "sax", "checkpoint": checkpoint},
            extra={"Device": resolved},
        )
    ]

    result: SegmentationResult = {
        "input_path": str(input_path),
        "segmentation_path": str(output),
        "labels_path": str(labels_path),
        "n_frames": volume["n_frames"],
        "n_slices": volume["n_slices"],
        "checkpoint": checkpoint,
        "device": resolved,
        "ed_frame": None,
        "es_frame": None,
        "ed_image_path": None,
        "ed_segmentation_path": None,
        "es_image_path": None,
        "es_segmentation_path": None,
        "ed_labels_path": None,
        "es_labels_path": None,
        "function": None,
        "volumes_path": None,
        "function_path": None,
        "sidecar_paths": [],
        "warnings": warnings,
        "_render": "",
    }

    if compute_function and volume["n_frames"] > 1:
        labels, voxel_volume_ml = load_label_map(output)
        curves = volume_curves(labels, voxel_volume_ml)
        metrics = derive_function(curves, height_cm, weight_kg, heart_rate_bpm)
        warnings.extend(function_warnings(curves, metrics))
        _record_phases(
            result,
            input_path,
            output,
            labels,
            metrics["ed_frame"],
            metrics["es_frame"],
            output_dir,
            "segment_cine_sax",
            sidecars,
        )
        result["function"] = metrics
        volumes_path, function_path, function_sidecars = write_function_outputs(
            input_path,
            curves,
            metrics,
            sources=[output],
            tool="segment_cine_sax",
            parameters={
                "height_cm": height_cm,
                "weight_kg": weight_kg,
                "heart_rate_bpm": heart_rate_bpm,
            },
            output_dir=output_dir,
        )
        sidecars.extend(function_sidecars)
        result["volumes_path"] = str(volumes_path)
        result["function_path"] = str(function_path)

    result["sidecar_paths"] = [str(p) for p in sidecars]
    result["_render"] = _render_rules(with_function=result["function"] is not None)
    return result


class _PhaseFields(TypedDict):
    """The ED/ES keys both segmentation results share."""

    ed_frame: int | None
    es_frame: int | None
    ed_image_path: str | None
    ed_segmentation_path: str | None
    es_image_path: str | None
    es_segmentation_path: str | None
    ed_labels_path: str | None
    es_labels_path: str | None


def _record_phases(
    result: Any,
    input_path: Path,
    segmentation_path: Path,
    labels: Any,
    ed_frame: int,
    es_frame: int,
    output_dir: Path | None,
    tool: str,
    sidecars: list[Path],
) -> None:
    """Export the ED and ES pairs and put their paths into *result* (and *sidecars*)."""
    ed = _export_frame(input_path, segmentation_path, labels, ed_frame, "ED", output_dir, tool)
    es = _export_frame(input_path, segmentation_path, labels, es_frame, "ES", output_dir, tool)
    fields: _PhaseFields = {
        "ed_frame": ed_frame,
        "es_frame": es_frame,
        "ed_image_path": str(ed["image"]),
        "ed_segmentation_path": str(ed["segmentation"]),
        "es_image_path": str(es["image"]),
        "es_segmentation_path": str(es["segmentation"]),
        "ed_labels_path": str(ed["labels"]),
        "es_labels_path": str(es["labels"]),
    }
    result.update(fields)
    sidecars.extend([*ed["sidecars"], *es["sidecars"]])


def _render_rules(with_function: bool) -> str:
    """Display rules for a segmentation result, with or without a function report."""
    head = (
        "DISPLAY RULES -- follow exactly:\n"
        "Report the segmentation as a compact key-value list:\n"
        "  Input:  <input_path>\n"
        "  Output: <segmentation_path> (labels: right ventricle, myocardium, left ventricle; "
        "<n_frames> frames, <n_slices> slices)\n"
        "  Model:  CineMA, checkpoint <checkpoint>\n"
        "  Device: <device>\n"
        "Substitute values from the result dict. Omit internal keys.\n"
    )
    if not with_function:
        return head + (
            "Relay every entry of 'warnings' verbatim -- they change how the result "
            "should be read.\n"
            "NEXT ACTION: Tell the user the output path and offer to open it in the viewer "
            "as an overlay. No ventricular function was computed; say why if a warning "
            "explains it. The tool already verified every path it returns -- do not "
            "recheck them."
        )
    return (
        head
        + "Then "
        + render_function_rules("function.")
        + "\nFor the viewer, offer the end-diastolic pair: open <ed_image_path> and "
        "overlay <ed_segmentation_path> (the end-systolic pair is <es_image_path> + "
        "<es_segmentation_path>)."
    )


# ── Long-axis four-chamber ──────────────────────────────────────────────────────


def area_curves(labels: Any, pixel_area_mm2: float) -> dict[int, AreaCurves]:
    """Per-plane, per-frame areas in mm^2 from a (x, y, planes, frames) label map."""
    import numpy as np

    arr: Any = np.asarray(labels)
    if arr.ndim == 3:
        arr = arr[..., None]
    if arr.ndim != 4:
        raise ValueError(f"expected a 3D or 4D label map, got shape {arr.shape}")
    curves: dict[int, AreaCurves] = {}
    for plane in range(arr.shape[2]):
        sub: Any = arr[:, :, plane, :]

        def curve(value: int, sub: Any = sub) -> list[float]:
            counts: Any = np.count_nonzero(sub == value, axis=(0, 1))
            return [float(c) * pixel_area_mm2 for c in counts]

        curves[plane] = {
            "left_ventricle": curve(checkpoints.LV_LABEL),
            "myocardium": curve(checkpoints.MYO_LABEL),
            "right_ventricle": curve(checkpoints.RV_LABEL),
        }
    return curves


def lax_metrics(curves: dict[int, AreaCurves]) -> LaxMetrics:
    """Fractional area change for both ventricles on the plane with the largest LV.

    ED is the frame of maximal LV area and ES the frame of minimal LV area on that
    plane; the RV is measured at the same frames.

    Raises:
        ValueError: with fewer than two frames or when no plane shows an LV.
    """
    best = max(curves, key=lambda p: max(curves[p]["left_ventricle"]))
    lv = curves[best]["left_ventricle"]
    rv = curves[best]["right_ventricle"]
    if len(lv) < 2:
        raise ValueError("area change needs a cine series with at least two frames")
    if max(lv) <= 0:
        raise ValueError("no left-ventricle pixels on any plane; the segmentation is empty")
    ed = max(range(len(lv)), key=lambda i: lv[i])
    es = min(range(len(lv)), key=lambda i: lv[i])
    return {
        "plane": best,
        "n_frames": len(lv),
        "ed_frame": ed,
        "es_frame": es,
        "lv_eda_mm2": lv[ed],
        "lv_esa_mm2": lv[es],
        "lv_fac_percent": 100.0 * (lv[ed] - lv[es]) / lv[ed],
        "rv_eda_mm2": rv[ed],
        "rv_esa_mm2": rv[es],
        "rv_fac_percent": 100.0 * (rv[ed] - rv[es]) / rv[ed] if rv[ed] > 0 else 0.0,
    }


def write_areas_csv(path: Path, curves: dict[int, AreaCurves]) -> Path:
    """One row per plane and frame with the three structure areas in mm^2."""
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["plane", "frame", "left_ventricle_mm2", "myocardium_mm2", "right_ventricle_mm2"]
        )
        for plane, curve in curves.items():
            rows = zip(
                curve["left_ventricle"], curve["myocardium"], curve["right_ventricle"], strict=True
            )
            for frame, (lv, myo, rv) in enumerate(rows):
                writer.writerow([plane, frame, f"{lv:.1f}", f"{myo:.1f}", f"{rv:.1f}"])
    return path


def segment_cine_lax4c(
    input_path: Path,
    output_dir: Path | None = None,
    checkpoint: checkpoints.LaxCheckpoint = checkpoints.DEFAULT_LAX_CHECKPOINT,
    device: Device = "auto",
    compute_metrics: bool = True,
) -> LaxSegmentationResult:
    """Segment the ventricles on a four-chamber long-axis cine and measure area change.

    Labels the right ventricle (1), the left-ventricular myocardium (2) and the
    left-ventricular cavity (3) on every frame of a four-chamber (4CH) long-axis cine
    with CineMA's 2D long-axis model. The input is a NIfTI with one plane over time
    (x, y, 1, frames); a stack of several planes is accepted and each plane is
    segmented on its own.

    Writes a label map (one per frame) with its label table, ED/ES image + label pairs
    for the viewer, and by default the area-based function: LV and RV end-diastolic
    and end-systolic areas and fractional area change, from the plane with the largest
    LV. Volumes and ejection fraction come from the short-axis stack
    (``segment_cine_sax``); this view complements them.

    Where it writes (MedMCP's file convention), for an input ``sub-01_4ch.nii.gz``:
    beside the input ``sub-01_4ch_desc-cinema_dseg.nii.gz`` (+ ``.tsv`` label table)
    and the pairs ``sub-01_4ch_phase-ED_desc-cinema.nii.gz`` +
    ``sub-01_4ch_phase-ED_desc-cinema_dseg.nii.gz`` (``phase-ES`` likewise); the
    per-frame areas in ``results/medmcp/cardiac/`` under the input's folders as
    ``sub-01_4ch_area-curves.csv``; a ``.json`` sidecar beside every file.

    Args:
        input_path: Four-chamber cine NIfTI (``.nii`` or ``.nii.gz``).
        output_dir: A folder the user asked for: every output goes into it as is,
            with the names above. Leave empty to write the images beside the input
            and the table to ``results/medmcp/cardiac/``.
        checkpoint: Which fine-tuned weights to use (``"mnms2"``).
        device: ``"auto"`` (default), ``"cuda"``, ``"mps"`` or ``"cpu"``.
        compute_metrics: Also derive the area curves and fractional area change.

    Returns:
        Paths to the segmentation, its label table, the ED/ES exports (with their
        label tables), the area CSV and every sidecar; the area metrics (or
        ``None``), the resolved device, and any warnings worth relaying.

    Raises:
        FileNotFoundError: if ``input_path`` does not exist.
        ValueError: if the checkpoint is unknown or the input is not a 3D/4D volume.
        RuntimeError: if the segmentation itself fails.
    """
    input_path = Path(input_path).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input volume not found: {input_path}")
    info = checkpoints.checkpoint_info(checkpoint, "lax_4c")

    volume = read_volume_info(input_path)

    resolved = resolve_device(device)
    warnings = _device_warnings(resolved, volume["n_frames"], volume["n_slices"])
    warnings.extend(lax_input_warnings(input_path, volume))

    output = _segmentation_output(input_path, output_dir)
    _run_model(input_path, output, info, resolved)
    labels_path = write_label_table(output)
    sidecars = [
        _outputs.write_sidecar(
            output,
            stack=STACK,
            tool="segment_cine_lax4c",
            sources=[input_path],
            parameters={"model": "CineMA", "view": "lax_4c", "checkpoint": checkpoint},
            extra={"Device": resolved},
        )
    ]

    result: LaxSegmentationResult = {
        "input_path": str(input_path),
        "segmentation_path": str(output),
        "labels_path": str(labels_path),
        "n_frames": volume["n_frames"],
        "n_planes": volume["n_slices"],
        "checkpoint": checkpoint,
        "device": resolved,
        "ed_frame": None,
        "es_frame": None,
        "ed_image_path": None,
        "ed_segmentation_path": None,
        "es_image_path": None,
        "es_segmentation_path": None,
        "ed_labels_path": None,
        "es_labels_path": None,
        "metrics": None,
        "areas_path": None,
        "sidecar_paths": [],
        "warnings": warnings,
        "_render": "",
    }

    if compute_metrics and volume["n_frames"] > 1:
        labels, _ = load_label_map(output)
        sx, sy = volume["spacing_mm"][0], volume["spacing_mm"][1]
        curves = area_curves(labels, sx * sy)
        metrics = lax_metrics(curves)
        lv = curves[metrics["plane"]]["left_ventricle"]
        if any(v <= 0 for v in lv):
            warnings.append(
                "The left ventricle was not found on every frame of the chosen plane; "
                "ED/ES and the areas may be wrong."
            )
        _record_phases(
            result,
            input_path,
            output,
            labels,
            metrics["ed_frame"],
            metrics["es_frame"],
            output_dir,
            "segment_cine_lax4c",
            sidecars,
        )
        result["metrics"] = metrics
        areas_path = write_areas_csv(
            _outputs.result_path(
                STACK, "area-curves", ".csv", source=input_path, output_dir=output_dir
            ),
            curves,
        )
        sidecars.append(
            _outputs.write_sidecar(
                areas_path,
                stack=STACK,
                tool="segment_cine_lax4c",
                sources=[output],
                parameters={"plane": metrics["plane"]},
            )
        )
        result["areas_path"] = str(areas_path)

    result["sidecar_paths"] = [str(p) for p in sidecars]

    result["_render"] = (
        "DISPLAY RULES -- follow exactly:\n"
        "Report the segmentation as a compact key-value list:\n"
        "  Input:  <input_path>\n"
        "  Output: <segmentation_path> (labels: right ventricle, myocardium, left ventricle; "
        "<n_frames> frames, <n_planes> plane(s))\n"
        "  Model:  CineMA long-axis, checkpoint <checkpoint>\n"
        "  Device: <device>\n"
        + (
            "Then the area metrics from 'metrics' as a short table: LV EDA / ESA (mm2, "
            "whole numbers) and fractional area change (%), the same for the RV, naming "
            "the plane and the ED/ES frames used (zero-based). Say that areas on one "
            "plane are not volumes: ejection fraction comes from the short-axis stack.\n"
            if result["metrics"] is not None
            else "No area metrics were computed; say why if a warning explains it.\n"
        )
        + "Relay every entry of 'warnings' verbatim.\n"
        "These are research measurements from an automatic segmentation, not a clinical "
        "finding.\n"
        "NEXT ACTION: Offer to open <ed_image_path> with <ed_segmentation_path> as the "
        "overlay in the viewer. The tool already verified every path it returns -- do "
        "not recheck them."
    )
    return result
