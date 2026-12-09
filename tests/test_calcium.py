"""Tests for the Agatston calcium score on a synthetic CT."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from medmcp_cardiac.tools._components import (
    components_touching_2d,
    label_components_2d,
    largest_component_2d,
)
from medmcp_cardiac.tools.calcium import (
    agatston_category,
    cardiac_calcium_score,
    density_factor,
    score_volume,
)
from tests import _nifti


def test_density_factor_bands() -> None:
    """The four Agatston density bands."""
    assert [density_factor(v) for v in (130, 199, 200, 299, 300, 399, 400, 1000)] == [
        1,
        1,
        2,
        2,
        3,
        3,
        4,
        4,
    ]


def test_categories() -> None:
    """The conventional score bands."""
    assert agatston_category(0).startswith("0")
    assert "minimal" in agatston_category(5)
    assert "mild" in agatston_category(50)
    assert "moderate" in agatston_category(400)
    assert "severe" in agatston_category(401)


def test_components_2d() -> None:
    """Two blobs, one diagonal-touching pair counted as one component."""
    mask = np.zeros((8, 8), dtype=bool)
    mask[1, 1] = mask[2, 2] = True  # diagonal neighbours: one component
    mask[6, 6] = True
    labels, n = label_components_2d(mask)
    assert n == 2
    assert labels[1, 1] == labels[2, 2] != labels[6, 6]
    largest = largest_component_2d(mask)
    assert largest.sum() == 2
    anchor = np.zeros((8, 8), dtype=bool)
    anchor[5, 5] = True
    assert components_touching_2d(mask, anchor).sum() == 1


def _ct_with_lesions() -> tuple[Any, Any]:
    """A soft-tissue CT with two lesions: 3x3 at 250 HU, 2x2 at 450 HU, one at 10 HU."""
    ct = np.full((40, 40, 6), 40.0, dtype=np.float32)
    ct[:, :, 0] = -1000.0  # some air, so the volume reads as CT
    ct[10:13, 10:13, 2] = 250.0
    ct[20:22, 20:22, 3] = 450.0
    ct[30:32, 30:32, 4] = 100.0  # below threshold
    ct[5:8, 30:33, 2] = 500.0  # outside the mask
    mask = np.zeros((40, 40, 6), dtype=np.uint8)
    mask[8:26, 8:26, :] = 1  # "heart"
    mask[0:4, 0:4, :] = 2  # "aorta"
    return ct, mask


def test_score_volume_on_the_phantom() -> None:
    """Scores add up by area x factor x (slice / 3 mm)."""
    ct, mask = _ct_with_lesions()
    lesions, counted, volume = score_volume(ct, mask == 1, (1.0, 1.0, 3.0))
    scores = sorted(lesion["score"] for lesion in lesions)
    assert scores == pytest.approx([4.0 * 4, 9.0 * 2])
    assert counted.sum() == 13
    assert volume == pytest.approx(13 * 3.0)


def _case(tmp_path: Path) -> tuple[Path, Path]:
    """The phantom as ``p01/ct.nii.gz`` with TotalSegmentator's label map beside it."""
    ct, mask = _ct_with_lesions()
    affine: Any = np.diag([1.0, 1.0, 3.0, 1.0])
    case = tmp_path / "p01"
    case.mkdir()
    ct_path = _nifti.save(ct, affine, case / "ct.nii.gz")
    mask_path = _nifti.save(mask, affine, case / "ct_desc-totalseg_dseg.nii.gz")
    return ct_path, mask_path


def test_tool_end_to_end(tmp_path: Path) -> None:
    """Names resolve through the mask's ``_dseg.tsv``; the map goes beside the CT."""
    ct_path, mask_path = _case(tmp_path)
    (tmp_path / "p01" / "ct_desc-totalseg_dseg.tsv").write_text("index\tname\n1\theart\n2\taorta\n")

    result = cardiac_calcium_score(ct_path, mask_path)

    assert result["structures"] == ["heart"]
    assert result["agatston_score"] == pytest.approx(34.0)
    assert result["n_lesions"] == 2
    assert "mild" in result["category"]
    case = tmp_path / "p01"
    assert result["calcium_mask_path"] == str(case / "ct_desc-agatston_dseg.nii.gz")
    assert _nifti.load_array(result["calcium_mask_path"]).sum() == 13
    assert result["labels_path"] == str(case / "ct_desc-agatston_dseg.tsv")
    assert Path(result["labels_path"]).read_text() == "index\tname\n1\tcalcium\n"
    lesions = tmp_path / "results" / "medmcp" / "cardiac" / "p01" / "ct_calcium-lesions.csv"
    assert result["lesions_path"] == str(lesions)
    assert lesions.read_text().startswith("slice,area_mm2,")
    assert result["warnings"] == []

    sidecars = [Path(p) for p in result["sidecar_paths"]]
    assert sidecars == [case / "ct_desc-agatston_dseg.json", lesions.with_suffix(".json")]
    record = json.loads(sidecars[0].read_text())
    assert record["Sources"] == [str(ct_path), str(mask_path)]
    assert record["GeneratedBy"][0]["Tool"] == "cardiac_calcium_score"
    assert record["Parameters"]["structures"] == ["heart"]

    with pytest.raises(ValueError, match=r"Not in ct_desc-totalseg_dseg\.tsv"):
        cardiac_calcium_score(ct_path, mask_path, structures=["coronary"])
    assert cardiac_calcium_score(ct_path, mask_path, label_values=[2])["agatston_score"] == 0


def test_legacy_labels_csv_is_still_read(tmp_path: Path) -> None:
    """A label map from before the convention (``X_dseg`` + ``X_labels.csv``) still works."""
    ct, mask = _ct_with_lesions()
    affine: Any = np.diag([1.0, 1.0, 3.0, 1.0])
    ct_path = _nifti.save(ct, affine, tmp_path / "sub-01_ct.nii.gz")
    mask_path = _nifti.save(mask, affine, tmp_path / "sub-01_ct_dseg.nii.gz")
    (tmp_path / "sub-01_ct_labels.csv").write_text("label,structure\n1,heart\n2,aorta\n")

    result = cardiac_calcium_score(ct_path, mask_path)

    assert result["agatston_score"] == pytest.approx(34.0)
    with pytest.raises(ValueError, match=r"Not in sub-01_ct_labels\.csv"):
        cardiac_calcium_score(ct_path, mask_path, structures=["coronary"])


def test_the_tsv_wins_over_an_old_labels_csv(tmp_path: Path) -> None:
    """With both tables beside a mask, the convention's ``_dseg.tsv`` is the one read."""
    ct, mask = _ct_with_lesions()
    affine: Any = np.diag([1.0, 1.0, 3.0, 1.0])
    ct_path = _nifti.save(ct, affine, tmp_path / "ct.nii.gz")
    mask_path = _nifti.save(mask, affine, tmp_path / "ct_dseg.nii.gz")
    (tmp_path / "ct_dseg.tsv").write_text("index\tname\n1\theart\n")
    (tmp_path / "ct_labels.csv").write_text("label,structure\n2,heart\n")

    assert cardiac_calcium_score(ct_path, mask_path)["agatston_score"] == pytest.approx(34.0)


def test_no_label_table_asks_for_label_values(tmp_path: Path) -> None:
    """A mask with no table beside it cannot resolve names, and says what to do."""
    ct_path, mask_path = _case(tmp_path)
    with pytest.raises(ValueError, match="label_values"):
        cardiac_calcium_score(ct_path, mask_path)


def test_named_output_dir_takes_everything(tmp_path: Path) -> None:
    """A folder the user names gets the map, its table and the CSV, with the usual names."""
    ct_path, mask_path = _case(tmp_path)
    out = tmp_path / "mine"

    result = cardiac_calcium_score(ct_path, mask_path, label_values=[1], output_dir=out)

    assert result["calcium_mask_path"] == str(out / "ct_desc-agatston_dseg.nii.gz")
    assert result["labels_path"] == str(out / "ct_desc-agatston_dseg.tsv")
    assert result["lesions_path"] == str(out / "ct_calcium-lesions.csv")
    assert all(Path(p).is_file() for p in result["sidecar_paths"])
    assert not (tmp_path / "results").exists()


def test_contrast_and_non_ct_warnings(tmp_path: Path) -> None:
    """A bright heart warns about contrast; a non-HU volume warns about the threshold."""
    ct, mask = _ct_with_lesions()
    ct[mask == 1] = 300.0  # enhanced blood pool
    affine: Any = np.diag([1.0, 1.0, 3.0, 1.0])
    ct_path = _nifti.save(ct, affine, tmp_path / "ct.nii.gz")
    mask_path = _nifti.save(mask, affine, tmp_path / "ct_dseg.nii.gz")
    result = cardiac_calcium_score(ct_path, mask_path, label_values=[1])
    assert any("contrast" in w for w in result["warnings"])

    mr = np.abs(ct)  # no negative values: not Hounsfield
    mr_path = _nifti.save(mr, affine, tmp_path / "mr.nii.gz")
    result = cardiac_calcium_score(mr_path, mask_path, label_values=[1])
    assert any("Hounsfield" in w for w in result["warnings"])


def test_grid_mismatch_is_refused(tmp_path: Path) -> None:
    """A mask on another grid cannot be used."""
    ct, mask = _ct_with_lesions()
    ct_path = _nifti.save(ct, np.eye(4), tmp_path / "ct.nii.gz")
    mask_path = _nifti.save(mask[:20], np.eye(4), tmp_path / "ct_dseg.nii.gz")
    with pytest.raises(ValueError, match="grid"):
        cardiac_calcium_score(ct_path, mask_path, label_values=[1])
