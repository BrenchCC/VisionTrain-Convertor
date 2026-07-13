"""Convert Hikvision VisionTrain annotations into standard dataset formats."""

from __future__ import annotations

import os
import io
import json
import math
import shutil
import hashlib
import logging
import tempfile
import contextlib
import xml.etree.ElementTree as ET
from pathlib import Path
from dataclasses import field
from dataclasses import dataclass
from typing import (
    Any,
    Dict,
    List,
    Tuple,
    Optional,
    Sequence
)

import numpy as np
from tqdm import tqdm
from PIL import Image, ImageDraw
from pycocotools.coco import COCO
from pycocotools import mask as mask_utils

logger = logging.getLogger(__name__)


FOREGROUND_NAME = "划伤"
IMAGE_SUFFIXES = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}


class ConversionError(RuntimeError):
    """Raised when VisionTrain data cannot be converted safely."""


@dataclass
class _Annotation:
    """One foreground polygon from a source annotation."""

    polygon: List[float]


@dataclass
class _Sample:
    """Normalized internal representation of an indexed source image."""

    image_id: int
    file_name: str
    width: int
    height: int
    labeled: bool
    image_path: Path
    status: str
    decision_reason: str
    annotation_source: str
    annotations: List[_Annotation] = field(default_factory = list)
    xml_cross_checked: bool = False
    mask_path: Optional[Path] = None
    mask_values: List[int] = field(default_factory = list)
    mask_sha256: str = ""
    polygon_mask_iou: Optional[float] = None
    coordinate_bounds: Optional[Dict[str, float]] = None
    image_sha256: str = ""


def audit_source(source: os.PathLike[str] | str) -> Dict[str, Any]:
    """Audit a VisionTrain source without modifying it.

    Args:
        source: Directory containing the VisionTrain project export.

    Returns:
        A JSON-serializable report describing usable, excluded, and ignored data.

    Raises:
        ConversionError: If the source is structurally invalid or unsafe to read.
    """
    _, report = _inspect_source(Path(source), ambiguous_policy = "exclude")
    return report


def convert_dataset(
    source: os.PathLike[str] | str,
    output: os.PathLike[str] | str,
    ambiguous_policy: str = "exclude"
) -> Dict[str, Any]:
    """Convert a VisionTrain export into COCO, YOLO, and semantic datasets.

    Args:
        source: Directory containing the VisionTrain project export.
        output: New destination directory; it must not already exist.
        ambiguous_policy: Handling for unlabeled background-marked images. Supported
            values are ``exclude``, ``negative``, and ``error``.

    Returns:
        The generated JSON-serializable manifest.

    Raises:
        ConversionError: If inspection, conversion, or validation fails.
    """
    if ambiguous_policy not in {"exclude", "negative", "error"}:
        raise ConversionError(
            "ambiguous_policy must be one of: exclude, negative, error"
        )

    source_path = Path(source).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    if output_path == source_path or source_path in output_path.parents:
        raise ConversionError(
            f"Output directory must be outside the read-only source: {output_path}"
        )
    if output_path.exists():
        raise ConversionError(f"Output directory already exists: {output_path}")

    samples, audit_report = _inspect_source(
        source_path,
        ambiguous_policy = ambiguous_policy
    )
    if audit_report["errors"]:
        details = "; ".join(audit_report["errors"])
        raise ConversionError(f"Source audit failed: {details}")

    included = [sample for sample in samples if sample.status in {"positive", "negative"}]
    output_path.parent.mkdir(parents = True, exist_ok = True)
    staging_path = Path(
        tempfile.mkdtemp(
            prefix = f".{output_path.name}.staging-",
            dir = output_path.parent
        )
    )

    try:
        _create_output_layout(staging_path)
        manifest = _write_dataset(
            source_path,
            staging_path,
            included,
            samples,
            audit_report
        )
        _write_json(staging_path / "manifest.json", manifest)
        _write_json(staging_path / "audit_report.json", audit_report)
        validation = validate_dataset(staging_path)
        manifest["validation"] = validation
        _write_json(staging_path / "manifest.json", manifest)
        os.replace(staging_path, output_path)
    except Exception as error:
        shutil.rmtree(staging_path, ignore_errors = True)
        if isinstance(error, ConversionError):
            raise
        raise ConversionError(f"Conversion failed: {error}") from error

    logger.info("Converted dataset written to %s", output_path)
    return manifest


def validate_dataset(dataset: os.PathLike[str] | str) -> Dict[str, Any]:
    """Validate a converted dataset independently of its source project.

    Args:
        dataset: Converted dataset directory containing ``manifest.json``.

    Returns:
        A JSON-serializable validation summary.

    Raises:
        ConversionError: If any output is missing, malformed, or inconsistent.
    """
    dataset_path = Path(dataset).expanduser().resolve()
    manifest_path = dataset_path / "manifest.json"
    manifest = _read_json_object(manifest_path, "manifest")
    sample_records = manifest.get("samples")
    summary = manifest.get("summary")
    if not isinstance(sample_records, list) or not isinstance(summary, dict):
        raise ConversionError("Manifest must contain samples and summary")

    expected_instances = _require_int(summary, "instances", "manifest summary")
    expected_images = _require_int(summary, "images", "manifest summary")
    if len(sample_records) != expected_images:
        raise ConversionError("Manifest sample count does not match its image summary")

    sample_by_name = {}
    expected_instance_counts = {}
    negative_names = set()
    for record in sample_records:
        if not isinstance(record, dict):
            raise ConversionError("Every manifest sample must be an object")
        file_name = record.get("file_name")
        if not isinstance(file_name, str) or not file_name:
            raise ConversionError("Manifest sample has an invalid file_name")
        if file_name in sample_by_name:
            raise ConversionError(f"Duplicate manifest sample name: {file_name}")
        instance_count = _require_int(record, "instances", f"manifest sample {file_name}")
        if instance_count < 0:
            raise ConversionError(f"Negative instance count in manifest: {file_name}")
        status = record.get("status")
        if status not in {"positive", "negative"}:
            raise ConversionError(f"Invalid manifest sample status: {file_name}")
        if status == "negative":
            if instance_count != 0:
                raise ConversionError(f"Negative manifest sample has instances: {file_name}")
            negative_names.add(file_name)
        elif instance_count == 0:
            raise ConversionError(f"Positive manifest sample has no instances: {file_name}")
        sample_by_name[file_name] = record
        expected_instance_counts[file_name] = instance_count

    expected_names = set(sample_by_name)
    if sum(expected_instance_counts.values()) != expected_instances:
        raise ConversionError("Per-image instance counts do not match the manifest summary")

    _validate_classes_files(dataset_path)
    _validate_output_images(dataset_path, sample_by_name)

    coco_counts = _validate_coco(
        dataset_path,
        sample_by_name,
        expected_images,
        expected_instances
    )
    yolo_seg_instances = _validate_yolo_labels(
        dataset_path / "yolo_seg" / "labels",
        expected_instance_counts,
        coordinate_count = None
    )
    yolo_det_instances = _validate_yolo_labels(
        dataset_path / "yolo_det" / "labels",
        expected_instance_counts,
        coordinate_count = 4
    )
    if yolo_seg_instances != expected_instances:
        raise ConversionError("YOLO segmentation instance count is incorrect")
    if yolo_det_instances != expected_instances:
        raise ConversionError("YOLO detection instance count is incorrect")

    semantic_masks = _validate_semantic_masks(
        dataset_path,
        sample_records,
        negative_names
    )
    result = {
        "valid": True,
        "images": expected_images,
        "instances": expected_instances,
        "negative_images": len(negative_names),
        "semantic_masks": semantic_masks,
        "coco_images": coco_counts[0],
        "coco_annotations": coco_counts[1],
        "yolo_seg_instances": yolo_seg_instances,
        "yolo_det_instances": yolo_det_instances,
    }
    logger.info(
        "Validated %d images and %d instances in %s",
        expected_images,
        expected_instances,
        dataset_path
    )
    return result


def _inspect_source(
    source: Path,
    ambiguous_policy: str
) -> Tuple[List[_Sample], Dict[str, Any]]:
    """Inspect and normalize every image declared by the VisionTrain index.

    Args:
        source: Resolved source project directory.
        ambiguous_policy: Requested handling for unlabeled background-marked images.

    Returns:
        Internal samples and a JSON-serializable audit report.

    Raises:
        ConversionError: If source metadata or annotations are invalid.
    """
    if not source.is_dir():
        raise ConversionError(f"Source directory does not exist: {source}")

    dataset_path = _find_dataset_index(source)
    dataset = _read_json_object(dataset_path, "dataset index")
    images = dataset.get("images")
    categories = dataset.get("categories")
    if not isinstance(images, list) or not isinstance(categories, list):
        raise ConversionError("dataset.json must contain images and categories lists")

    foreground_category_id = _find_foreground_category(categories)
    label_colors = _read_label_colors(source / "label_color.txt")
    mark_entries = _read_mark_entries(source / "mark.txt")
    background_names = _read_background_names(
        dataset_path.parent / "LabelFiltering.json"
    )
    samples: List[_Sample] = []
    seen_ids = set()
    seen_names = set()
    seen_stems = set()

    for image_record in tqdm(images, desc = "Auditing VisionTrain images", unit = "image"):
        sample = _inspect_image_record(
            source,
            dataset_path.parent,
            image_record,
            foreground_category_id,
            mark_entries,
            background_names,
            ambiguous_policy
        )
        stem = Path(sample.file_name).stem
        if sample.image_id in seen_ids:
            raise ConversionError(f"Duplicate image id: {sample.image_id}")
        if sample.file_name in seen_names:
            raise ConversionError(f"Duplicate image file name: {sample.file_name}")
        if stem in seen_stems:
            raise ConversionError(f"Duplicate image stem would overwrite labels: {stem}")
        seen_ids.add(sample.image_id)
        seen_names.add(sample.file_name)
        seen_stems.add(stem)
        samples.append(sample)

    registered_names = {sample.file_name for sample in samples}
    ignored_names = _find_ignored_images(source, registered_names)
    included = [sample for sample in samples if sample.status in {"positive", "negative"}]
    excluded = [sample for sample in samples if sample.status == "excluded"]
    positive = [sample for sample in included if sample.status == "positive"]
    negative = [sample for sample in included if sample.status == "negative"]
    ious = [
        sample.polygon_mask_iou
        for sample in positive
        if sample.polygon_mask_iou is not None
    ]
    warnings = []
    errors = []
    for sample in positive:
        iou = sample.polygon_mask_iou
        if iou is not None and iou < 0.5:
            errors.append(
                f"{sample.file_name}: polygon/mask IoU {iou:.6f} is below 0.5"
            )
        elif iou is not None and iou < 0.75:
            warnings.append(
                f"{sample.file_name}: polygon/mask IoU {iou:.6f} is below 0.75"
            )

    report = {
        "source": str(source),
        "dataset_index": str(dataset_path),
        "class_mapping": {
            "source_category_id": foreground_category_id,
            "name": FOREGROUND_NAME,
            "coco_category_id": 1,
            "yolo_class_id": 0,
            "semantic_background_value": 0,
            "semantic_foreground_value": 1,
            "source_mask_mapping": {
                "1": 1,
                "255": 0,
            },
            "label_color": label_colors,
        },
        "summary": {
            "indexed_images": len(samples),
            "included_images": len(included),
            "positive_images": len(positive),
            "negative_images": len(negative),
            "excluded_images": len(excluded),
            "ignored_images": len(ignored_names),
            "instances": sum(len(sample.annotations) for sample in included),
            "minimum_polygon_mask_iou": min(ious) if ious else None,
        },
        "samples": [_sample_audit_record(sample) for sample in samples],
        "excluded": [_sample_audit_record(sample) for sample in excluded],
        "ignored": ignored_names,
        "warnings": warnings,
        "errors": errors,
    }
    return samples, report


def _inspect_image_record(
    source: Path,
    annotation_directory: Path,
    image_record: Any,
    foreground_category_id: int,
    mark_entries: Dict[str, str],
    background_names: set[str],
    ambiguous_policy: str
) -> _Sample:
    """Inspect one dataset.json image record and its related source files.

    Args:
        source: Root directory containing source images and masks.
        annotation_directory: Directory containing per-image JSON annotations.
        image_record: Raw image dictionary from dataset.json.
        foreground_category_id: VisionTrain category id for the foreground class.
        mark_entries: Mapping from image names to mask names or background markers.
        background_names: Image names explicitly listed as background samples.
        ambiguous_policy: Requested handling for unlabeled background-marked images.

    Returns:
        A validated internal sample.

    Raises:
        ConversionError: If image metadata, annotations, or masks are invalid.
    """
    if not isinstance(image_record, dict):
        raise ConversionError("Every dataset image entry must be an object")

    image_id = _require_int(image_record, "id", "dataset image")
    width = _require_int(image_record, "width", f"image {image_id}")
    height = _require_int(image_record, "height", f"image {image_id}")
    file_name_value = image_record.get("file_name")
    labeled_value = image_record.get("labeled")
    if not isinstance(file_name_value, str) or not file_name_value:
        raise ConversionError(f"Image {image_id} has an invalid file_name")
    if Path(file_name_value).name != file_name_value:
        raise ConversionError(f"Nested or unsafe image path is not supported: {file_name_value}")
    if not isinstance(labeled_value, bool):
        raise ConversionError(f"Image {file_name_value} has a non-boolean labeled value")

    image_path = source / file_name_value
    if not image_path.is_file():
        raise ConversionError(f"Indexed image is missing: {image_path}")
    try:
        with Image.open(image_path) as image:
            actual_width, actual_height = image.size
            image.verify()
    except Exception as error:
        raise ConversionError(f"Cannot read image {file_name_value}: {error}") from error
    if (actual_width, actual_height) != (width, height):
        raise ConversionError(
            f"Image size mismatch for {file_name_value}: index is {width}x{height}, "
            f"file is {actual_width}x{actual_height}"
        )

    annotation_json_path = annotation_directory / f"{Path(file_name_value).stem}.json"
    annotation_xml_path = source / f"{Path(file_name_value).stem}.xml"
    json_annotations = None
    xml_annotations = None
    if annotation_json_path.is_file():
        json_annotations = _read_json_annotations(
            annotation_json_path,
            image_id,
            file_name_value,
            width,
            height,
            foreground_category_id
        )
    if annotation_xml_path.is_file():
        xml_annotations = _read_xml_annotations(
            annotation_xml_path,
            file_name_value,
            width,
            height
        )

    xml_cross_checked = json_annotations is not None and xml_annotations is not None
    if xml_cross_checked:
        _cross_check_annotations(
            json_annotations,
            xml_annotations,
            file_name_value
        )
    if json_annotations is not None:
        annotations = json_annotations
        annotation_source = "json"
    elif xml_annotations is not None:
        annotations = xml_annotations
        annotation_source = "xml"
    else:
        annotations = []
        annotation_source = "none"

    background_marked = mark_entries.get(file_name_value, "").strip().casefold() == "good"
    explicit_background = file_name_value in background_names
    explicit_empty = annotation_source != "none" and not annotations
    if annotations:
        if not labeled_value:
            raise ConversionError(
                f"Unlabeled image unexpectedly contains annotations: {file_name_value}"
            )
        status = "positive"
        decision_reason = "nonempty_foreground_annotation"
    elif labeled_value and explicit_background and explicit_empty:
        status = "negative"
        decision_reason = "labeled_empty_annotation_with_explicit_background"
    elif not labeled_value and (background_marked or explicit_background) and not annotations:
        if ambiguous_policy == "error":
            raise ConversionError(
                f"Ambiguous unlabeled image requires a policy decision: {file_name_value}"
            )
        status = "negative" if ambiguous_policy == "negative" else "excluded"
        evidence = []
        if background_marked:
            evidence.append("mark.txt=good")
        if explicit_background:
            evidence.append("LabelFiltering.json=background")
        decision_reason = (
            f"unlabeled_empty_sample_with_{'_and_'.join(evidence)}; "
            f"ambiguous_policy={ambiguous_policy}"
        )
    else:
        raise ConversionError(
            f"Empty image is not an explicit labeled background sample: {file_name_value}"
        )

    coordinate_bounds = _coordinate_bounds(annotations)
    sample = _Sample(
        image_id = image_id,
        file_name = file_name_value,
        width = width,
        height = height,
        labeled = labeled_value,
        image_path = image_path,
        status = status,
        decision_reason = decision_reason,
        annotation_source = annotation_source,
        annotations = annotations,
        xml_cross_checked = xml_cross_checked,
        coordinate_bounds = coordinate_bounds,
        image_sha256 = _sha256(image_path)
    )
    if status == "positive":
        _inspect_source_mask(
            sample,
            source,
            mark_entries.get(file_name_value)
        )
    return sample


def _find_dataset_index(source: Path) -> Path:
    """Locate the single dataset.json index below the source root.

    Args:
        source: VisionTrain source directory.

    Returns:
        Path to the unique dataset.json file.

    Raises:
        ConversionError: If zero or multiple index files are found.
    """
    candidates = sorted(source.rglob("dataset.json"))
    if len(candidates) != 1:
        raise ConversionError(
            f"Expected exactly one dataset.json below {source}, found {len(candidates)}"
        )
    return candidates[0]


def _find_foreground_category(categories: List[Any]) -> int:
    """Resolve the VisionTrain category id for the foreground class.

    Args:
        categories: Raw category objects from dataset.json.

    Returns:
        Source category id corresponding to ``划伤``.

    Raises:
        ConversionError: If the class is absent, duplicated, or malformed.
    """
    matches = []
    for category in categories:
        if not isinstance(category, dict):
            raise ConversionError("Every category must be an object")
        if category.get("name") == FOREGROUND_NAME:
            matches.append(_require_int(category, "id", "foreground category"))
    if len(matches) != 1:
        raise ConversionError(
            f"Expected one {FOREGROUND_NAME} category, found {len(matches)}"
        )
    return matches[0]


def _read_mark_entries(path: Path) -> Dict[str, str]:
    """Read VisionTrain image-to-mask/background records.

    Args:
        path: Path to ``mark.txt``.

    Returns:
        Mapping from image file name to its mark value.

    Raises:
        ConversionError: If the file is missing or has duplicate records.
    """
    if not path.is_file():
        raise ConversionError(f"Required mark.txt is missing: {path}")
    entries = {}
    try:
        lines = path.read_text(encoding = "utf-8-sig").splitlines()
    except UnicodeError as error:
        raise ConversionError(f"Cannot decode {path}: {error}") from error
    for line_number, raw_line in enumerate(lines, start = 1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(maxsplit = 1)
        if len(parts) != 2:
            raise ConversionError(f"Malformed mark.txt line {line_number}: {raw_line}")
        image_name, mark_value = parts
        if image_name in entries:
            raise ConversionError(f"Duplicate mark.txt entry: {image_name}")
        entries[image_name] = mark_value
    return entries


def _read_label_colors(path: Path) -> Dict[str, str]:
    """Read and validate the VisionTrain mask value-to-class mapping.

    Args:
        path: Path to ``label_color.txt``.

    Returns:
        Mapping from source mask values to class names.

    Raises:
        ConversionError: If the mapping is missing, malformed, or unsupported.
    """
    if not path.is_file():
        raise ConversionError(f"Required label_color.txt is missing: {path}")
    mapping = {}
    try:
        lines = path.read_text(encoding = "utf-8-sig").splitlines()
    except UnicodeError as error:
        raise ConversionError(f"Cannot decode {path}: {error}") from error
    for line_number, raw_line in enumerate(lines, start = 1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(maxsplit = 1)
        if len(parts) != 2:
            raise ConversionError(
                f"Malformed label_color.txt line {line_number}: {raw_line}"
            )
        raw_value, class_name = parts
        try:
            source_value = int(raw_value)
        except ValueError as error:
            raise ConversionError(
                f"Invalid mask value on label_color.txt line {line_number}"
            ) from error
        key = str(source_value)
        if key in mapping:
            raise ConversionError(f"Duplicate mask value in label_color.txt: {key}")
        mapping[key] = class_name
    if mapping != {"1": FOREGROUND_NAME}:
        raise ConversionError(
            f"Unsupported label_color.txt mapping for this single-class pipeline: {mapping}"
        )
    return mapping


def _read_background_names(path: Path) -> set[str]:
    """Read explicit background sample names from LabelFiltering.json.

    Args:
        path: Path to the VisionTrain label filtering metadata.

    Returns:
        Unique image names explicitly assigned to the background group.

    Raises:
        ConversionError: If the metadata is missing or malformed.
    """
    payload = _read_json_object(path, "label filtering metadata")
    background = payload.get("background")
    if not isinstance(background, list) or not all(
        isinstance(value, str) and value
        for value in background
    ):
        raise ConversionError(
            f"LabelFiltering.json must contain a background string list: {path}"
        )
    if len(set(background)) != len(background):
        raise ConversionError(f"Duplicate background sample in {path}")
    return set(background)


def _read_json_annotations(
    path: Path,
    image_id: int,
    file_name: str,
    width: int,
    height: int,
    foreground_category_id: int
) -> List[_Annotation]:
    """Read and validate a per-image JSON polygon annotation file.

    Args:
        path: Per-image JSON annotation path.
        image_id: Expected source image id.
        file_name: Expected source image name.
        width: Source image width in pixels.
        height: Source image height in pixels.
        foreground_category_id: Expected VisionTrain foreground category id.

    Returns:
        Validated foreground polygons.

    Raises:
        ConversionError: If the JSON annotations are invalid or inconsistent.
    """
    payload = _read_json(path, "per-image annotations")
    if not isinstance(payload, list):
        raise ConversionError(f"Annotation file must contain a list: {path}")
    annotations = []
    seen_ids = set()
    for index, raw_annotation in enumerate(payload, start = 1):
        if not isinstance(raw_annotation, dict):
            raise ConversionError(f"Annotation {index} in {path} must be an object")
        annotation_id = _require_int(raw_annotation, "id", f"annotation in {path}")
        if annotation_id in seen_ids:
            raise ConversionError(f"Duplicate annotation id {annotation_id} in {path}")
        seen_ids.add(annotation_id)
        if _require_int(raw_annotation, "image_id", f"annotation {annotation_id}") != image_id:
            raise ConversionError(f"Annotation image id mismatch in {path}")
        if raw_annotation.get("image_name") not in (None, file_name):
            raise ConversionError(f"Annotation image name mismatch in {path}")
        if raw_annotation.get("labelname") not in (None, FOREGROUND_NAME):
            raise ConversionError(f"Unknown annotation label in {path}")
        category_id = _require_int(
            raw_annotation,
            "category_id",
            f"annotation {annotation_id}"
        )
        if category_id != foreground_category_id:
            raise ConversionError(f"Unknown annotation category in {path}")
        segmentation = raw_annotation.get("segmentation")
        if not isinstance(segmentation, list) or len(segmentation) != 1:
            raise ConversionError(
                f"Annotation {annotation_id} in {path} must contain one polygon"
            )
        polygon = _validate_polygon(
            segmentation[0],
            width,
            height,
            f"annotation {annotation_id} in {path}"
        )
        annotations.append(_Annotation(polygon = polygon))
    return annotations


def _read_xml_annotations(
    path: Path,
    file_name: str,
    width: int,
    height: int
) -> List[_Annotation]:
    """Read VisionTrain XML polygons as a fallback or cross-check source.

    Args:
        path: Per-image VisionTrain XML annotation path.
        file_name: Source image name used in error messages.
        width: Source image width in pixels.
        height: Source image height in pixels.

    Returns:
        Validated foreground polygons found in XML order.

    Raises:
        ConversionError: If XML parsing, labels, or coordinates are invalid.
    """
    if path.stat().st_size == 0:
        return []
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as error:
        raise ConversionError(f"Cannot parse XML {path}: {error}") from error
    annotations = []
    for item in root.iter():
        if not item.tag.endswith("FlawPolygonRoiParameter"):
            continue
        label_element = next(
            (child for child in item.iter() if child.tag.endswith("flags")),
            None
        )
        label = label_element.text.strip() if label_element is not None and label_element.text else ""
        if label != FOREGROUND_NAME:
            raise ConversionError(f"Unknown XML annotation label {label!r} in {path}")
        polygon = []
        for point in item.iter():
            if not point.tag.endswith("PolygonPoint"):
                continue
            x_element = next(
                (child for child in point if child.tag.endswith("x")),
                None
            )
            y_element = next(
                (child for child in point if child.tag.endswith("y")),
                None
            )
            if x_element is None or y_element is None:
                raise ConversionError(f"Incomplete XML point in {path}")
            try:
                polygon.extend([float(x_element.text), float(y_element.text)])
            except (TypeError, ValueError) as error:
                raise ConversionError(f"Invalid XML point in {path}") from error
        validated = _validate_polygon(
            polygon,
            width,
            height,
            f"XML polygon in {file_name}"
        )
        annotations.append(_Annotation(polygon = validated))
    return annotations


def _validate_polygon(
    raw_polygon: Any,
    width: int,
    height: int,
    context: str
) -> List[float]:
    """Validate one flat polygon coordinate sequence.

    Args:
        raw_polygon: Candidate flat ``x, y`` coordinate sequence.
        width: Image width in pixels.
        height: Image height in pixels.
        context: Human-readable location for errors.

    Returns:
        Polygon converted to finite floats.

    Raises:
        ConversionError: If the polygon is malformed or outside the image.
    """
    if not isinstance(raw_polygon, (list, tuple)):
        raise ConversionError(f"Polygon is not a coordinate list: {context}")
    if len(raw_polygon) < 6 or len(raw_polygon) % 2:
        raise ConversionError(f"Polygon must contain at least three points: {context}")
    try:
        polygon = [float(value) for value in raw_polygon]
    except (TypeError, ValueError) as error:
        raise ConversionError(f"Polygon contains a non-numeric value: {context}") from error
    if not all(math.isfinite(value) for value in polygon):
        raise ConversionError(f"Polygon contains a non-finite value: {context}")
    x_coordinates = polygon[0::2]
    y_coordinates = polygon[1::2]
    if min(x_coordinates) < 0 or max(x_coordinates) > width:
        raise ConversionError(f"Polygon x coordinate is outside the image: {context}")
    if min(y_coordinates) < 0 or max(y_coordinates) > height:
        raise ConversionError(f"Polygon y coordinate is outside the image: {context}")
    if len(set(zip(x_coordinates, y_coordinates))) < 3:
        raise ConversionError(f"Polygon has fewer than three distinct points: {context}")
    doubled_area = abs(
        sum(
            x_coordinates[index] * y_coordinates[(index + 1) % len(y_coordinates)]
            - x_coordinates[(index + 1) % len(x_coordinates)] * y_coordinates[index]
            for index in range(len(x_coordinates))
        )
    )
    if doubled_area <= 1e-12:
        raise ConversionError(f"Polygon has zero area: {context}")
    if _polygon_self_intersects(list(zip(x_coordinates, y_coordinates))):
        raise ConversionError(f"Polygon is self-intersecting: {context}")
    return polygon


def _polygon_self_intersects(points: List[Tuple[float, float]]) -> bool:
    """Check whether non-adjacent polygon edges intersect.

    Args:
        points: Polygon vertices in source order.

    Returns:
        ``True`` when the polygon is self-intersecting or has a zero-length edge.
    """
    if points[0] == points[-1]:
        points = points[:-1]
    edge_count = len(points)
    for first_index in range(edge_count):
        first_start = points[first_index]
        first_end = points[(first_index + 1) % edge_count]
        if first_start == first_end:
            return True
        for second_index in range(first_index + 1, edge_count):
            if (
                second_index == first_index
                or second_index == (first_index + 1) % edge_count
                or first_index == (second_index + 1) % edge_count
            ):
                continue
            second_start = points[second_index]
            second_end = points[(second_index + 1) % edge_count]
            if _segments_intersect(
                first_start,
                first_end,
                second_start,
                second_end
            ):
                return True
    return False


def _segments_intersect(
    first_start: Tuple[float, float],
    first_end: Tuple[float, float],
    second_start: Tuple[float, float],
    second_end: Tuple[float, float]
) -> bool:
    """Check two closed line segments for intersection.

    Args:
        first_start: First segment start point.
        first_end: First segment end point.
        second_start: Second segment start point.
        second_end: Second segment end point.

    Returns:
        ``True`` when the segments cross, overlap, or touch.
    """
    def cross(
        start: Tuple[float, float],
        end: Tuple[float, float],
        point: Tuple[float, float]
    ) -> float:
        """Calculate the signed cross product for three points.

        Args:
            start: Directed segment start point.
            end: Directed segment end point.
            point: Point tested against the directed segment.

        Returns:
            Signed two-dimensional cross product.
        """
        return (
            (end[0] - start[0]) * (point[1] - start[1])
            - (end[1] - start[1]) * (point[0] - start[0])
        )

    def on_segment(
        start: Tuple[float, float],
        end: Tuple[float, float],
        point: Tuple[float, float]
    ) -> bool:
        """Check whether a collinear point lies on a closed segment.

        Args:
            start: Segment start point.
            end: Segment end point.
            point: Collinear point to test.

        Returns:
            ``True`` when the point lies within both coordinate ranges.
        """
        tolerance = 1e-12
        return (
            min(start[0], end[0]) - tolerance
            <= point[0]
            <= max(start[0], end[0]) + tolerance
            and min(start[1], end[1]) - tolerance
            <= point[1]
            <= max(start[1], end[1]) + tolerance
        )

    tolerance = 1e-12
    first_cross = cross(first_start, first_end, second_start)
    second_cross = cross(first_start, first_end, second_end)
    third_cross = cross(second_start, second_end, first_start)
    fourth_cross = cross(second_start, second_end, first_end)
    if (
        first_cross * second_cross < -tolerance
        and third_cross * fourth_cross < -tolerance
    ):
        return True
    collinear_cases = [
        (
            first_cross,
            first_start,
            first_end,
            second_start
        ),
        (
            second_cross,
            first_start,
            first_end,
            second_end
        ),
        (
            third_cross,
            second_start,
            second_end,
            first_start
        ),
        (
            fourth_cross,
            second_start,
            second_end,
            first_end
        ),
    ]
    return any(
        abs(value) <= tolerance and on_segment(start, end, point)
        for value, start, end, point in collinear_cases
    )


def _cross_check_annotations(
    json_annotations: Sequence[_Annotation],
    xml_annotations: Sequence[_Annotation],
    file_name: str
) -> None:
    """Compare JSON and XML polygons using the required coordinate tolerance.

    Args:
        json_annotations: Primary annotations parsed from JSON.
        xml_annotations: Secondary annotations parsed from XML.
        file_name: Image name used in error messages.

    Raises:
        ConversionError: If counts, point counts, or coordinates disagree.
    """
    if len(json_annotations) != len(xml_annotations):
        raise ConversionError(f"JSON/XML annotation count mismatch for {file_name}")
    for index, (json_annotation, xml_annotation) in enumerate(
        zip(json_annotations, xml_annotations),
        start = 1
    ):
        if len(json_annotation.polygon) != len(xml_annotation.polygon):
            raise ConversionError(
                f"JSON/XML polygon point count mismatch for {file_name} instance {index}"
            )
        if any(
            abs(json_value - xml_value) > 1e-3
            for json_value, xml_value in zip(
                json_annotation.polygon,
                xml_annotation.polygon
            )
        ):
            raise ConversionError(
                f"JSON/XML polygon coordinate mismatch for {file_name} instance {index}"
            )


def _inspect_source_mask(
    sample: _Sample,
    source: Path,
    mark_value: Optional[str]
) -> None:
    """Validate a positive sample mask and calculate polygon/mask IoU.

    Args:
        sample: Positive sample whose mask metadata will be updated.
        source: Source directory containing ``*_t.bmp`` masks.
        mark_value: Mask file name declared for this image in ``mark.txt``.

    Raises:
        ConversionError: If an existing mask has invalid dimensions or values.
    """
    if mark_value and mark_value.strip().casefold() != "good":
        mask_name = mark_value.strip()
        if Path(mask_name).name != mask_name:
            raise ConversionError(f"Unsafe source mask path in mark.txt: {mask_name}")
        mask_path = source / mask_name
        if not mask_path.is_file():
            raise ConversionError(f"Source mask declared in mark.txt is missing: {mask_path}")
    else:
        mask_path = source / f"{Path(sample.file_name).stem}_t.bmp"
    if not mask_path.is_file():
        return
    source_mask, values = _read_and_normalize_mask(
        mask_path,
        sample.width,
        sample.height
    )
    polygon_mask = _rasterize_annotations(
        sample.annotations,
        sample.width,
        sample.height
    )
    union = np.logical_or(source_mask, polygon_mask).sum()
    intersection = np.logical_and(source_mask, polygon_mask).sum()
    sample.mask_path = mask_path
    sample.mask_values = values
    sample.mask_sha256 = _sha256(mask_path)
    sample.polygon_mask_iou = float(intersection / union) if union else 1.0


def _read_and_normalize_mask(
    path: Path,
    width: int,
    height: int
) -> Tuple[np.ndarray, List[int]]:
    """Read a VisionTrain mask and map source values to binary values.

    Args:
        path: Source mask path.
        width: Expected mask width.
        height: Expected mask height.

    Returns:
        Binary uint8 mask and sorted source pixel values.

    Raises:
        ConversionError: If dimensions, channels, or pixel values are invalid.
    """
    try:
        with Image.open(path) as image:
            array = np.asarray(image)
    except Exception as error:
        raise ConversionError(f"Cannot read source mask {path}: {error}") from error
    if array.ndim != 2:
        raise ConversionError(f"Source mask must be single-channel: {path}")
    if array.shape != (height, width):
        raise ConversionError(
            f"Source mask size mismatch for {path.name}: expected {width}x{height}"
        )
    values = [int(value) for value in np.unique(array)]
    if not set(values).issubset({1, 255}):
        raise ConversionError(
            f"Source mask has unsupported pixel values {values}: {path}"
        )
    normalized = np.zeros((height, width), dtype = np.uint8)
    normalized[array == 1] = 1
    return normalized, values


def _rasterize_annotations(
    annotations: Sequence[_Annotation],
    width: int,
    height: int
) -> np.ndarray:
    """Rasterize polygons into a binary uint8 semantic mask.

    Args:
        annotations: Foreground polygons to draw.
        width: Output mask width.
        height: Output mask height.

    Returns:
        Binary uint8 NumPy array.
    """
    image = Image.new("L", (width, height), color = 0)
    drawer = ImageDraw.Draw(image)
    for annotation in annotations:
        points = list(zip(annotation.polygon[0::2], annotation.polygon[1::2]))
        drawer.polygon(points, fill = 1)
    return np.asarray(image, dtype = np.uint8)


def _coordinate_bounds(annotations: Sequence[_Annotation]) -> Optional[Dict[str, float]]:
    """Calculate aggregate coordinate bounds for audit output.

    Args:
        annotations: Foreground polygons from one sample.

    Returns:
        Coordinate bounds, or ``None`` when the sample has no polygons.
    """
    if not annotations:
        return None
    x_coordinates = []
    y_coordinates = []
    for annotation in annotations:
        x_coordinates.extend(annotation.polygon[0::2])
        y_coordinates.extend(annotation.polygon[1::2])
    return {
        "min_x": min(x_coordinates),
        "min_y": min(y_coordinates),
        "max_x": max(x_coordinates),
        "max_y": max(y_coordinates),
    }


def _find_ignored_images(source: Path, registered_names: set[str]) -> List[str]:
    """Find top-level source images that are absent from dataset.json.

    Args:
        source: Source project directory.
        registered_names: Image names declared by dataset.json.

    Returns:
        Sorted unregistered image names, excluding ``*_t.bmp`` masks.
    """
    ignored = []
    for path in source.iterdir():
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if path.name.lower().endswith("_t.bmp"):
            continue
        if path.name not in registered_names:
            ignored.append(path.name)
    return sorted(ignored)


def _sample_audit_record(sample: _Sample) -> Dict[str, Any]:
    """Serialize internal sample details for the audit report.

    Args:
        sample: Inspected source sample.

    Returns:
        JSON-serializable sample audit dictionary.
    """
    return {
        "id": sample.image_id,
        "file_name": sample.file_name,
        "width": sample.width,
        "height": sample.height,
        "labeled": sample.labeled,
        "status": sample.status,
        "decision_reason": sample.decision_reason,
        "annotation_source": sample.annotation_source,
        "annotation_count": len(sample.annotations),
        "xml_cross_checked": sample.xml_cross_checked,
        "source_mask": str(sample.mask_path) if sample.mask_path else None,
        "mask_values": sample.mask_values,
        "mask_sha256": sample.mask_sha256 or None,
        "polygon_mask_iou": sample.polygon_mask_iou,
        "coordinate_bounds": sample.coordinate_bounds,
        "image_sha256": sample.image_sha256,
    }


def _create_output_layout(root: Path) -> None:
    """Create the fixed output directory structure below a staging root.

    Args:
        root: Existing staging directory.
    """
    directories = [
        root / "coco" / "images",
        root / "coco" / "annotations",
        root / "yolo_seg" / "images",
        root / "yolo_seg" / "labels",
        root / "yolo_det" / "images",
        root / "yolo_det" / "labels",
        root / "semantic" / "images",
        root / "semantic" / "masks",
    ]
    for directory in directories:
        directory.mkdir(parents = True, exist_ok = False)
    for format_name in ("yolo_seg", "yolo_det", "semantic"):
        (root / format_name / "classes.txt").write_text(
            f"{FOREGROUND_NAME}\n",
            encoding = "utf-8"
        )


def _write_dataset(
    source: Path,
    root: Path,
    included: Sequence[_Sample],
    all_samples: Sequence[_Sample],
    audit_report: Dict[str, Any]
) -> Dict[str, Any]:
    """Write all target formats to an initialized staging directory.

    Args:
        source: Original source project directory.
        root: Initialized output staging directory.
        included: Positive and negative samples selected for export.
        all_samples: Every indexed sample, including exclusions.
        audit_report: Audit result to summarize in the manifest.

    Returns:
        JSON-serializable output manifest.
    """
    sorted_samples = sorted(included, key = lambda sample: sample.image_id)
    coco_images = []
    coco_annotations = []
    manifest_samples = []
    next_annotation_id = 1

    for sample in tqdm(sorted_samples, desc = "Writing converted images", unit = "image"):
        primary_image = root / "coco" / "images" / sample.file_name
        shutil.copy2(sample.image_path, primary_image)
        for format_name in ("yolo_seg", "yolo_det", "semantic"):
            _link_or_copy(
                primary_image,
                root / format_name / "images" / sample.file_name
            )

        coco_images.append(
            {
                "id": sample.image_id,
                "file_name": sample.file_name,
                "width": sample.width,
                "height": sample.height,
            }
        )
        segmentation_lines = []
        detection_lines = []
        for annotation in sample.annotations:
            bbox, area = _coco_geometry(
                annotation.polygon,
                sample.width,
                sample.height
            )
            coco_annotations.append(
                {
                    "id": next_annotation_id,
                    "image_id": sample.image_id,
                    "category_id": 1,
                    "segmentation": [annotation.polygon],
                    "area": area,
                    "bbox": bbox,
                    "iscrowd": 0,
                }
            )
            next_annotation_id += 1
            normalized_polygon = []
            for index, value in enumerate(annotation.polygon):
                divisor = sample.width if index % 2 == 0 else sample.height
                normalized_polygon.append(value / divisor)
            segmentation_lines.append(
                "0 " + " ".join(f"{value:.8f}" for value in normalized_polygon)
            )
            (
                x,
                y,
                box_width,
                box_height
            ) = bbox
            detection_values = [
                (x + box_width / 2.0) / sample.width,
                (y + box_height / 2.0) / sample.height,
                box_width / sample.width,
                box_height / sample.height,
            ]
            detection_lines.append(
                "0 " + " ".join(f"{value:.8f}" for value in detection_values)
            )

        label_name = f"{Path(sample.file_name).stem}.txt"
        _write_label_file(root / "yolo_seg" / "labels" / label_name, segmentation_lines)
        _write_label_file(root / "yolo_det" / "labels" / label_name, detection_lines)
        mask_name = f"{Path(sample.file_name).stem}.png"
        mask_source = "generated_zero"
        if sample.status == "positive" and sample.mask_path is not None:
            if _sha256(sample.mask_path) != sample.mask_sha256:
                raise ConversionError(
                    f"Source mask changed during conversion: {sample.mask_path}"
                )
            semantic_mask, _ = _read_and_normalize_mask(
                sample.mask_path,
                sample.width,
                sample.height
            )
            mask_source = "source_mask"
        elif sample.status == "positive":
            semantic_mask = _rasterize_annotations(
                sample.annotations,
                sample.width,
                sample.height
            )
            mask_source = "rasterized_polygon"
        else:
            semantic_mask = np.zeros(
                (sample.height, sample.width),
                dtype = np.uint8
            )
        Image.fromarray(semantic_mask, mode = "L").save(
            root / "semantic" / "masks" / mask_name,
            format = "PNG"
        )
        manifest_samples.append(
            {
                "id": sample.image_id,
                "file_name": sample.file_name,
                "width": sample.width,
                "height": sample.height,
                "status": sample.status,
                "decision_reason": sample.decision_reason,
                "instances": len(sample.annotations),
                "annotation_source": sample.annotation_source,
                "semantic_mask_source": mask_source,
                "image_sha256": sample.image_sha256,
                "source_mask_sha256": sample.mask_sha256 or None,
            }
        )

    coco_document = {
        "info": {
            "description": "VisionTrain converted scratch dataset",
            "version": "1.0",
        },
        "licenses": [],
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": [{"id": 1, "name": FOREGROUND_NAME}],
    }
    _write_json(root / "coco" / "annotations" / "instances.json", coco_document)
    excluded_records = [
        _sample_audit_record(sample)
        for sample in all_samples
        if sample.status == "excluded"
    ]
    return {
        "format_version": 1,
        "source": str(source),
        "class_mapping": audit_report["class_mapping"],
        "summary": {
            "images": len(sorted_samples),
            "positive_images": sum(sample.status == "positive" for sample in sorted_samples),
            "negative_images": sum(sample.status == "negative" for sample in sorted_samples),
            "instances": len(coco_annotations),
            "excluded_images": len(excluded_records),
            "ignored_images": len(audit_report["ignored"]),
        },
        "samples": manifest_samples,
        "excluded": excluded_records,
        "ignored": audit_report["ignored"],
    }


def _coco_geometry(
    polygon: List[float],
    width: int,
    height: int
) -> Tuple[List[float], float]:
    """Calculate COCO bbox and area from a polygon through pycocotools.

    Args:
        polygon: Flat source polygon coordinates.
        width: Image width in pixels.
        height: Image height in pixels.

    Returns:
        COCO ``[x, y, width, height]`` bbox and pixel area.
    """
    encoded = mask_utils.frPyObjects([polygon], height, width)
    merged = mask_utils.merge(encoded)
    bbox_array = mask_utils.toBbox(merged)
    area_value = mask_utils.area(merged)
    bbox = [float(value) for value in bbox_array.tolist()]
    area = float(area_value.item() if hasattr(area_value, "item") else area_value)
    return bbox, area


def _link_or_copy(source: Path, destination: Path) -> None:
    """Create a hard link and fall back to a metadata-preserving copy.

    Args:
        source: Existing primary copied image.
        destination: Additional image path in another output format.
    """
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _write_label_file(path: Path, lines: Sequence[str]) -> None:
    """Write a YOLO label file, including a truly empty negative file.

    Args:
        path: Destination ``.txt`` path.
        lines: Fully formatted YOLO instance lines.
    """
    content = "\n".join(lines)
    if lines:
        content += "\n"
    path.write_text(content, encoding = "utf-8")


def _validate_classes_files(dataset: Path) -> None:
    """Validate all exported class-name files.

    Args:
        dataset: Converted dataset root.

    Raises:
        ConversionError: If a class file is absent or inconsistent.
    """
    for format_name in ("yolo_seg", "yolo_det", "semantic"):
        path = dataset / format_name / "classes.txt"
        if not path.is_file() or path.read_text(encoding = "utf-8") != f"{FOREGROUND_NAME}\n":
            raise ConversionError(f"Invalid classes file: {path}")


def _image_names(directory: Path) -> set[str]:
    """Collect supported image names from one output image directory.

    Args:
        directory: Output image directory.

    Returns:
        Set of image file names.

    Raises:
        ConversionError: If the expected directory is missing.
    """
    if not directory.is_dir():
        raise ConversionError(f"Missing image directory: {directory}")
    return {
        path.name
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }


def _validate_output_images(
    dataset: Path,
    sample_by_name: Dict[str, Dict[str, Any]]
) -> None:
    """Validate image sets, decodability, dimensions, and source digests.

    Args:
        dataset: Converted dataset root.
        sample_by_name: Manifest sample records keyed by image file name.

    Raises:
        ConversionError: If an output image is absent or differs from its source.
    """
    expected_names = set(sample_by_name)
    for format_name in (
        "coco",
        "yolo_seg",
        "yolo_det",
        "semantic"
    ):
        image_directory = dataset / format_name / "images"
        actual_names = _image_names(image_directory)
        if actual_names != expected_names:
            raise ConversionError(
                f"{format_name} image set does not match manifest samples"
            )
        for file_name, record in sample_by_name.items():
            image_path = image_directory / file_name
            width = _require_int(record, "width", f"manifest sample {file_name}")
            height = _require_int(record, "height", f"manifest sample {file_name}")
            expected_sha256 = record.get("image_sha256")
            if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
                raise ConversionError(
                    f"Manifest sample has an invalid image digest: {file_name}"
                )
            try:
                with Image.open(image_path) as image:
                    if image.size != (width, height):
                        raise ConversionError(
                            f"Output image size is invalid: {image_path}"
                        )
                    image.verify()
            except ConversionError:
                raise
            except Exception as error:
                raise ConversionError(
                    f"Cannot decode output image {image_path}: {error}"
                ) from error
            if _sha256(image_path) != expected_sha256:
                raise ConversionError(
                    f"Output image digest differs from the source: {image_path}"
                )


def _validate_coco(
    dataset: Path,
    sample_by_name: Dict[str, Dict[str, Any]],
    expected_images: int,
    expected_instances: int
) -> Tuple[int, int]:
    """Load and validate COCO output with the official pycocotools loader.

    Args:
        dataset: Converted dataset root.
        sample_by_name: Manifest sample records keyed by image file name.
        expected_images: Expected image record count.
        expected_instances: Expected annotation record count.

    Returns:
        Loaded COCO image and annotation counts.

    Raises:
        ConversionError: If COCO loading or consistency checks fail.
    """
    path = dataset / "coco" / "annotations" / "instances.json"
    if not path.is_file():
        raise ConversionError(f"Missing COCO annotations: {path}")
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            coco = COCO(str(path))
    except Exception as error:
        raise ConversionError(f"pycocotools cannot load {path}: {error}") from error
    image_records = list(coco.imgs.values())
    annotation_records = list(coco.anns.values())
    category_records = list(coco.cats.values())
    if len(image_records) != expected_images or len(annotation_records) != expected_instances:
        raise ConversionError("COCO counts do not match the manifest")
    expected_instance_counts = {
        file_name: int(record["instances"])
        for file_name, record in sample_by_name.items()
    }
    expected_names = set(expected_instance_counts)
    if {str(record.get("file_name")) for record in image_records} != expected_names:
        raise ConversionError("COCO image names do not match the manifest")
    if (
        len(category_records) != 1
        or category_records[0].get("id") != 1
        or category_records[0].get("name") != FOREGROUND_NAME
    ):
        raise ConversionError("COCO category mapping is invalid")
    image_ids = set(coco.imgs)
    expected_image_ids = {
        _require_int(record, "id", f"manifest sample {file_name}")
        for file_name, record in sample_by_name.items()
    }
    if len(expected_image_ids) != expected_images or image_ids != expected_image_ids:
        raise ConversionError("COCO image ids do not match the manifest")
    image_names_by_id = {
        image_id: str(record.get("file_name"))
        for image_id, record in coco.imgs.items()
    }
    for image_record in image_records:
        file_name = str(image_record.get("file_name"))
        manifest_record = sample_by_name[file_name]
        if (
            image_record.get("width") != manifest_record.get("width")
            or image_record.get("height") != manifest_record.get("height")
        ):
            raise ConversionError(f"COCO image dimensions are invalid: {file_name}")
    if set(coco.anns) != set(range(1, expected_instances + 1)):
        raise ConversionError("COCO annotation ids are not globally consecutive")
    actual_instance_counts = {name: 0 for name in expected_names}
    for annotation in annotation_records:
        if annotation.get("image_id") not in image_ids:
            raise ConversionError("COCO annotation references an unknown image")
        if annotation.get("category_id") != 1 or annotation.get("iscrowd") != 0:
            raise ConversionError("COCO annotation class or iscrowd is invalid")
        file_name = image_names_by_id[annotation["image_id"]]
        image_record = coco.imgs[annotation["image_id"]]
        segmentation = annotation.get("segmentation")
        if not isinstance(segmentation, list) or len(segmentation) != 1:
            raise ConversionError("COCO annotation must contain one polygon")
        polygon = _validate_polygon(
            segmentation[0],
            int(image_record["width"]),
            int(image_record["height"]),
            f"COCO annotation {annotation.get('id')}"
        )
        expected_bbox, expected_area = _coco_geometry(
            polygon,
            int(image_record["width"]),
            int(image_record["height"])
        )
        bbox = annotation.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ConversionError("COCO annotation bbox is invalid")
        try:
            bbox_values = [float(value) for value in bbox]
            area_value = float(annotation["area"])
        except (KeyError, TypeError, ValueError) as error:
            raise ConversionError("COCO annotation geometry is invalid") from error
        if area_value <= 0:
            raise ConversionError("COCO annotation has a non-positive area")
        if not np.allclose(
            bbox_values,
            expected_bbox,
            atol = 1e-6,
            rtol = 0.0
        ):
            raise ConversionError("COCO annotation bbox differs from its polygon")
        if not math.isclose(area_value, expected_area, abs_tol = 1e-6):
            raise ConversionError("COCO annotation area differs from its polygon")
        actual_instance_counts[file_name] += 1
    if actual_instance_counts != expected_instance_counts:
        raise ConversionError("COCO per-image counts do not match the manifest")
    return len(image_records), len(annotation_records)


def _validate_yolo_labels(
    label_directory: Path,
    expected_instance_counts: Dict[str, int],
    coordinate_count: Optional[int]
) -> int:
    """Validate YOLO segmentation or detection labels.

    Args:
        label_directory: Directory containing one label file per image.
        expected_instance_counts: Expected instance count for each image name.
        coordinate_count: Required coordinate count after class id, or ``None`` for
            variable-length segmentation polygons.

    Returns:
        Total number of valid YOLO instance lines.

    Raises:
        ConversionError: If files, class ids, or normalized coordinates are invalid.
    """
    if not label_directory.is_dir():
        raise ConversionError(f"Missing YOLO label directory: {label_directory}")
    expected_labels = {
        f"{Path(name).stem}.txt": count
        for name, count in expected_instance_counts.items()
    }
    actual_labels = {path.name for path in label_directory.glob("*.txt")}
    if actual_labels != set(expected_labels):
        raise ConversionError(f"YOLO label set is incomplete: {label_directory}")
    instance_count = 0
    for path in sorted(label_directory.glob("*.txt")):
        file_instance_count = 0
        for line_number, line in enumerate(
            path.read_text(encoding = "utf-8").splitlines(),
            start = 1
        ):
            parts = line.split()
            if not parts or parts[0] != "0":
                raise ConversionError(f"Invalid YOLO class at {path}:{line_number}")
            try:
                coordinates = [float(value) for value in parts[1:]]
            except ValueError as error:
                raise ConversionError(
                    f"Non-numeric YOLO coordinate at {path}:{line_number}"
                ) from error
            if coordinate_count is None:
                if len(coordinates) < 6 or len(coordinates) % 2:
                    raise ConversionError(
                        f"Invalid YOLO segmentation at {path}:{line_number}"
                    )
                _validate_polygon(
                    coordinates,
                    1,
                    1,
                    f"YOLO segmentation at {path}:{line_number}"
                )
            elif len(coordinates) != coordinate_count:
                raise ConversionError(f"Invalid YOLO detection at {path}:{line_number}")
            if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in coordinates):
                raise ConversionError(
                    f"YOLO coordinate outside [0, 1] at {path}:{line_number}"
                )
            if coordinate_count == 4 and (
                coordinates[2] <= 0.0
                or coordinates[3] <= 0.0
            ):
                raise ConversionError(
                    f"YOLO detection has a non-positive size at {path}:{line_number}"
                )
            instance_count += 1
            file_instance_count += 1
        if file_instance_count != expected_labels[path.name]:
            raise ConversionError(
                f"YOLO per-image instance count is incorrect: {path}"
            )
    return instance_count


def _validate_semantic_masks(
    dataset: Path,
    sample_records: Sequence[Dict[str, Any]],
    negative_names: set[str]
) -> int:
    """Validate semantic mask names, sizes, values, and negative masks.

    Args:
        dataset: Converted dataset root.
        sample_records: Manifest sample dictionaries.
        negative_names: File names classified as explicit negatives.

    Returns:
        Number of validated masks.

    Raises:
        ConversionError: If a mask is missing or inconsistent with its sample.
    """
    mask_directory = dataset / "semantic" / "masks"
    if not mask_directory.is_dir():
        raise ConversionError(f"Missing semantic mask directory: {mask_directory}")
    expected_masks = {
        f"{Path(str(record['file_name'])).stem}.png"
        for record in sample_records
    }
    actual_masks = {path.name for path in mask_directory.glob("*.png")}
    if actual_masks != expected_masks:
        raise ConversionError("Semantic mask set does not match the manifest")
    for record in sample_records:
        file_name = str(record["file_name"])
        mask_path = mask_directory / f"{Path(file_name).stem}.png"
        with Image.open(mask_path) as image:
            if image.mode != "L":
                raise ConversionError(f"Semantic mask mode is invalid: {mask_path}")
            array = np.asarray(image)
        expected_size = (int(record["height"]), int(record["width"]))
        if (
            array.dtype != np.uint8
            or array.ndim != 2
            or array.shape != expected_size
        ):
            raise ConversionError(f"Semantic mask size is invalid: {mask_path}")
        values = {int(value) for value in np.unique(array)}
        if not values.issubset({0, 1}):
            raise ConversionError(f"Semantic mask values are invalid: {mask_path}")
        if file_name in negative_names and np.any(array):
            raise ConversionError(f"Negative semantic mask is not empty: {mask_path}")
        if file_name not in negative_names and not np.any(array):
            raise ConversionError(f"Positive semantic mask is empty: {mask_path}")
    return len(actual_masks)


def _read_json(path: Path, description: str) -> Any:
    """Read UTF-8 JSON with a consistent conversion error.

    Args:
        path: JSON file path.
        description: Human-readable file role for errors.

    Returns:
        Decoded JSON value.

    Raises:
        ConversionError: If the file cannot be read or decoded.
    """
    if not path.is_file():
        raise ConversionError(f"Missing {description}: {path}")
    try:
        with path.open("r", encoding = "utf-8-sig") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise ConversionError(f"Cannot read {description} {path}: {error}") from error


def _read_json_object(path: Path, description: str) -> Dict[str, Any]:
    """Read JSON and require an object at the document root.

    Args:
        path: JSON file path.
        description: Human-readable file role for errors.

    Returns:
        Decoded JSON object.

    Raises:
        ConversionError: If the JSON root is not an object.
    """
    payload = _read_json(path, description)
    if not isinstance(payload, dict):
        raise ConversionError(f"{description} must contain a JSON object: {path}")
    return payload


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write deterministic, readable UTF-8 JSON.

    Args:
        path: Destination JSON path.
        payload: JSON-serializable dictionary to write.
    """
    with path.open("w", encoding = "utf-8") as file:
        json.dump(
            payload,
            file,
            ensure_ascii = False,
            indent = 2
        )
        file.write("\n")


def _require_int(mapping: Dict[str, Any], key: str, context: str) -> int:
    """Read a required integer without accepting booleans.

    Args:
        mapping: Dictionary containing the requested field.
        key: Field name to read.
        context: Human-readable location for errors.

    Returns:
        Validated integer value.

    Raises:
        ConversionError: If the field is absent or is not an integer.
    """
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConversionError(f"{context} has an invalid integer field {key!r}")
    return value


def _sha256(path: Path) -> str:
    """Calculate a source file SHA-256 digest without changing the file.

    Args:
        path: File whose bytes will be hashed.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
