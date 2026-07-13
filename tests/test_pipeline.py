import os
import sys
import json
import hashlib
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

# Add project root to Python path
sys.path.append(os.getcwd())

from visiontrain_converter import (
    ConversionError,
    audit_source,
    convert_dataset,
    validate_dataset
)


IMAGE_WIDTH = 10
IMAGE_HEIGHT = 8
POSITIVE_NAME = "划伤样本.png"
NEGATIVE_NAME = "negative.png"
AMBIGUOUS_NAME = "48.png"
PROJECT_NAME = "100_fixture"


def _write_json(path, payload):
    """Write a JSON fixture file.

    Args:
        path: Destination path for the JSON file.
        payload: JSON-compatible object to serialize.
    """
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(
        json.dumps(payload, ensure_ascii = False, indent = 2),
        encoding = "utf-8"
    )


def _read_json(path):
    """Read a JSON fixture or conversion result.

    Args:
        path: Path of the JSON file to read.
    """
    return json.loads(path.read_text(encoding = "utf-8"))


def _create_rgb_image(path):
    """Create a small RGB image fixture.

    Args:
        path: Destination path for the image.
    """
    image = Image.new("RGB", (IMAGE_WIDTH, IMAGE_HEIGHT), (12, 34, 56))
    image.save(path)


def _create_source_mask(path, invalid_value = None):
    """Create a VisionTrain-style indexed source mask.

    Args:
        path: Destination path for the source mask.
        invalid_value: Optional unsupported pixel value to insert.
    """
    mask = Image.new("L", (IMAGE_WIDTH, IMAGE_HEIGHT), 255)
    drawer = ImageDraw.Draw(mask)
    polygon = [
        (1, 1),
        (6, 1),
        (6, 5),
        (1, 5)
    ]
    drawer.polygon(polygon, fill = 1)
    if invalid_value is not None:
        mask.putpixel((0, 0), invalid_value)
    mask.save(path, format = "PNG")


def _positive_annotation(image_id = 1):
    """Build one valid positive polygon annotation.

    Args:
        image_id: Dataset image identifier referenced by the annotation.
    """
    return {
        "id": 1,
        "image_id": image_id,
        "category_id": 3,
        "bbox": [
            1.0,
            1.0,
            5.0,
            4.0
        ],
        "segmentation": [[
            1.0,
            1.0,
            6.0,
            1.0,
            6.0,
            5.0,
            1.0,
            5.0
        ]],
        "area": 20.0,
        "iscrowd": 0,
        "type": "polygon",
        "labelname": "划伤",
        "image_name": POSITIVE_NAME
    }


def _write_positive_xml(path):
    """Write a minimal VisionTrain XML polygon annotation.

    Args:
        path: Destination path for the XML file.
    """
    xml = f"""<?xml version="1.0" encoding="utf-8" ?>
<VisionMaster.ModuleMainWindow.ModuleDialogNew.DeepLearning.FlawTrainData>
  <_ItemsData>
    <VisionMaster.ModuleMainWindow.ModuleDialogNew.DeepLearning.FlawPolygonRoiParameter>
      <_LevelNum>2</_LevelNum>
      <flags>划伤</flags>
      <_ColorValue>1</_ColorValue>
      <_PolygonPoints>
        <HikPcUI.ImageView.PolygonPoint><x>1.0</x><y>1.0</y></HikPcUI.ImageView.PolygonPoint>
        <HikPcUI.ImageView.PolygonPoint><x>6.0</x><y>1.0</y></HikPcUI.ImageView.PolygonPoint>
        <HikPcUI.ImageView.PolygonPoint><x>6.0</x><y>5.0</y></HikPcUI.ImageView.PolygonPoint>
        <HikPcUI.ImageView.PolygonPoint><x>1.0</x><y>5.0</y></HikPcUI.ImageView.PolygonPoint>
      </_PolygonPoints>
      <_Sign>True</_Sign>
    </VisionMaster.ModuleMainWindow.ModuleDialogNew.DeepLearning.FlawPolygonRoiParameter>
  </_ItemsData>
  <_ImagePath>{POSITIVE_NAME}</_ImagePath>
</VisionMaster.ModuleMainWindow.ModuleDialogNew.DeepLearning.FlawTrainData>
"""
    path.write_text(xml, encoding = "utf-8")


def _dataset_categories():
    """Build the source dataset category metadata."""
    return [
        {
            "id": 1,
            "name": "background",
            "color_value": 255,
            "label_color": "#FFFFFFFF"
        },
        {
            "id": 2,
            "name": "blank",
            "color_value": 1,
            "label_color": "#FFFF0000"
        },
        {
            "id": 3,
            "name": "划伤",
            "color_value": 2,
            "label_color": "#FF00FF00"
        }
    ]


def _dataset_images():
    """Build positive, negative, and ambiguous image metadata."""
    return [
        {
            "id": 1,
            "file_name": POSITIVE_NAME,
            "height": IMAGE_HEIGHT,
            "width": IMAGE_WIDTH,
            "image_type": "train",
            "labeled": True,
            "Marked": False,
            "license": 1
        },
        {
            "id": 2,
            "file_name": NEGATIVE_NAME,
            "height": IMAGE_HEIGHT,
            "width": IMAGE_WIDTH,
            "image_type": "train",
            "labeled": True,
            "Marked": False,
            "license": 1
        },
        {
            "id": 3,
            "file_name": AMBIGUOUS_NAME,
            "height": IMAGE_HEIGHT,
            "width": IMAGE_WIDTH,
            "image_type": "train",
            "labeled": False,
            "Marked": False,
            "license": 1
        }
    ]


def _create_source(root, annotation_format = "json"):
    """Create a minimal VisionTrain source tree.

    Args:
        root: Temporary directory in which to create the source.
        annotation_format: Positive annotation format, either JSON or XML.
    """
    source = root / "source"
    project = source / PROJECT_NAME
    project.mkdir(parents = True)

    for image_name in [POSITIVE_NAME, NEGATIVE_NAME, AMBIGUOUS_NAME]:
        _create_rgb_image(source / image_name)

    dataset = {
        "categories": _dataset_categories(),
        "images": _dataset_images()
    }
    filtering = {
        "划伤": [POSITIVE_NAME],
        "background": [NEGATIVE_NAME]
    }
    _write_json(project / "dataset.json", dataset)
    _write_json(project / "LabelFiltering.json", filtering)
    _write_json(project / f"{NEGATIVE_NAME[:-4]}.json", [])
    (source / f"{NEGATIVE_NAME[:-4]}.xml").write_bytes(b"")

    if annotation_format == "json":
        _write_json(project / f"{POSITIVE_NAME[:-4]}.json", [_positive_annotation()])
    elif annotation_format == "xml":
        _write_positive_xml(source / f"{POSITIVE_NAME[:-4]}.xml")
    else:
        raise ValueError(f"Unsupported annotation format: {annotation_format}")

    source_mask_name = f"{POSITIVE_NAME[:-4]}_t.bmp"
    _create_source_mask(source / source_mask_name)
    (source / "mark.txt").write_text(
        f"{POSITIVE_NAME} {source_mask_name}\n"
        f"{NEGATIVE_NAME} good\n"
        f"{AMBIGUOUS_NAME} good\n",
        encoding = "utf-8"
    )
    (source / "label_color.txt").write_text("1 划伤\n", encoding = "utf-8")
    return source


def _source_digest(source):
    """Calculate a deterministic digest for every source file.

    Args:
        source: Source directory whose files must remain unchanged.
    """
    digests = {}
    for path in sorted(item for item in source.rglob("*") if item.is_file()):
        relative_path = path.relative_to(source).as_posix()
        digests[relative_path] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


class VisionTrainConversionTests(unittest.TestCase):
    """Verify successful conversion behavior and output compatibility."""

    def setUp(self):
        """Create an isolated temporary directory.

        Args:
            self: Active unittest test case instance.
        """
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(self):
        """Remove the isolated temporary directory.

        Args:
            self: Active unittest test case instance.
        """
        self.temporary_directory.cleanup()

    def test_audit_returns_serializable_report(self):
        """Verify audit reports are structured and JSON serializable.

        Args:
            self: Active unittest test case instance.
        """
        source = _create_source(self.root)

        report = audit_source(source)

        self.assertIsInstance(report, dict)
        serialized_report = json.dumps(report, ensure_ascii = False)
        self.assertIn(AMBIGUOUS_NAME, serialized_report)

    def test_convert_writes_all_formats_without_mutating_source(self):
        """Verify positive, negative, and Chinese-name conversion outputs.

        Args:
            self: Active unittest test case instance.
        """
        source = _create_source(self.root)
        output = self.root / "processed"
        digest_before = _source_digest(source)

        convert_dataset(source, output, ambiguous_policy = "exclude")

        self.assertEqual(digest_before, _source_digest(source))
        self.assertTrue((output / "manifest.json").is_file())
        self.assertTrue((output / "audit_report.json").is_file())
        self.assertTrue((output / "coco/images" / POSITIVE_NAME).is_file())
        self.assertTrue((output / "coco/images" / NEGATIVE_NAME).is_file())
        self.assertFalse((output / "coco/images" / AMBIGUOUS_NAME).exists())
        self.assertTrue((output / "yolo_seg/classes.txt").is_file())
        self.assertTrue((output / "yolo_det/classes.txt").is_file())
        self.assertTrue((output / "semantic/classes.txt").is_file())

        coco = _read_json(output / "coco/annotations/instances.json")
        self.assertEqual(len(coco["images"]), 2)
        self.assertEqual(len(coco["annotations"]), 1)
        self.assertEqual(coco["categories"], [{"id": 1, "name": "划伤"}])
        self.assertEqual(coco["annotations"][0]["id"], 1)
        self.assertEqual(coco["annotations"][0]["image_id"], 1)
        self.assertEqual(coco["annotations"][0]["category_id"], 1)
        self.assertGreater(coco["annotations"][0]["area"], 0)
        self.assertEqual(len(coco["annotations"][0]["bbox"]), 4)

        positive_stem = Path(POSITIVE_NAME).stem
        negative_stem = Path(NEGATIVE_NAME).stem
        segmentation_text = (
            output / "yolo_seg/labels" / f"{positive_stem}.txt"
        ).read_text(encoding = "utf-8").strip()
        segmentation_parts = segmentation_text.split()
        self.assertEqual(segmentation_parts[0], "0")
        self.assertEqual(len(segmentation_parts), 9)
        self.assertTrue(all(0.0 <= float(value) <= 1.0 for value in segmentation_parts[1:]))

        detection_text = (
            output / "yolo_det/labels" / f"{positive_stem}.txt"
        ).read_text(encoding = "utf-8").strip()
        detection_parts = detection_text.split()
        self.assertEqual(detection_parts[0], "0")
        self.assertEqual(len(detection_parts), 5)
        self.assertTrue(all(0.0 <= float(value) <= 1.0 for value in detection_parts[1:]))
        self.assertEqual(
            (output / "yolo_seg/labels" / f"{negative_stem}.txt").read_text(),
            ""
        )
        self.assertEqual(
            (output / "yolo_det/labels" / f"{negative_stem}.txt").read_text(),
            ""
        )

        with Image.open(output / "semantic/masks" / f"{positive_stem}.png") as mask:
            self.assertEqual(mask.mode, "L")
            self.assertEqual(mask.size, (IMAGE_WIDTH, IMAGE_HEIGHT))
            self.assertEqual(set(mask.getdata()), {0, 1})
        with Image.open(output / "semantic/masks" / f"{negative_stem}.png") as mask:
            self.assertEqual(set(mask.getdata()), {0})

        manifest_text = json.dumps(
            _read_json(output / "manifest.json"),
            ensure_ascii = False
        )
        self.assertIn(AMBIGUOUS_NAME, manifest_text)
        self.assertIn("exclude", manifest_text.lower())

        validation_report = validate_dataset(output)
        self.assertIsInstance(validation_report, dict)
        self.assertFalse(validation_report.get("errors", []))

    def test_xml_annotation_is_used_when_json_is_missing(self):
        """Verify the XML fallback produces a COCO polygon.

        Args:
            self: Active unittest test case instance.
        """
        source = _create_source(self.root, annotation_format = "xml")
        output = self.root / "processed"

        convert_dataset(source, output)

        coco = _read_json(output / "coco/annotations/instances.json")
        self.assertEqual(len(coco["annotations"]), 1)
        self.assertEqual(
            coco["annotations"][0]["segmentation"][0],
            [
                1.0,
                1.0,
                6.0,
                1.0,
                6.0,
                5.0,
                1.0,
                5.0
            ]
        )
        audit_text = json.dumps(
            _read_json(output / "audit_report.json"),
            ensure_ascii = False
        )
        self.assertIn("xml", audit_text.lower())

    def test_ambiguous_policy_negative_includes_empty_sample(self):
        """Verify the negative policy exports the ambiguous sample as empty.

        Args:
            self: Active unittest test case instance.
        """
        source = _create_source(self.root)
        output = self.root / "processed"

        convert_dataset(source, output, ambiguous_policy = "negative")

        coco = _read_json(output / "coco/annotations/instances.json")
        image_names = {image["file_name"] for image in coco["images"]}
        self.assertEqual(
            image_names,
            {
                POSITIVE_NAME,
                NEGATIVE_NAME,
                AMBIGUOUS_NAME
            }
        )
        ambiguous_stem = Path(AMBIGUOUS_NAME).stem
        self.assertEqual(
            (output / "yolo_seg/labels" / f"{ambiguous_stem}.txt").read_text(),
            ""
        )
        with Image.open(output / "semantic/masks" / f"{ambiguous_stem}.png") as mask:
            self.assertEqual(set(mask.getdata()), {0})

    def test_ambiguous_policy_error_rejects_source(self):
        """Verify the error policy rejects an ambiguous sample.

        Args:
            self: Active unittest test case instance.
        """
        source = _create_source(self.root)
        output = self.root / "processed"

        with self.assertRaises(ConversionError):
            convert_dataset(source, output, ambiguous_policy = "error")

        self.assertFalse(output.exists())

    def test_validate_rejects_corrupted_output_image(self):
        """Verify independent validation checks output image bytes.

        Args:
            self: Active unittest test case instance.
        """
        source = _create_source(self.root)
        output = self.root / "processed"
        convert_dataset(source, output)
        (output / "coco/images" / POSITIVE_NAME).write_bytes(b"corrupted")

        with self.assertRaises(ConversionError):
            validate_dataset(output)

    def test_validate_rejects_instance_moved_to_negative(self):
        """Verify per-image YOLO instance counts match the manifest.

        Args:
            self: Active unittest test case instance.
        """
        source = _create_source(self.root)
        output = self.root / "processed"
        convert_dataset(source, output)
        positive_label = output / "yolo_seg/labels" / f"{Path(POSITIVE_NAME).stem}.txt"
        negative_label = output / "yolo_seg/labels" / f"{Path(NEGATIVE_NAME).stem}.txt"
        negative_label.write_text(
            positive_label.read_text(encoding = "utf-8"),
            encoding = "utf-8"
        )
        positive_label.write_text("", encoding = "utf-8")

        with self.assertRaises(ConversionError):
            validate_dataset(output)

    def test_validate_rejects_zero_sized_yolo_box(self):
        """Verify detection validation rejects degenerate boxes.

        Args:
            self: Active unittest test case instance.
        """
        source = _create_source(self.root)
        output = self.root / "processed"
        convert_dataset(source, output)
        positive_label = output / "yolo_det/labels" / f"{Path(POSITIVE_NAME).stem}.txt"
        positive_label.write_text(
            "0 0.50000000 0.50000000 0.00000000 0.50000000\n",
            encoding = "utf-8"
        )

        with self.assertRaises(ConversionError):
            validate_dataset(output)

    def test_validate_rejects_non_uint8_semantic_mask(self):
        """Verify semantic validation requires single-channel uint8 PNG masks.

        Args:
            self: Active unittest test case instance.
        """
        source = _create_source(self.root)
        output = self.root / "processed"
        convert_dataset(source, output)
        mask_path = output / "semantic/masks" / f"{Path(POSITIVE_NAME).stem}.png"
        Image.new("I;16", (IMAGE_WIDTH, IMAGE_HEIGHT), 1).save(mask_path)

        with self.assertRaises(ConversionError):
            validate_dataset(output)


class VisionTrainValidationFailureTests(unittest.TestCase):
    """Verify malformed source data fails before publishing output."""

    def setUp(self):
        """Create an isolated valid source for each mutation test.

        Args:
            self: Active unittest test case instance.
        """
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.source = _create_source(self.root)
        self.project = self.source / PROJECT_NAME
        self.output = self.root / "processed"

    def tearDown(self):
        """Remove the isolated temporary directory.

        Args:
            self: Active unittest test case instance.
        """
        self.temporary_directory.cleanup()

    def _assert_conversion_error(self):
        """Assert conversion fails without publishing a partial dataset.

        Args:
            self: Active unittest test case instance.
        """
        with self.assertRaises(ConversionError):
            convert_dataset(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_invalid_polygon_is_rejected(self):
        """Verify polygons with fewer than three points are rejected.

        Args:
            self: Active unittest test case instance.
        """
        annotation_path = self.project / f"{Path(POSITIVE_NAME).stem}.json"
        annotations = _read_json(annotation_path)
        annotations[0]["segmentation"] = [[
            1.0,
            1.0,
            2.0,
            2.0
        ]]
        _write_json(annotation_path, annotations)

        self._assert_conversion_error()

    def test_out_of_bounds_polygon_is_rejected(self):
        """Verify polygon coordinates outside the image are rejected.

        Args:
            self: Active unittest test case instance.
        """
        annotation_path = self.project / f"{Path(POSITIVE_NAME).stem}.json"
        annotations = _read_json(annotation_path)
        annotations[0]["segmentation"][0][2] = IMAGE_WIDTH + 1.0
        _write_json(annotation_path, annotations)

        self._assert_conversion_error()

    def test_zero_area_polygon_is_rejected(self):
        """Verify collinear polygons are rejected.

        Args:
            self: Active unittest test case instance.
        """
        annotation_path = self.project / f"{Path(POSITIVE_NAME).stem}.json"
        annotations = _read_json(annotation_path)
        annotations[0]["segmentation"] = [[
            1.0,
            1.0,
            3.0,
            3.0,
            5.0,
            5.0
        ]]
        _write_json(annotation_path, annotations)

        self._assert_conversion_error()

    def test_self_intersecting_polygon_is_rejected(self):
        """Verify polygons with crossing non-adjacent edges are rejected.

        Args:
            self: Active unittest test case instance.
        """
        annotation_path = self.project / f"{Path(POSITIVE_NAME).stem}.json"
        annotations = _read_json(annotation_path)
        annotations[0]["segmentation"] = [[
            1.0,
            1.0,
            7.0,
            1.0,
            2.0,
            6.0,
            7.0,
            6.0,
            1.0,
            3.0
        ]]
        _write_json(annotation_path, annotations)

        self._assert_conversion_error()

    def test_image_dimension_mismatch_is_rejected(self):
        """Verify metadata dimensions must match the image file.

        Args:
            self: Active unittest test case instance.
        """
        dataset_path = self.project / "dataset.json"
        dataset = _read_json(dataset_path)
        dataset["images"][0]["width"] = IMAGE_WIDTH + 1
        _write_json(dataset_path, dataset)

        self._assert_conversion_error()

    def test_invalid_mask_value_is_rejected(self):
        """Verify unsupported source mask pixel values are rejected.

        Args:
            self: Active unittest test case instance.
        """
        mask_path = self.source / f"{Path(POSITIVE_NAME).stem}_t.bmp"
        _create_source_mask(mask_path, invalid_value = 7)

        self._assert_conversion_error()

    def test_invalid_label_color_mapping_is_rejected(self):
        """Verify source mask values must agree with label_color.txt.

        Args:
            self: Active unittest test case instance.
        """
        (self.source / "label_color.txt").write_text(
            "7 划伤\n",
            encoding = "utf-8"
        )

        self._assert_conversion_error()

    def test_duplicate_image_id_is_rejected(self):
        """Verify duplicate dataset image identifiers are rejected.

        Args:
            self: Active unittest test case instance.
        """
        dataset_path = self.project / "dataset.json"
        dataset = _read_json(dataset_path)
        dataset["images"][1]["id"] = dataset["images"][0]["id"]
        _write_json(dataset_path, dataset)

        self._assert_conversion_error()

    def test_empty_sample_requires_explicit_background(self):
        """Verify an empty labeled image must be listed as background.

        Args:
            self: Active unittest test case instance.
        """
        filtering_path = self.project / "LabelFiltering.json"
        filtering = _read_json(filtering_path)
        filtering["background"] = []
        _write_json(filtering_path, filtering)

        self._assert_conversion_error()

    def test_unknown_annotation_category_is_rejected(self):
        """Verify annotations with unknown categories are rejected.

        Args:
            self: Active unittest test case instance.
        """
        annotation_path = self.project / f"{Path(POSITIVE_NAME).stem}.json"
        annotations = _read_json(annotation_path)
        annotations[0]["category_id"] = 99
        annotations[0]["labelname"] = "未知类别"
        _write_json(annotation_path, annotations)

        self._assert_conversion_error()

    def test_missing_image_is_rejected(self):
        """Verify every indexed image must exist on disk.

        Args:
            self: Active unittest test case instance.
        """
        (self.source / POSITIVE_NAME).unlink()

        self._assert_conversion_error()

    def test_existing_nonempty_output_is_rejected_and_preserved(self):
        """Verify conversion never overwrites an existing output directory.

        Args:
            self: Active unittest test case instance.
        """
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("user data", encoding = "utf-8")

        with self.assertRaises(ConversionError):
            convert_dataset(self.source, self.output)

        self.assertEqual(sentinel.read_text(encoding = "utf-8"), "user data")

    def test_output_inside_source_is_rejected(self):
        """Verify conversion cannot write a dataset inside its source tree.

        Args:
            self: Active unittest test case instance.
        """
        nested_output = self.source / "processed"

        with self.assertRaises(ConversionError):
            convert_dataset(self.source, nested_output)

        self.assertFalse(nested_output.exists())


if __name__ == "__main__":
    unittest.main()
