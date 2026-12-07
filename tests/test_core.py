"""Small offline tests. Run with: python -m unittest discover -s tests -v"""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tobgrade_core import fingerprint, open_leaf_photo, parse_predictions, read_classes


class CoreTests(unittest.TestCase):
    def test_classes_from_colab_json(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "classes.json"
            path.write_text(json.dumps(["L1L", "L2L", "L3L"]))
            self.assertEqual(read_classes(path), ["L1L", "L2L", "L3L"])

    def test_reject_bad_class_mapping(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "classes.json"
            path.write_text(json.dumps(["L1L", "L1L", "L3L"]))
            with self.assertRaises(ValueError):
                read_classes(path)

    def test_softmax_mapping(self):
        result = parse_predictions(np.array([[0.06, 0.84, 0.10]]), ["L1L", "L2L", "L3L"])
        self.assertEqual(result["grade"], "L2L")
        self.assertAlmostEqual(result["confidence"], 0.84, places=5)

    def test_reject_malformed_probabilities(self):
        with self.assertRaises(ValueError):
            parse_predictions([5.0, 7.0, 1.0], ["L1L", "L2L", "L3L"])

    def test_png_upload(self):
        img = Image.new("RGBA", (32, 16), (250, 100, 100, 255))
        output = io.BytesIO()
        img.save(output, format="PNG")
        photo = open_leaf_photo(output.getvalue())
        self.assertEqual(photo.mode, "RGB")
        self.assertEqual(photo.size, (32, 16))
        self.assertEqual(len(fingerprint(output.getvalue())), 64)

    def test_reject_nonimage(self):
        with self.assertRaises(ValueError):
            open_leaf_photo(b"this is not an image")


if __name__ == "__main__":
    unittest.main()
