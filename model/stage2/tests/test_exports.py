"""Check physical 3D exports and the optional CPU memory layout."""

import base64
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

from stage2.export_3d import boundary_faces, export_obj, export_vti
from stage2.model import ResidualUNet3D


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.grid = {"shape": [2, 3, 4], "bounds": [[-1, 1], [-3, 3], [0, 12]], "spacing": [1, 2, 3]}

    def test_exterior_faces_keep_xyz_and_remove_shared_faces(self):
        mask = np.zeros((2, 3, 4), dtype=np.uint8)
        mask[0, 1, 2] = 1
        faces = boundary_faces(mask, self.grid)
        self.assertEqual(faces.shape, (6, 4, 3))
        np.testing.assert_array_equal(faces.min((0, 1)), [-1, -1, 6])
        np.testing.assert_array_equal(faces.max((0, 1)), [0, 1, 9])
        normals = np.cross(faces[:, 1]-faces[:, 0], faces[:, 2]-faces[:, 1])
        self.assertTrue((np.sum(normals*(faces.mean(1)-[-.5, 0, 7.5]), axis=1) > 0).all())
        mask[1, 1, 2] = 1
        self.assertEqual(len(boundary_faces(mask, self.grid)), 10)

    def test_vtk_binary_arrays_recover_exact_xyz_values(self):
        pred = np.zeros((2, 3, 4), dtype=np.uint8)
        pred[1, 2, 3] = 1
        truth = 1-pred
        prob = np.arange(24, dtype=np.float32).reshape(2, 3, 4)/23
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"volume.vti"
            export_vti(path, pred, truth, prob, self.grid)
            tree = ET.parse(path)
            image = tree.find("ImageData")
            self.assertEqual(image.attrib["WholeExtent"], "0 2 0 3 0 4")
            self.assertEqual(image.attrib["Spacing"], "1 2 3")
            arrays = tree.findall(".//DataArray")
            for element, expected, dtype in zip(arrays, (pred, truth, prob), ("u1", "u1", "<f4")):
                data = base64.b64decode(element.text)
                length = struct.unpack("<I", data[:4])[0]
                self.assertEqual(length, len(data)-4)
                recovered = np.frombuffer(data[4:], dtype=dtype).reshape((2, 3, 4), order="F")
                np.testing.assert_array_equal(recovered, expected)

    def test_empty_obj_is_explicitly_empty(self):
        mask = np.zeros((2, 3, 4), dtype=np.uint8)
        self.assertEqual(boundary_faces(mask, self.grid).shape, (0, 4, 3))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"empty.obj"
            export_obj(path, mask, self.grid)
            self.assertFalse(any(line.startswith("v ") for line in path.read_text().splitlines()))


class LayoutTests(unittest.TestCase):
    def test_channels_last_changes_storage_without_flipping_xyz(self):
        torch.set_num_threads(2)
        torch.manual_seed(123)
        contiguous = ResidualUNet3D(base_channels=2).eval()
        alternate = ResidualUNet3D(base_channels=2).eval()
        alternate.load_state_dict(contiguous.state_dict())
        alternate.to(memory_format=torch.channels_last_3d)
        x = torch.arange(16**3, dtype=torch.float32).reshape(1, 1, 16, 16, 16)/(16**3)
        with torch.inference_mode():
            expected = contiguous(x)
            actual = alternate(x.contiguous(memory_format=torch.channels_last_3d))
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
