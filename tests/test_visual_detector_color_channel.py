"""Regression tests ensuring VisualEmotionDetector feeds RGB (not BGR) into HSEmotion."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from affective.perception.visual_detector import HSEMOTION_CLASSES, VisualEmotionDetector


class _SpyYuNetDetector:
    """Minimal YuNet stub that records the exact image passed to detect()."""

    def __init__(self, bbox: tuple[int, int, int, int], score: float = 0.95) -> None:
        self.bbox = bbox
        self.score = score
        self.last_input_size: tuple[int, int] | None = None
        self.detected_img: np.ndarray | None = None

    def setInputSize(self, size: tuple[int, int]) -> None:  # noqa: N802
        self.last_input_size = size

    def detect(self, img: np.ndarray) -> tuple[int, np.ndarray]:
        self.detected_img = img.copy()
        face = np.zeros((1, 15), dtype=np.float32)
        face[0, 0:4] = self.bbox
        face[0, 14] = self.score
        return 1, face


class _SpyOrtSession:
    """Minimal ONNX Runtime session stub that captures the exact input tensor."""

    def __init__(self) -> None:
        self.captured_inputs: list[np.ndarray] = []

    def run(self, output_names, feed_dict):  # noqa: ANN001
        tensor = feed_dict["input"]
        self.captured_inputs.append(tensor.copy())
        logits = np.zeros((1, len(HSEMOTION_CLASSES)), dtype=np.float32)
        logits[0, 5] = 2.0  # Neutrality
        return [logits]


def _make_stub_detector(
    bbox: tuple[int, int, int, int] = (20, 10, 60, 60),
) -> tuple[VisualEmotionDetector, _SpyYuNetDetector, _SpyOrtSession]:
    det = object.__new__(VisualEmotionDetector)
    det.img_size = 224
    det.idx_to_class = {i: cls_name for i, cls_name in enumerate(HSEMOTION_CLASSES)}
    spy_yunet = _SpyYuNetDetector(bbox=bbox)
    spy_ort = _SpyOrtSession()
    det.detector = spy_yunet
    det.ort_session = spy_ort
    return det, spy_yunet, spy_ort


class TestVisualDetectorColorChannel(unittest.TestCase):
    def test_preprocess_face_converts_bgr_to_rgb_with_imagenet_stats(self) -> None:
        det, _, _ = _make_stub_detector()
        # OpenCV BGR pixel: B=20, G=120, R=230
        b_val, g_val, r_val = 20, 120, 230
        bgr_crop = np.zeros((64, 64, 3), dtype=np.uint8)
        bgr_crop[..., 0] = b_val
        bgr_crop[..., 1] = g_val
        bgr_crop[..., 2] = r_val

        tensor = det._preprocess_face(bgr_crop)
        self.assertEqual(tensor.shape, (1, 3, 224, 224))
        self.assertEqual(tensor.dtype, np.float32)

        exp_r = (r_val / 255.0 - 0.485) / 0.229
        exp_g = (g_val / 255.0 - 0.456) / 0.224
        exp_b = (b_val / 255.0 - 0.406) / 0.225

        buggy_ch0_if_bgr = (b_val / 255.0 - 0.485) / 0.229
        buggy_ch2_if_bgr = (r_val / 255.0 - 0.406) / 0.225

        np.testing.assert_allclose(tensor[0, 0], exp_r, atol=1e-5)
        np.testing.assert_allclose(tensor[0, 1], exp_g, atol=1e-5)
        np.testing.assert_allclose(tensor[0, 2], exp_b, atol=1e-5)

        self.assertGreater(abs(float(tensor[0, 0].mean()) - buggy_ch0_if_bgr), 1.0)
        self.assertGreater(abs(float(tensor[0, 2].mean()) - buggy_ch2_if_bgr), 1.0)

    def test_analyze_image_array_keeps_bgr_for_yunet_and_sends_rgb_once_to_hsemotion(self) -> None:
        # Face ROI: x=20..80, y=10..70 (w=60, h=60)
        det, spy_yunet, spy_ort = _make_stub_detector(bbox=(20, 10, 60, 60))

        # Distinct background vs face ROI in OpenCV BGR
        frame_bgr = np.zeros((100, 100, 3), dtype=np.uint8)
        frame_bgr[...] = (240, 10, 10)  # Blue-dominant background
        b_val, g_val, r_val = 15, 110, 245
        frame_bgr[10:70, 20:80] = (b_val, g_val, r_val)  # Red-dominant face ROI in BGR

        rec = det.analyze_image(frame_bgr)
        self.assertTrue(rec.available)
        self.assertEqual(len(spy_ort.captured_inputs), 1)

        # 1. YuNet must receive untouched OpenCV BGR frame
        self.assertIsNotNone(spy_yunet.detected_img)
        assert spy_yunet.detected_img is not None
        np.testing.assert_array_equal(spy_yunet.detected_img[30, 40], np.array([b_val, g_val, r_val], dtype=np.uint8))

        # 2. HSEmotion ONNX session must receive tight-cropped ROI converted ONCE to RGB
        inp = spy_ort.captured_inputs[0]
        self.assertEqual(inp.shape, (1, 3, 224, 224))
        exp_r = (r_val / 255.0 - 0.485) / 0.229
        exp_g = (g_val / 255.0 - 0.456) / 0.224
        exp_b = (b_val / 255.0 - 0.406) / 0.225
        np.testing.assert_allclose(inp[0, 0], exp_r, atol=1e-5)
        np.testing.assert_allclose(inp[0, 1], exp_g, atol=1e-5)
        np.testing.assert_allclose(inp[0, 2], exp_b, atol=1e-5)

    def test_analyze_image_file_path_reads_bgr_and_sends_rgb_once_to_hsemotion(self) -> None:
        det, spy_yunet, spy_ort = _make_stub_detector(bbox=(10, 10, 50, 50))
        b_val, g_val, r_val = 30, 140, 220
        img_bgr = np.zeros((80, 80, 3), dtype=np.uint8)
        img_bgr[...] = (b_val, g_val, r_val)

        with tempfile.TemporaryDirectory() as tmpdir:
            png_path = Path(tmpdir) / "asymmetric_bgr.png"
            ok = cv2.imwrite(str(png_path), img_bgr)
            self.assertTrue(ok)

            rec = det.analyze_image(png_path)

        self.assertTrue(rec.available)
        self.assertEqual(len(spy_ort.captured_inputs), 1)
        assert spy_yunet.detected_img is not None
        np.testing.assert_array_equal(spy_yunet.detected_img[25, 25], np.array([b_val, g_val, r_val], dtype=np.uint8))

        inp = spy_ort.captured_inputs[0]
        np.testing.assert_allclose(inp[0, 0], (r_val / 255.0 - 0.485) / 0.229, atol=1e-5)
        np.testing.assert_allclose(inp[0, 1], (g_val / 255.0 - 0.456) / 0.224, atol=1e-5)
        np.testing.assert_allclose(inp[0, 2], (b_val / 255.0 - 0.406) / 0.225, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
