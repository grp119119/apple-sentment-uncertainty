"""Unit & integrity tests for Task 5 isolated visual model comparison pipeline."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.models import AffectLabel
from affective.perception.contracts import PerceptionSource
from affective.perception.stream_coordinator import aggregate_visual_records
from affective.perception.visual_detector import VisualEmotionDetector
from ie_demo_pilot.task5_visual_model_comparison.mae_dfer_inference import (
    MAE_DFER_7_MAP,
    MAE_DFER_CLASSES,
    fill_missing_face_crops_nearest,
    partition_regions_pure_torch,
    preprocess_bgr_crops_to_mae_dfer,
)
from ie_demo_pilot.task5_visual_model_comparison.run_task5_comparison import (
    detect_largest_face_yunet,
    hash_face_crops,
    infer_hsemotion_from_detections,
)


class TestTask5Pipeline(unittest.TestCase):
    def test_region_partition_matches_explicit_nested_loop(self) -> None:
        torch.manual_seed(7)
        b, nt, t, nh, h, nw, w, c = 2, 4, 2, 2, 5, 1, 10, 5
        x = torch.randn(b, nt * t * nh * h * nw * w, c)
        fast = partition_regions_pure_torch(x, nt, t, nh, h, nw, w)
        ref = torch.zeros_like(fast)
        for bi in range(b):
            for i_nt in range(nt):
                for i_t in range(t):
                    for i_nh in range(nh):
                        for i_h in range(h):
                            for i_nw in range(nw):
                                for i_w in range(w):
                                    src = (((((i_nt * t + i_t) * nh + i_nh) * h + i_h) * nw + i_nw) * w + i_w)
                                    reg = (i_nt * nh + i_nh) * nw + i_nw
                                    loc = (i_t * h + i_h) * w + i_w
                                    ref[bi, reg, loc] = x[bi, src]
        self.assertEqual(float((fast - ref).abs().max().item()), 0.0)

    def test_mae_dfer_bgr_to_rgb_channel_order(self) -> None:
        # Pure OpenCV BGR Red = [0, 0, 255] -> RGB = [255, 0, 0]
        red_bgr = np.zeros((48, 48, 3), dtype=np.uint8)
        red_bgr[:, :, 2] = 255
        tensor = preprocess_bgr_crops_to_mae_dfer([red_bgr] * 16, img_size=160)
        self.assertEqual(tuple(tensor.shape), (1, 3, 16, 160, 160))
        self.assertAlmostEqual(float(tensor[0, 0, 0, 0, 0].item()), (1.0 - 0.485) / 0.229, places=5)
        self.assertAlmostEqual(float(tensor[0, 1, 0, 0, 0].item()), (0.0 - 0.456) / 0.224, places=5)
        self.assertAlmostEqual(float(tensor[0, 2, 0, 0, 0].item()), (0.0 - 0.406) / 0.225, places=5)

    def test_mae_dfer_official_7_class_mapping(self) -> None:
        self.assertEqual(
            MAE_DFER_CLASSES,
            ("Happy", "Sad", "Neutral", "Angry", "Surprise", "Disgust", "Fear"),
        )
        self.assertEqual(set(MAE_DFER_7_MAP.values()), set(AffectLabel))

    def test_missing_face_nearest_fill_and_zero_face_degrade(self) -> None:
        c2 = np.full((20, 20, 3), 2, dtype=np.uint8)
        c6 = np.full((20, 20, 3), 6, dtype=np.uint8)
        slots = [None, None, c2, None, None, None, c6, None]
        filled, missing, fmap = fill_missing_face_crops_nearest(slots)
        assert filled is not None
        self.assertEqual(missing, [0, 1, 3, 4, 5, 7])
        # Slot 4 is equidistant to 2 and 6 -> tie-break earlier frame (2)
        self.assertEqual(fmap, {0: 2, 1: 2, 3: 2, 4: 2, 5: 6, 7: 6})
        self.assertEqual(int(filled[4][0, 0, 0]), 2)
        self.assertEqual(int(filled[5][0, 0, 0]), 6)

        none_filled, all_miss, empty_map = fill_missing_face_crops_nearest([None] * 16)
        self.assertIsNone(none_filled)
        self.assertEqual(len(all_miss), 16)
        self.assertEqual(empty_map, {})

    def test_shared_crop_hsemotion_matches_production_analyze_image_exactly(self) -> None:
        # Use a real workspace frame from B08.mp4 to confirm 0.0 numerical drift vs VisualEmotionDetector.analyze_image
        import cv2

        clip = ROOT / "ie_demo_pilot" / "outputs" / "visual_audit" / "blind_review_kit" / "muted_videos_blind" / "B08.mp4"
        cap = cv2.VideoCapture(str(clip))
        ok, frame = cap.read()
        cap.release()
        self.assertTrue(ok and frame is not None)

        vd = VisualEmotionDetector()
        prod_rec = vd.analyze_image(frame, source=PerceptionSource.OFFLINE_DATASET)
        prod_agg = aggregate_visual_records([prod_rec], source=PerceptionSource.OFFLINE_DATASET)

        det = detect_largest_face_yunet(vd.detector, frame)
        self.assertTrue(det["detected"])
        shared_agg, meta = infer_hsemotion_from_detections(vd, [det], source=PerceptionSource.OFFLINE_DATASET)
        self.assertEqual(meta["valid_face_frames"], 1)
        self.assertEqual(shared_agg.signal_quality, prod_agg.signal_quality)
        for lbl in AffectLabel:
            self.assertAlmostEqual(shared_agg.mapped_scores[lbl], prod_agg.mapped_scores[lbl], places=7)

        # Hash determinism check
        self.assertEqual(hash_face_crops([det]), hash_face_crops([det]))


if __name__ == "__main__":
    unittest.main()
