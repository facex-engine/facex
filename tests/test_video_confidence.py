import unittest
from unittest.mock import Mock

import numpy as np

from facex.video import VideoEmbeddings


class VideoConfidenceTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((64, 128, 3), dtype=np.uint8)
        self.engine = Mock()
        self.engine.embed_landmarks.return_value = np.array([1.0])
        self.cache = VideoEmbeddings(self.engine)
        self.face = dict(track_id=1, bbox=(0, 0, 50, 50), keypoints=[], score=1.0)

    def test_endpoints_keep_their_refresh_policy(self):
        for frame, (score, refresh) in enumerate([(1, True), (1, False), (0, True)]):
            result = self.cache.update(self.rgb, frame, [dict(self.face, score=score)])
            self.assertEqual(result[0]["refreshed"], refresh)

    def test_invalid_score_allows_retry_without_inference(self):
        self.cache.update(self.rgb, 0, [self.face])
        other = dict(self.face, track_id=2, bbox=(64, 0, 114, 50))
        for score in (float("nan"), float("inf"), -float("inf"),
                      np.nextafter(0., -1.), np.nextafter(1., 2.)):
            with self.subTest(score=score):
                with self.assertRaisesRegex(ValueError, "score"):
                    self.cache.update(self.rgb, 1, [other, dict(self.face, score=score)])
                self.engine.embed_landmarks.assert_called_once()
        result = self.cache.update(self.rgb, 1, [self.face])
        self.assertFalse(result[0]["refreshed"])
        self.engine.embed_landmarks.assert_called_once()
