import importlib.util
import unittest


class AudioPreprocessingTests(unittest.TestCase):
    @unittest.skipIf(importlib.util.find_spec("numpy") is None, "numpy is not installed")
    def test_segment_signal_pads_short_recording(self):
        import numpy as np

        from lung_rag_diagnosis.audio import segment_signal

        samples = np.ones(1000, dtype=np.float32)
        segments = segment_signal(samples, sample_rate=1000, segment_duration_seconds=5)
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].shape[0], 5000)
        self.assertAlmostEqual(float(segments[0][0]), 1.0)
        self.assertAlmostEqual(float(segments[0][-1]), 0.0)

    @unittest.skipIf(importlib.util.find_spec("numpy") is None, "numpy is not installed")
    def test_pad_or_truncate_mfcc_target_shape(self):
        import numpy as np

        from lung_rag_diagnosis.audio import pad_or_truncate_mfcc

        mfcc = np.ones((50, 40), dtype=np.float32)
        resized = pad_or_truncate_mfcc(mfcc, n_mfcc=75, target_frames=75)
        self.assertEqual(resized.shape, (75, 75))
        self.assertAlmostEqual(float(resized[0, 0]), 1.0)
        self.assertAlmostEqual(float(resized[-1, -1]), 0.0)


if __name__ == "__main__":
    unittest.main()
