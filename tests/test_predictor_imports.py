import unittest

from lung_rag_diagnosis.config import CLASS_LABELS, ModelConfig
from lung_rag_diagnosis.predictor import summarize_attention


class PredictorImportTests(unittest.TestCase):
    def test_class_labels_match_trained_notebook_order(self):
        self.assertEqual(
            CLASS_LABELS,
            [
                "Asthma",
                "Bronchiectasis",
                "Bronchiolitis",
                "COPD",
                "Healthy",
                "LRTI",
                "Pneumonia",
                "URTI",
            ],
        )
        self.assertEqual(ModelConfig().input_size, 75)
        self.assertEqual(ModelConfig().hidden_size, 128)
        self.assertEqual(ModelConfig().num_layers, 3)

    def test_attention_summary_requires_numpy_when_used(self):
        try:
            summary = summarize_attention([[0.1, 0.8, 0.1]])
        except ImportError:
            self.skipTest("numpy is not installed")
        else:
            self.assertEqual(summary["top_mfcc_indices"][0], 1)


if __name__ == "__main__":
    unittest.main()
