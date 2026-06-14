import unittest

from lung_rag_diagnosis.rag import EvidenceRetriever
from lung_rag_diagnosis.report import DISCLAIMER, build_local_report
from lung_rag_diagnosis.schemas import EvidenceChunk, PredictionResult


class RAGAndReportTests(unittest.TestCase):
    def test_lexical_retrieval_prefers_predicted_disease(self):
        chunks = [
            EvidenceChunk(
                disease="COPD",
                source_title="COPD source",
                source_url="https://example.test/copd",
                source_type="test",
                text="COPD can involve chronic cough wheezing mucus and airflow obstruction.",
                chunk_id="copd-1",
            ),
            EvidenceChunk(
                disease="Pneumonia",
                source_title="Pneumonia source",
                source_url="https://example.test/pneumonia",
                source_type="test",
                text="Pneumonia can involve fever cough chest pain and lung infection.",
                chunk_id="pneumonia-1",
            ),
        ]
        retriever = EvidenceRetriever(chunks=chunks)
        results = retriever.search("wheezing airflow obstruction", predicted_disease="COPD", top_k=1)
        self.assertEqual(results[0].disease, "COPD")
        self.assertGreater(results[0].similarity_score, 0)

    def test_local_report_keeps_decision_support_disclaimer(self):
        prediction = PredictionResult(
            predicted_disease="COPD",
            confidence=0.89,
            class_probabilities={"COPD": 0.89, "Healthy": 0.11},
            segment_predictions=[],
            audio_features={
                "duration_seconds": 5.0,
                "segment_count": 1,
                "rms_energy": 0.14,
                "peak_amplitude": 1.0,
                "dominant_frequency_hz": 182.5,
            },
            attention_summary={"top_mfcc_indices": [2, 5, 8]},
            model_checkpoint="best_model_fold_6.pth",
        )
        evidence = [
            EvidenceChunk(
                disease="COPD",
                source_title="COPD source",
                source_url="https://example.test/copd",
                source_type="test",
                text="COPD context.",
                similarity_score=0.9,
            )
        ]
        report = build_local_report(prediction, evidence)
        self.assertEqual(report.prediction, "COPD")
        self.assertIn("spirometry", report.recommended_next_step.lower())
        self.assertEqual(report.disclaimer, DISCLAIMER)
        self.assertIn("not confirmation", report.narrative)


if __name__ == "__main__":
    unittest.main()
