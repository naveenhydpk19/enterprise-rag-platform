"""
Evaluation pipeline using Ragas for RAG quality measurement.
Tracks faithfulness, answer relevance, and context precision.
"""

from typing import List, Dict, Any
from dataclasses import dataclass, field
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
import pandas as pd
import json
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class EvalSample:
    question: str
    answer: str
    contexts: List[str]
    ground_truth: str = ""


@dataclass
class EvalReport:
    run_id: str
    timestamp: str
    scores: Dict[str, float] = field(default_factory=dict)
    sample_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "scores": self.scores,
            "sample_count": self.sample_count,
            "metadata": self.metadata,
        }

    def passed(self, thresholds: Dict[str, float]) -> bool:
        for metric, threshold in thresholds.items():
            if self.scores.get(metric, 0.0) < threshold:
                logger.warning(
                    f"Metric '{metric}' failed: {self.scores.get(metric):.3f} < {threshold}"
                )
                return False
        return True


class RAGEvaluator:
    """
    Runs Ragas-based evaluation on RAG pipeline outputs.
    Supports thresholded pass/fail gating for CI/CD integration.
    """

    DEFAULT_THRESHOLDS = {
        "faithfulness": 0.80,
        "answer_relevancy": 0.75,
        "context_precision": 0.70,
    }

    def __init__(
        self,
        output_dir: str = "eval_reports",
        thresholds: Dict[str, float] = None,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.thresholds = thresholds or self.DEFAULT_THRESHOLDS

    def evaluate(
        self,
        samples: List[EvalSample],
        run_id: str = None,
        metadata: Dict[str, Any] = None,
    ) -> EvalReport:
        run_id = run_id or datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        logger.info(f"Starting Ragas evaluation: run_id={run_id}, samples={len(samples)}")

        dataset = Dataset.from_dict(
            {
                "question": [s.question for s in samples],
                "answer": [s.answer for s in samples],
                "contexts": [s.contexts for s in samples],
                "ground_truth": [s.ground_truth for s in samples],
            }
        )

        results = evaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            ],
        )

        scores = {
            "faithfulness": float(results["faithfulness"]),
            "answer_relevancy": float(results["answer_relevancy"]),
            "context_precision": float(results["context_precision"]),
            "context_recall": float(results["context_recall"]),
        }

        report = EvalReport(
            run_id=run_id,
            timestamp=datetime.utcnow().isoformat(),
            scores=scores,
            sample_count=len(samples),
            metadata=metadata or {},
        )

        self._save_report(report)
        self._log_scores(report)
        return report

    def _save_report(self, report: EvalReport) -> None:
        path = self.output_dir / f"{report.run_id}.json"
        with open(path, "w") as f:
            json.dump(report.to_dict(), f, indent=2)
        logger.info(f"Saved eval report: {path}")

    def _log_scores(self, report: EvalReport) -> None:
        logger.info(f"Eval results for run '{report.run_id}':")
        for metric, score in report.scores.items():
            threshold = self.thresholds.get(metric, 0.0)
            status = "PASS" if score >= threshold else "FAIL"
            logger.info(f"  {metric:<25} {score:.4f}  [{status}]")

    def gate(self, report: EvalReport) -> bool:
        """Return True if all metrics pass thresholds. Use in CI/CD gates."""
        return report.passed(self.thresholds)
