"""
Evaluation harness using Ragas metrics.
Scores: faithfulness, answer_relevancy, context_precision, context_recall.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from src.retrieval.rag_chain import RAGPipeline

logger = logging.getLogger(__name__)

METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]

# Minimum acceptable scores for promotion gate
PROMOTION_THRESHOLDS = {
    "faithfulness": 0.85,
    "answer_relevancy": 0.80,
    "context_precision": 0.75,
    "context_recall": 0.70,
}


@dataclass
class EvalResult:
    scores: Dict[str, float] = field(default_factory=dict)
    passed: bool = False
    failures: List[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = ["=== Evaluation Results ==="]
        for metric, score in self.scores.items():
            threshold = PROMOTION_THRESHOLDS.get(metric, 0)
            status = "✅" if score >= threshold else "❌"
            lines.append(f"  {status} {metric}: {score:.4f} (min: {threshold})")
        lines.append(f"\nOverall: {'PASS ✅' if self.passed else 'FAIL ❌'}")
        if self.failures:
            lines.append("Failed metrics: " + ", ".join(self.failures))
        return "\n".join(lines)


class RagasEvaluator:
    def __init__(self, pipeline: RAGPipeline):
        self.pipeline = pipeline

    def evaluate_dataset(self, dataset_path: str) -> EvalResult:
        with open(dataset_path) as f:
            raw = json.load(f)

        questions = [item["question"] for item in raw]
        ground_truths = [item["ground_truth"] for item in raw]

        answers, contexts = [], []
        for q in questions:
            result = self.pipeline.query_with_sources(q)
            answers.append(result["answer"])
            contexts.append([s["content"] for s in result["sources"]])

        hf_dataset = Dataset.from_dict(
            {
                "question": questions,
                "answer": answers,
                "contexts": contexts,
                "ground_truth": ground_truths,
            }
        )

        logger.info("Running Ragas evaluation on %d samples...", len(questions))
        result = evaluate(hf_dataset, metrics=METRICS)
        scores = {str(k): float(v) for k, v in result.items()}

        failures = [
            m for m, s in scores.items()
            if s < PROMOTION_THRESHOLDS.get(m, 0)
        ]

        eval_result = EvalResult(
            scores=scores,
            passed=len(failures) == 0,
            failures=failures,
        )

        logger.info(eval_result.summary())
        return eval_result

    def save_results(self, result: EvalResult, output_path: str) -> None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(
                {"scores": result.scores, "passed": result.passed, "failures": result.failures},
                f,
                indent=2,
            )
        logger.info("Evaluation results saved to %s", output_path)
