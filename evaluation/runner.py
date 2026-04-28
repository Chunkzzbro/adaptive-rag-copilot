import json
from pathlib import Path
from typing import List

import structlog

from .metrics import RAGASEvaluator, RAGASResult

log = structlog.get_logger()

TEST_SET_PATH = Path("data/test_set/test_set.json")


class EvaluationRunner:
    def __init__(self):
        self.evaluator = RAGASEvaluator()

    def load_test_set(self) -> List[dict]:
        with open(TEST_SET_PATH) as f:
            return json.load(f)

    def run(self, pipeline, strategy_name: str) -> RAGASResult:
        test_cases = self.load_test_set()
        questions, answers, contexts, ground_truths = [], [], [], []

        for case in test_cases:
            response = pipeline.query(case["question"])
            questions.append(case["question"])
            answers.append(response["answer"])
            contexts.append([c["text"] for c in response["sources"]])
            ground_truths.append(case["ground_truth"])

        result = self.evaluator.evaluate(questions, answers, contexts, ground_truths, strategy_name)
        log.info(
            "evaluation_complete",
            strategy=strategy_name,
            faithfulness=result.faithfulness,
            answer_relevance=result.answer_relevance,
            context_precision=result.context_precision,
        )
        return result

    def run_all_strategies(self, pipelines: dict) -> List[RAGASResult]:
        return [self.run(pipeline, name) for name, pipeline in pipelines.items()]

    def print_benchmark_table(self, results: List[RAGASResult]) -> None:
        header = (
            f"{'Strategy':<20} {'Faithfulness':>14} "
            f"{'Answer Relevance':>17} {'Context Precision':>18}"
        )
        divider = "=" * len(header)
        print(f"\n{divider}")
        print(header)
        print("-" * len(header))
        for r in results:
            print(
                f"{r.strategy:<20} {r.faithfulness:>14.3f} "
                f"{r.answer_relevance:>17.3f} {r.context_precision:>18.3f}"
            )
        print(f"{divider}\n")
