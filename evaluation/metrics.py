from dataclasses import dataclass
from typing import List

import structlog

log = structlog.get_logger()


@dataclass
class RAGASResult:
    faithfulness: float
    answer_relevance: float
    context_precision: float
    strategy: str


class RAGASEvaluator:
    def evaluate(
        self,
        questions: List[str],
        answers: List[str],
        contexts: List[List[str]],
        ground_truths: List[str],
        strategy: str,
    ) -> RAGASResult:
        from ragas import evaluate as ragas_evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision
        from datasets import Dataset

        dataset = Dataset.from_dict({
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        })

        scores = ragas_evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_precision],
        )

        result = RAGASResult(
            faithfulness=float(scores["faithfulness"]),
            answer_relevance=float(scores["answer_relevancy"]),
            context_precision=float(scores["context_precision"]),
            strategy=strategy,
        )
        log.info(
            "ragas_evaluation_complete",
            strategy=strategy,
            faithfulness=round(result.faithfulness, 3),
            answer_relevance=round(result.answer_relevance, 3),
            context_precision=round(result.context_precision, 3),
        )
        return result
