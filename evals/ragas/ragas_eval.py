import json
import os
import math
import sys
import traceback
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

from pathlib import Path
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    AnswerRelevancy,
    faithfulness,
    context_precision,
    context_recall
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


def sanitize_for_json(obj):
    """Recursively sanitize a value so it can be safely serialized to JSON."""
    # Handle float edge cases
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    # Handle numpy arrays — convert to list first
    elif hasattr(obj, "__iter__") and hasattr(obj, "__len__") and not isinstance(obj, (str, bytes)):
        import numpy as np
        if isinstance(obj, np.ndarray):
            obj = obj.tolist()
        if isinstance(obj, (list, tuple)):
            return [sanitize_for_json(v) for v in obj]
        return obj
    # Handle pandas Series
    elif hasattr(obj, "tolist") and callable(obj.tolist):
        try:
            return sanitize_for_json(obj.tolist())
        except Exception:
            pass
    # Handle pandas DataFrame
    elif hasattr(obj, "to_dict") and callable(obj.to_dict):
        try:
            return sanitize_for_json(obj.to_dict())
        except Exception:
            pass
    # Handle dict
    elif isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    # Handle list/tuple
    elif isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    # Handle numpy scalar (e.g. np.float64)
    elif hasattr(obj, "item") and callable(obj.item):
        try:
            val = obj.item()
            if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                return None
            return val
        except Exception:
            pass
    return obj


def run_ragas_evaluation():
    results_path = Path("eval_results.json")
    if not results_path.exists():
        logger.error(f"eval_results.json not found at {results_path}. Please run eval.py first.")
        sys.exit(1)

    try:
        with open(results_path, "r") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to decode eval_results.json: {e}")
        sys.exit(1)
    except OSError as e:
        logger.error(f"Failed to open eval_results.json: {e}")
        sys.exit(1)

    if not data:
        logger.error("No data found in eval_results.json.")
        sys.exit(1)

    questions = []
    answers = []
    contexts = []
    ground_truths = []

    skipped = 0
    for i, item in enumerate(data):
        # KeyError guards — validate required fields
        question = item.get("question")
        answer = item.get("answer")
        ctx = item.get("contexts")
        reference = item.get("referenceAnswer")

        if not question:
            logger.warning(f"Skipping item {i}: missing or falsy 'question'.")
            skipped += 1
            continue
        if not answer:
            logger.warning(f"Skipping item {i}: missing or falsy 'answer'.")
            skipped += 1
            continue
        if not reference:
            logger.warning(f"Skipping item {i}: missing or falsy 'referenceAnswer'.")
            skipped += 1
            continue
        # Empty contexts check
        if not ctx:
            logger.warning(f"Skipping item {i}: 'contexts' is empty or missing.")
            skipped += 1
            continue

        questions.append(question)
        answers.append(answer)
        contexts.append(ctx)
        ground_truths.append(reference)

    if not questions:
        logger.error("No valid items found in eval_results.json after validation.")
        sys.exit(1)

    logger.info(f"Loaded {len(questions)} valid evaluation items ({skipped} skipped).")

    dataset_dict = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }

    eval_dataset = Dataset.from_dict(dataset_dict)

    gen_api_key = os.environ.get("GENERATOR_API_KEY")
    gen_base_url = os.environ.get("GENERATOR_BASE_URL")
    gen_model = os.environ.get("GENERATOR_MODEL")

    if not gen_api_key or not gen_base_url or not gen_model:
        logger.error("Missing required GENERATOR config (GENERATOR_API_KEY, GENERATOR_BASE_URL, GENERATOR_MODEL).")
        sys.exit(1)

    logger.info(f"Initializing Generator LLM ({gen_model})...")
    llm = ChatOpenAI(
        model=gen_model,
        api_key=gen_api_key,
        base_url=gen_base_url,
        max_retries=3
    )

    metrics = [
        faithfulness,
        context_precision,
        context_recall
    ]

    enable_relevancy = os.environ.get("RAGAS_ENABLE_ANSWER_RELEVANCY", "").lower() == "true"

    # Safe integer parsing for strictness
    try:
        relevancy_strictness = int(os.environ.get("RAGAS_ANSWER_RELEVANCY_STRICTNESS", "1"))
    except ValueError:
        logger.warning(
            f"Invalid RAGAS_ANSWER_RELEVANCY_STRICTNESS value "
            f"'{os.environ.get('RAGAS_ANSWER_RELEVANCY_STRICTNESS')}', defaulting to 1."
        )
        relevancy_strictness = 1

    emb_api_key = os.environ.get("EMBEDDING_API_KEY")
    emb_base_url = os.environ.get("EMBEDDING_BASE_URL")
    emb_model = os.environ.get("EMBEDDING_MODEL")

    embeddings = None
    if enable_relevancy:
        if emb_api_key and emb_base_url and emb_model:
            logger.info(f"Initializing Embedding model ({emb_model})...")
            try:
                embeddings = OpenAIEmbeddings(
                    model=emb_model,
                    api_key=emb_api_key,
                    base_url=emb_base_url
                )
                metrics.append(AnswerRelevancy(strictness=relevancy_strictness, llm=llm, embeddings=embeddings))
            except Exception as e:
                logger.warning(
                    f"Failed to initialize OpenAIEmbeddings: {e}. "
                    f"Skipping answer_relevancy metric."
                )
                enable_relevancy = False
        else:
            logger.warning(
                "RAGAS_ENABLE_ANSWER_RELEVANCY is true but EMBEDDING_* envs are incomplete. "
                "Skipping answer_relevancy."
            )

    logger.info("Running RAGAS evaluation...")

    try:
        logger.info("Successfully initialized Ragas metrics!")

        # Run evaluation — try with max_workers first, fall back without it
        logger.info("\n--- Running Ragas Evaluation ---")
        try:
            results = evaluate(
                eval_dataset,
                metrics=metrics,
                llm=llm,
                embeddings=embeddings,
                max_workers=2
            )
        except TypeError as e:
            if "max_workers" in str(e):
                logger.warning(
                    "evaluate() does not accept max_workers (RAGAS < 0.1?). Retrying without it."
                )
                results = evaluate(
                    eval_dataset,
                    metrics=metrics,
                    llm=llm,
                    embeddings=embeddings
                )
            else:
                raise

        logger.info("\n--- RAGAS Evaluation Results ---")
        logger.info(str(results))

        export_path = Path("ragas_scores.json")

        # Robust fallback chain for result serialization
        if isinstance(results, dict):
            results_dict = results
        else:
            try:
                results_dict = results.to_pandas().to_dict(orient="records")
            except Exception:
                try:
                    results_dict = dict(results)
                except Exception:
                    # Last resort: extract scores manually from the result object
                    logger.warning(
                        "Standard serialization failed. Attempting manual extraction from result object."
                    )
                    try:
                        scores = getattr(results, "scores", None)
                        if scores is not None:
                            try:
                                results_dict = scores.to_pandas().to_dict(orient="records")
                            except Exception:
                                results_dict = dict(scores)
                        else:
                            results_dict = {"raw": str(results)}
                    except Exception:
                        results_dict = {"raw": str(results)}

        # Normalize NaN/Inf to None for JSON using the robust sanitizer
        clean_results = sanitize_for_json(results_dict)

        with open(export_path, "w") as f:
            json.dump(clean_results, f, indent=2, allow_nan=False)
        logger.info(f"Detailed results saved to {export_path.absolute()}")

    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    run_ragas_evaluation()