import json
import asyncio
import argparse
import httpx
import os
import random
import sys
import logging
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
from pathlib import Path

# Configure logging — override with level env var if desired
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

# Load .env file if present
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent.parent / ".env")
except ImportError:
    pass

# Provide a fallback if 'datasets' is not installed yet
try:
    from datasets import load_dataset, Dataset
except ImportError:
    print("Please install datasets: rtk uv pip install datasets")
    sys.exit(1)

from unittest.mock import MagicMock
# Mock out the missing module in newer langchain_community
sys.modules['langchain_community.chat_models.vertexai'] = MagicMock()
sys.modules['langchain_community.chat_models.vertexai'].ChatVertexAI = MagicMock()

try:
    from ragas import evaluate
    from ragas.metrics import faithfulness, context_precision, context_recall, answer_correctness
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
except ImportError as e:
    print(f"Please install ragas and langchain-openai. Error: {e}")
    sys.exit(1)

async def index_ragbench_docs(api_url: str, collection_id: str, api_key: str, documents: list, skip_ingest: bool = False):
    """Ingests documents and builds the graph for LazyGraphRAG under a specific collection."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    async with httpx.AsyncClient(base_url=api_url, headers=headers, timeout=60.0) as client:
        if skip_ingest:
            logger.info("Skipping document ingestion and graph building (--skip-ingest flag used).")
            return

        # Check if collection already exists and has documents
        try:
            status_resp = await client.get(f"/v1/collections/{collection_id}/status?tenant_id=eval-tenant")
            if status_resp.status_code == 200:
                status_data = status_resp.json()
                if status_data.get("documentCount", 0) > 0:
                    logger.info("Collection %s already contains %d documents. Skipping ingestion phase.",
                                collection_id, status_data["documentCount"])
                    return
        except Exception as e:
            logger.warning("Failed to check collection status: %s", e)

        # Prepare all ingestion tasks
        async def index_doc(idx: int, doc_text: str):
            source_id = f"ragbench-doc-{idx}"
            resp = await client.post("/v1/sources/index", json={
                "tenantId": "eval-tenant",
                "collectionId": collection_id,
                "sourceId": source_id,
                "sourceType": "text",
                "documentName": f"ragbench_doc_{idx}.txt",
                "content": doc_text,
                "contentUri": None,
                "contentMetadata": {}
            }, timeout=60.0)
            if resp.status_code != 200:
                logger.warning("Failed to index doc %d: %s", idx, resp.text)
            else:
                logger.debug("Successfully indexed document %d/%d", idx, len(documents))

        # Execute in batches to avoid overwhelming the server
        batch_size = 5
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i+batch_size]
            tasks = [index_doc(i + j, doc) for j, doc in enumerate(batch)]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for r in results:
                if isinstance(r, Exception):
                    logger.warning("Indexing task failed: %s", r)
            logger.info("Batch %d completed.", i//batch_size + 1)

        logger.info("Building Graph for collection %s...", collection_id)
        resp = await client.post("/v1/collections/build-graph", json={
            "collectionId": collection_id
        }, timeout=300.0)

        if resp.status_code != 200:
            logger.error("Failed to build graph: %s", resp.text)
        else:
            data = resp.json()
            logger.info("Graph built successfully! Cooccurrences: %s, Communities: %s",
                        data.get("cooccurrenceCount"), data.get("communityCount"))

async def gather_ragbench_data(topic: str, num_samples: int, budget: str, skip_ingest: bool = False):
    logger.info("--- RAGBench Benchmark Evaluator (Topic: %s, Budget: %s) ---", topic, budget)
    api_url = "http://localhost:8000"
    api_key = os.environ.get("LGS_API_KEY", "local-dev-key")
    collection_id = f"ragbench_{topic}_eval"

    logger.info("Loading dataset 'galileo-ai/ragbench' for topic '%s'...", topic)
    try:
        ds = load_dataset("galileo-ai/ragbench", topic, split="test")
    except Exception as e:
        logger.error("Failed to load dataset: %s", e)
        sys.exit(1)

    total_available = len(ds)
    logger.info("Dataset loaded. Total available test samples: %d", total_available)

    # Sample data
    if num_samples < total_available:
        # random seed for reproducibility
        random.seed(42)
        indices = random.sample(range(total_available), num_samples)
        sampled_ds = ds.select(indices)
    else:
        sampled_ds = ds
        num_samples = total_available

    logger.info("Selected %d samples for evaluation.", num_samples)

    # Analyze columns to find context and questions
    columns = sampled_ds.column_names
    logger.info("Dataset columns: %s", columns)

    # Determine content column name with fallbacks
    content_col = None
    for candidate in ["documents", "passage", "ctx", "context", "document", "source"]:
        if candidate in columns:
            content_col = candidate
            break
    if content_col is None:
        logger.warning("No recognized content column found in dataset. Tried: documents, passage, ctx, context, document, source")
        content_col = "documents"
    logger.info("Using content column: %s", content_col)

    # In RAGBench, usually 'question' contains the query, and 'documents' contains context.
    # We will gather all documents to ingest first.
    # We do a preliminary check on the first row:
    sample_row = sampled_ds[0]

    # Depending on the exact schema of ragbench, we extract documents.
    # Let's write a generic extractor based on common column names.
    all_docs = set()
    questions_and_answers = []

    for row in sampled_ds:
        q = row.get("question", row.get("query", ""))
        # 'documents' might be a list of strings or list of dicts
        docs = row.get(content_col, [])
        if isinstance(docs, str):
            if docs.strip():
                all_docs.add(docs)
        elif isinstance(docs, list):
            for d in docs:
                if isinstance(d, str):
                    if d.strip():
                        all_docs.add(d)
                elif isinstance(d, dict) and "text" in d:
                    all_docs.add(d["text"])
                elif isinstance(d, dict) and "content" in d:
                    all_docs.add(d["content"])

        gt = row.get("response", "")
        questions_and_answers.append({
            "question": q,
            "ground_truth": gt
        })

    if not all_docs:
        logger.error("No documents extracted from dataset — cannot proceed with indexing.")
        sys.exit(1)

    logger.info("Found %d unique documents across the %d samples.", len(all_docs), num_samples)

    # Indexing Phase
    await index_ragbench_docs(api_url, collection_id, api_key, list(all_docs), skip_ingest)

    # Query Phase
    results = []
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    logger.info("--- Starting Query Phase ---")
    async with httpx.AsyncClient(base_url=api_url, headers=headers, timeout=300.0) as client:
        semaphore = asyncio.Semaphore(5)

        async def process_query(idx, qa):
            q = qa["question"]
            logger.debug("[%d/%d] Query started: %s", idx+1, num_samples, q[:60])
            retrieval_mode = "hybrid" if budget == "hybrid" else f"graph_{budget}"

            async with semaphore:
                resp = await client.post("/v1/query", json={
                    "tenantId": "eval-tenant",
                    "collectionId": collection_id,
                    "query": q,
                    "topK": 5,
                    "budgetPreset": budget if budget != "hybrid" else "lite",
                    "retrievalMode": retrieval_mode
                })

            if resp.status_code != 200:
                logger.warning("[%d/%d] Error querying: %s", idx+1, num_samples, resp.text)
                return None

            data = resp.json()
            answer = data.get("answer", "")
            contexts = [ctx.get("content", "") for ctx in data.get("contexts", [])]

            logger.debug("[%d/%d] Finished query successfully.", idx+1, num_samples)

            return {
                "question": q,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": qa["ground_truth"]
            }

        tasks = [process_query(idx, qa) for idx, qa in enumerate(questions_and_answers)]
        query_results = await asyncio.gather(*tasks)

        for res in query_results:
            if res:
                results.append(res)

    # Save raw results
    output_file = Path(__file__).parent / f"ragbench_{topic}_results.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    logger.info("Raw results saved to %s", output_file.absolute())
    return results, num_samples

def main():
    parser = argparse.ArgumentParser(description="Run RAGBench evaluation on LazyGraphRAG")
    parser.add_argument("--topic", type=str, default="covidqa", help="Topical subset of RAGBench (e.g. covidqa, finqa, techqa)")
    parser.add_argument("--samples", type=int, default=10, help="Number of random samples to evaluate")
    parser.add_argument("--budget", type=str, default="lite", help="Budget preset: lite, balanced, deep, or hybrid")
    parser.add_argument("--skip-ingest", action="store_true", help="Skip document ingestion and graph building phase")
    args = parser.parse_args()

    results, num_samples = asyncio.run(gather_ragbench_data(args.topic, args.samples, args.budget, args.skip_ingest))

    if not results:
        print("No results to evaluate.")
        return

    # Ragas Evaluation
    print("\n--- Running Ragas Evaluation on RAGBench Results ---")

    # Validate required env vars before initializing LLMs
    missing_keys = []
    for key in ["GENERATOR_API_KEY", "GENERATOR_BASE_URL", "GENERATOR_MODEL"]:
        val = os.environ.get(key)
        if not val or not val.strip():
            missing_keys.append(key)

    if missing_keys:
        print(
            f"ERROR: Missing or empty required environment variables: {missing_keys}\n"
            "Please set GENERATOR_API_KEY, GENERATOR_BASE_URL, and GENERATOR_MODEL before running evaluation.",
            file=sys.stderr
        )
        sys.exit(1)

    # Initialize Generator and Embeddings for Ragas
    generator_llm = ChatOpenAI(
        model=os.environ.get("GENERATOR_MODEL"),
        api_key=os.environ.get("GENERATOR_API_KEY"),
        base_url=os.environ.get("GENERATOR_BASE_URL"),
        max_retries=3
    )

    # Embeddings can use local defaults but still warn if key is missing
    embedding_api_key = os.environ.get("EMBEDDING_API_KEY", "local")
    embedding_base_url = os.environ.get("EMBEDDING_BASE_URL", "http://localhost:8766/v1")
    embedding_model = os.environ.get("EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B")

    embeddings = OpenAIEmbeddings(
        model=embedding_model,
        base_url=embedding_base_url,
        api_key=embedding_api_key,
        max_retries=3
    )

    eval_dataset = Dataset.from_list(results)

    # Base metrics that don't require heavy relevancy checking
    metrics = [faithfulness]

    # Check flag from .env.eval
    enable_relevancy = os.environ.get("RAGAS_ENABLE_ANSWER_RELEVANCY", "false").lower() == "true"

    if enable_relevancy:
        # Include relevancy metrics if flag is true
        metrics.extend([context_precision, context_recall, answer_correctness])
        logger.info("Relevancy metrics (context_precision, context_recall, answer_correctness) are ENABLED.")
    else:
        logger.info("Relevancy metrics are DISABLED via RAGAS_ENABLE_ANSWER_RELEVANCY flag.")

    # Run evaluation with limited workers to avoid OOM
    try:
        scores = evaluate(eval_dataset, metrics=metrics, llm=generator_llm, embeddings=embeddings, max_workers=2)
    except TypeError:
        # Fallback if max_workers is not supported in this version
        scores = evaluate(eval_dataset, metrics=metrics, llm=generator_llm, embeddings=embeddings)

    print(f"\n--- FINAL RAGBENCH EVALUATION SCORES ---")
    print(f"Total Dataset Evaluated: {num_samples} samples from {args.topic}")
    print(scores)

    # Save scores with robust serialization fallback chain
    score_file = Path(__file__).parent / f"ragbench_{args.topic}_{args.budget}_scores.json"
    try:
        results_dict = scores.to_pandas().to_dict()
    except Exception:
        try:
            results_dict = dict(scores)
        except Exception:
            try:
                results_dict = {k: getattr(scores, k, None) for k in ["faithfulness", "context_precision", "context_recall", "answer_correctness"]}
            except Exception:
                results_dict = {"raw": str(scores)}

    with open(score_file, "w") as f:
        json.dump(results_dict, f, indent=2)
    print(f"Scores saved to {score_file}")

if __name__ == "__main__":
    main()