import json
import asyncio
import logging
import sys
from pathlib import Path
from typing import List, Dict, Any

import httpx

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

MAX_RETRIES = 3
BACKOFF_FACTOR = 2
INITIAL_BACKOFF = 1.0


async def _retry_request(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    **kwargs,
) -> httpx.Response:
    """Make an HTTP request with exponential backoff retry logic.

    Retries on TimeoutException, ConnectError, and 5xx HTTPStatusError.
    Does NOT retry 4xx errors.
    """
    backoff = INITIAL_BACKOFF
    last_exc: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = await client.request(method, url, **kwargs)
            if resp.status_code < 500:
                # 4xx and 2xx — do not retry
                return resp
            # 5xx — treat as retryable
            logger.warning(
                "HTTP %s on attempt %d/%d for %s: %s",
                resp.status_code,
                attempt,
                MAX_RETRIES,
                url,
                resp.text[:200],
            )
            last_exc = httpx.HTTPStatusError(
                f"HTTP {resp.status_code}",
                request=resp.request,
                response=resp,
            )
        except (httpx.TimeoutException, httpx.ConnectError) as e:
            logger.warning(
                "%s on attempt %d/%d for %s",
                type(e).__name__,
                attempt,
                MAX_RETRIES,
                url,
            )
            last_exc = e
        except httpx.HTTPStatusError as e:
            if e.response.status_code < 500:
                # Non-retryable 4xx — return immediately
                return e.response
            last_exc = e

        if attempt < MAX_RETRIES:
            logger.info("Retrying in %.1fs (attempt %d/%d)", backoff, attempt + 1, MAX_RETRIES)
            await asyncio.sleep(backoff)
            backoff *= BACKOFF_FACTOR

    # All retries exhausted
    raise last_exc if last_exc else RuntimeError(f"Unreachable: retry loop exited for {url}")


async def index_fixtures(
    api_url: str,
    collection_id: str,
    golden_set_path: Path,
    api_key: str,
) -> int:
    """Index source fixtures into the target collection.

    Returns the number of fixtures that failed to index.
    """
    try:
        with open(golden_set_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)
    except FileNotFoundError:
        logger.error("Golden set not found: %s", golden_set_path)
        sys.exit(1)
    except PermissionError:
        logger.error("Permission denied reading golden set: %s", golden_set_path)
        sys.exit(1)
    except UnicodeDecodeError:
        logger.error("Golden set is not valid UTF-8: %s", golden_set_path)
        sys.exit(1)
    except IsADirectoryError:
        logger.error("Golden set path is a directory, expected file: %s", golden_set_path)
        sys.exit(1)
    except json.JSONDecodeError as e:
        logger.error("Invalid JSON in golden set %s: %s", golden_set_path, e)
        sys.exit(1)

    fixtures_dir = golden_set_path.parent
    sources_indexed: set[str] = set()
    index_failures = 0

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    async with httpx.AsyncClient(base_url=api_url, headers=headers, timeout=60.0) as client:
        for item in dataset:
            source_files: list[str] = item.get("sourceFixtures", []) if isinstance(item, dict) else []
            if isinstance(item, dict) and item.get("sourceFixture"):
                sf = item["sourceFixture"]
                if sf not in source_files:
                    source_files.append(sf)

            for source_file in source_files:
                if source_file in sources_indexed:
                    continue

                file_path = fixtures_dir / source_file
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        content = f.read()
                except FileNotFoundError:
                    logger.warning("Fixture file not found, skipping: %s", file_path)
                    index_failures += 1
                    continue
                except PermissionError:
                    logger.warning("Permission denied reading fixture, skipping: %s", file_path)
                    index_failures += 1
                    continue
                except UnicodeDecodeError:
                    logger.warning("Fixture file is not valid UTF-8, skipping: %s", file_path)
                    index_failures += 1
                    continue
                except IsADirectoryError:
                    logger.warning("Fixture path is a directory, expected file: %s", file_path)
                    index_failures += 1
                    continue

                logger.info("Indexing fixture: %s", source_file)
                try:
                    resp = await _retry_request(
                        client,
                        "POST",
                        "/v1/sources/index",
                        json={
                            "tenantId": "eval-tenant",
                            "collectionId": collection_id,
                            "sourceId": f"fixture-{source_file}",
                            "sourceType": "markdown" if source_file.endswith(".md") else "text",
                            "documentName": source_file,
                            "content": content,
                            "contentUri": None,
                            "contentMetadata": {},
                        },
                    )
                    if resp.status_code == 200:
                        sources_indexed.add(source_file)
                    else:
                        logger.error("Failed to index %s: %s", source_file, resp.text[:200])
                        index_failures += 1
                except Exception as e:
                    logger.error("Exception indexing %s: %s", source_file, e)
                    index_failures += 1

    return index_failures


async def run_eval(
    api_url: str,
    collection_id: str,
    golden_set_path: Path,
    api_key: str = "",
) -> int:
    """Run evaluation against the target API.

    Returns the number of queries that failed.
    """
    logger.info("--- Starting Eval ---")

    index_failures = await index_fixtures(api_url, collection_id, golden_set_path, api_key)

    try:
        with open(golden_set_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)
    except FileNotFoundError:
        logger.error("Golden set not found: %s", golden_set_path)
        sys.exit(1)
    except PermissionError:
        logger.error("Permission denied reading golden set: %s", golden_set_path)
        sys.exit(1)
    except UnicodeDecodeError:
        logger.error("Golden set is not valid UTF-8: %s", golden_set_path)
        sys.exit(1)
    except IsADirectoryError:
        logger.error("Golden set path is a directory, expected file: %s", golden_set_path)
        sys.exit(1)
    except json.JSONDecodeError as e:
        logger.error("Invalid JSON in golden set %s: %s", golden_set_path, e)
        sys.exit(1)

    results: List[Dict[str, Any]] = []
    mrr_sum = 0.0
    hit_at_k_sum = 0
    total = len(dataset)
    k = 8
    query_failures = 0

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    async with httpx.AsyncClient(base_url=api_url, headers=headers, timeout=60.0) as client:
        for item in dataset:
            if not isinstance(item, dict):
                logger.warning("Skipping malformed dataset entry (not a dict): %s", item)
                query_failures += 1
                continue

            question = item.get("question")
            if not question:
                logger.warning("Skipping dataset entry with missing 'question': %s", item)
                query_failures += 1
                continue

            reference_answer = item.get("referenceAnswer", "")

            logger.info("Evaluating query: %s", question)

            try:
                resp = await _retry_request(
                    client,
                    "POST",
                    "/v1/query",
                    json={
                        "tenantId": "eval-tenant",
                        "collectionId": collection_id,
                        "query": question,
                        "topK": k,
                        "budgetPreset": "lite",
                    },
                )
            except Exception as e:
                logger.error("Error querying '%s': %s", question, e)
                query_failures += 1
                continue

            if resp.status_code != 200:
                logger.error("Error querying '%s': HTTP %s — %s", question, resp.status_code, resp.text[:200])
                query_failures += 1
                continue

            data = resp.json()
            contexts = data.get("contexts", [])
            answer = data.get("answer", "")

            # Metric: Hit@k and MRR based on expected hints
            expected_hints: List[str] = item.get("expectedChunkHints", [])
            hit = False
            reciprocal_rank = 0.0

            for idx, ctx in enumerate(contexts):
                content = ctx.get("content", "").lower()
                found = any(hint.lower() in content for hint in expected_hints)
                if found:
                    hit = True
                    reciprocal_rank = 1.0 / (idx + 1)
                    break

            if hit:
                hit_at_k_sum += 1
            mrr_sum += reciprocal_rank

            # Export format for RAGAS
            results.append({
                "question": question,
                "answer": answer,
                "contexts": [ctx.get("content", "") for ctx in contexts],
                "referenceAnswer": reference_answer,
            })

    logger.info("--- Eval Results ---")
    logger.info("Total queries: %d", total)
    if index_failures > 0:
        logger.warning("Fixtures failed to index: %d", index_failures)
    if query_failures > 0:
        logger.warning("Queries failed: %d", query_failures)

    if total > 0:
        logger.info("Hit@%d: %.2f", k, hit_at_k_sum / total)
        logger.info("MRR: %.2f", mrr_sum / total)
    else:
        logger.error("No valid queries to evaluate.")
        sys.exit(1)

    # If every single query failed, treat as critical
    if query_failures > 0 and query_failures == total:
        logger.error("All queries failed — exiting with error code.")
        sys.exit(1)

    export_path = Path("eval_results.json")
    try:
        with open(export_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        logger.info("Exported results to %s", export_path.absolute())
    except PermissionError:
        logger.error("Permission denied writing export file: %s", export_path)
        sys.exit(1)
    except IsADirectoryError:
        logger.error("Export path is a directory, expected file path: %s", export_path)
        sys.exit(1)

    return query_failures


if __name__ == "__main__":
    import os

    golden_path = Path("tests/fixtures/eval_golden_set.json")
    api_key = os.environ.get("LGS_API_KEY", "local-dev-key")
    asyncio.run(run_eval("http://localhost:8000", "eval_collection", golden_path, api_key))