"""Evaluate the RAG pipeline for different chunk_size / overlap / top_k settings.

Two kinds of metrics:
1. Retrieval (free, no API calls):
   - hit_rate@k: share of questions where a chunk from an expected page is
     in the top-k results.
   - MRR@k (mean reciprocal rank): 1/rank of the first correct chunk
     (1.0 = always ranked first, 0.5 = usually second...). Rewards ranking
     the right chunk HIGHER, not just somewhere in the top-k.
2. Answers (only with --answers; calls the LLM, uses free-tier quota):
   - answer_accuracy: answerable questions judged correct by an LLM judge (0/1).
   - refusal_accuracy: unanswerable questions where the bot correctly said
     it couldn't find the answer (no judge needed: we check the fixed sentence).

Each (chunk_size, overlap) pair re-ingests the documents into a temporary
user, which is deleted at the end, so your real data is never touched.

Usage (from the project root, database running):
    python -m eval.run_eval
    python -m eval.run_eval --chunk-sizes 128 256 --overlaps 0 32 --top-ks 1 3 5
    python -m eval.run_eval --answers --chunk-sizes 256 --overlaps 32 --top-ks 5
"""

import argparse
import csv
import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from itertools import product
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from app import embeddings, prompts, retrieval
from app.chat import generate_answer
from app.config import get_settings
from app.ingest import ingest_pdf
from app.llm import LLMClient, LLMError, get_llm

EVAL_DIR = Path(__file__).parent
MAX_CHUNK_SIZE = 500  # same limit as the app's settings (model reads 512 tokens)


# ------------------------------------------------------------------ data
@dataclass
class Question:
    id: str
    question: str
    language: str
    answerable: bool
    expected_answer: str | None
    expected_pages: list[int]
    filename: str | None


def load_questions(path: Path) -> list[Question]:
    """Read questions.json and check it is consistent.

    Raises:
        ValueError: duplicate ids, or an answerable question without pages/answer.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    questions = [Question(**q) for q in data["questions"]]
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate question ids in questions.json")
    for q in questions:
        if q.answerable and not (q.expected_pages and q.expected_answer):
            raise ValueError(f"{q.id}: answerable questions need expected_pages and expected_answer")
    return questions


# --------------------------------------------------------------- metrics
def first_hit_rank(results: list[retrieval.RetrievedChunk], q: Question) -> int | None:
    """1-based rank of the first retrieved chunk on an expected page, else None."""
    for rank, chunk in enumerate(results, start=1):
        right_file = q.filename is None or chunk.filename == q.filename
        if right_file and chunk.page_number in q.expected_pages:
            return rank
    return None


def hit_rate_at_k(ranks: list[int | None], k: int) -> float:
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr_at_k(ranks: list[int | None], k: int) -> float:
    return sum(1 / r for r in ranks if r is not None and r <= k) / len(ranks)


def ranks_by_language(questions: list[Question], ranks: list[int | None]) -> dict[str, list]:
    """Group ranks by question language: {"en": [...], "vi": [...]}."""
    groups: dict[str, list] = {"en": [], "vi": []}
    for q, r in zip(questions, ranks):
        groups.setdefault(q.language, []).append(r)
    return groups


# ------------------------------------------------------------------- LLM
def call_llm(fn: Callable[[], str], delay: float, retries: int = 3) -> str:
    """Call the LLM politely: wait `delay` s first (free-tier rate limits),
    and on a rate-limit error wait longer and try again."""
    for attempt in range(retries + 1):
        time.sleep(delay)
        try:
            return fn()
        except LLMError as exc:
            if "rate limit" not in str(exc).lower() or attempt == retries:
                raise
            wait = 30 * (attempt + 1)  # 30 s, 60 s, 90 s ("backoff")
            print(f"    rate limited, waiting {wait}s…")
            time.sleep(wait)
    raise AssertionError("unreachable")


def judge(llm: LLMClient, q: Question, answer: str, delay: float) -> tuple[int, str]:
    """Return (score 0/1, reason) for one answer."""
    if not q.answerable:
        # No judge needed: the right behaviour is the fixed "not found" sentence.
        ok = prompts.is_not_found(answer)
        return int(ok), "refused correctly" if ok else "answered instead of refusing"
    if prompts.is_not_found(answer):
        return 0, "said not found, but the answer is in the document"
    reply = call_llm(
        lambda: llm.generate(
            prompts.JUDGE_SYSTEM_PROMPT,
            prompts.build_judge_prompt(q.question, q.expected_answer or "", answer),
        ),
        delay,
    )
    score = prompts.parse_judge_verdict(reply)
    return (score if score is not None else 0), reply.strip()[:200]


# ------------------------------------------------------------- database
def create_eval_user(conn: psycopg.Connection) -> int:
    email = f"eval-{uuid.uuid4().hex[:8]}@example.com"
    row = conn.execute("INSERT INTO users (email) VALUES (%s) RETURNING id", (email,)).fetchone()
    conn.commit()
    return row["id"]


def ingest_docs(conn: psycopg.Connection, user_id: int, docs: list[Path],
                chunk_size: int, overlap: int) -> int:
    """Replace the eval user's documents with fresh ones chunked this way.
    Returns the total number of chunks."""
    conn.execute("DELETE FROM documents WHERE user_id = %s", (user_id,))
    total = 0
    for path in docs:
        doc = ingest_pdf(conn, user_id, path.name, path.read_bytes(), chunk_size, overlap)
        total += doc["num_chunks"]
    conn.commit()
    return total


# ---------------------------------------------------------------- output
def append_csv(path: Path, rows: list[dict]) -> None:
    """Append rows; write the header only when the file is new."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def print_table(rows: list[dict]) -> None:
    """Print results as a Markdown table (paste it into the README)."""
    cols = ["chunk_size", "overlap", "top_k", "num_chunks", "hit_rate", "hit_rate_en",
            "hit_rate_vi", "mrr", "answer_accuracy", "refusal_accuracy"]
    print("\n| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join("—" if r[c] == "" else str(r[c]) for c in cols) + " |")


# ------------------------------------------------------------------ main
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate retrieval and answers.")
    p.add_argument("--docs", type=Path, default=EVAL_DIR / "docs", help="folder of PDFs")
    p.add_argument("--questions", type=Path, default=EVAL_DIR / "questions.json")
    p.add_argument("--chunk-sizes", type=int, nargs="+", default=[64, 128, 256, 500])
    p.add_argument("--overlaps", type=int, nargs="+", default=[0, 32])
    p.add_argument("--top-ks", type=int, nargs="+", default=[1, 3, 5])
    p.add_argument("--answers", action="store_true",
                   help="also generate answers and judge them with the LLM (uses API quota)")
    p.add_argument("--delay", type=float, default=4.0,
                   help="seconds to wait before each LLM call (free-tier rate limits)")
    p.add_argument("--out", type=Path, default=EVAL_DIR / "results.csv")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    questions = load_questions(args.questions)
    answerable = [q for q in questions if q.answerable]
    docs = sorted(args.docs.glob("*.pdf"))
    if not docs:
        raise SystemExit(f"No PDFs found in {args.docs}")
    if max(args.chunk_sizes) > MAX_CHUNK_SIZE:
        raise SystemExit(f"chunk sizes must be <= {MAX_CHUNK_SIZE}")

    configs = [(c, o) for c, o in product(args.chunk_sizes, args.overlaps) if o < c]
    llm: LLMClient | None = None
    if args.answers:
        try:
            llm = get_llm()
        except LLMError as exc:
            raise SystemExit(f"--answers needs a working LLM: {exc}")
        calls = len(configs) * len(args.top_ks) * (len(questions) + len(answerable))
        print(f"--answers: up to {calls} LLM calls, about {calls * args.delay / 60:.0f}+ minutes.")

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    llm_name = settings.gemini_model if settings.llm_provider == "gemini" else settings.ollama_model
    print(f"Run {run_id}: {len(docs)} PDF(s), {len(questions)} questions, {len(configs)} chunk configs")

    conn = psycopg.connect(settings.database_url, row_factory=dict_row)
    register_vector(conn)
    user_id = create_eval_user(conn)
    rows: list[dict] = []
    details: list[dict] = []
    try:
        for chunk_size, overlap in configs:
            num_chunks = ingest_docs(conn, user_id, docs, chunk_size, overlap)
            print(f"\nchunk_size={chunk_size} overlap={overlap}: {num_chunks} chunks")

            # Retrieval: search ONCE at the largest k; smaller k are prefixes.
            max_k = max(args.top_ks)
            ranks = [
                first_hit_rank(
                    retrieval.search(conn, embeddings.embed_query(q.question), user_id, max_k), q
                )
                for q in answerable
            ]

            for k in sorted(args.top_ks):
                answer_acc = refusal_acc = ""
                if llm is not None:
                    scores: dict[str, int] = {}
                    for q in questions:
                        answer = call_llm(
                            lambda: generate_answer(conn, llm, q.question, user_id, k).text,
                            args.delay,
                        )
                        score, reason = judge(llm, q, answer, args.delay)
                        scores[q.id] = score
                        details.append({
                            "run_id": run_id, "chunk_size": chunk_size, "overlap": overlap,
                            "top_k": k, "id": q.id, "question": q.question, "score": score,
                            "answer": answer, "judge": reason,
                        })
                        print(f"  k={k} {q.id}: {score}")
                    answer_acc = round(sum(scores[q.id] for q in answerable) / len(answerable), 3)
                    unanswerable = [q for q in questions if not q.answerable]
                    if unanswerable:
                        refusal_acc = round(
                            sum(scores[q.id] for q in unanswerable) / len(unanswerable), 3
                        )

                row = {
                    "run_id": run_id,
                    "embedding_model": settings.embedding_model,
                    "llm": llm_name if llm else "",
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                    "top_k": k,
                    "num_chunks": num_chunks,
                    "num_questions": len(answerable),
                    "hit_rate": round(hit_rate_at_k(ranks, k), 3),
                    "mrr": round(mrr_at_k(ranks, k), 3),
                    # Split by question language: shows if one language is
                    # retrieved worse (e.g. Vietnamese questions on English pages).
                    **{
                        f"hit_rate_{lang}": round(hit_rate_at_k(lang_ranks, k), 3) if lang_ranks else ""
                        for lang, lang_ranks in ranks_by_language(answerable, ranks).items()
                    },
                    "answer_accuracy": answer_acc,
                    "refusal_accuracy": refusal_acc,
                }
                rows.append(row)
                print(f"  top_k={k}: hit_rate={row['hit_rate']} mrr={row['mrr']}"
                      + (f" answer_acc={answer_acc} refusal_acc={refusal_acc}" if llm else ""))

            # Which questions were never found, even at max k? (debugging aid)
            missed = [q.id for q, r in zip(answerable, ranks) if r is None]
            if missed:
                print(f"  not in top-{max_k}: {', '.join(missed)}")
    finally:
        # Always clean up, even after an error or Ctrl+C.
        conn.rollback()
        conn.execute("DELETE FROM users WHERE id = %s", (user_id,))  # CASCADE
        conn.commit()
        conn.close()

    append_csv(args.out, rows)
    if details:
        append_csv(EVAL_DIR / "runs" / f"details_{run_id}.csv", details)
    print_table(rows)
    print(f"\nSaved {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
