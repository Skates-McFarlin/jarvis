"""Offline comparison of project BM25, CPU BGE hybrid retrieval and reranking."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from time import perf_counter

from jarvis.knowledge import PARSER_VERSION, Knowledge, query_words
from jarvis.state import State


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "outreach"
SNAPSHOT = "7382f1122c10708a1faa0bbe548674a14b1ffe7e"
FORMAT = "bge-small-en-v1.5/cls-cosine/sections-v1"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CANDIDATES = 12


def passage(row):
    return f"{row['heading']}\n{row['body']}"


class EmbeddingIndex:
    def __init__(self, model_path, rows, index_path):
        import numpy as np
        import torch
        from transformers import AutoModel, AutoTokenizer

        if model_path.name != SNAPSHOT:
            raise ValueError(f"Expected the pinned model snapshot {SNAPSHOT}.")
        self.np, self.torch = np, torch
        self.rows = rows
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True, use_safetensors=True).cpu().eval()
        ordered = [{key: value for key, value in row.items() if key != "id"} for row in rows]
        corpus_hash = hashlib.sha256(json.dumps(ordered, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
        self.metadata = {"format": FORMAT, "snapshot": SNAPSHOT, "corpus_sha256": corpus_hash,
                         "dimensions": 384, "chunk_parser": PARSER_VERSION, "max_tokens": 512}
        with index_path.open("wb") as index:
            np.savez_compressed(index, metadata=json.dumps(self.metadata), vectors=self.encode([passage(r) for r in rows]))
        with np.load(index_path, allow_pickle=False) as stored:
            vectors = stored["vectors"]
            if json.loads(stored["metadata"].item()) != self.metadata or vectors.shape != (len(rows), 384):
                raise ValueError("Embedding index version or corpus mismatch.")
            self.vectors = vectors

    def encode(self, texts):
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
        with self.torch.inference_mode():
            return self.torch.nn.functional.normalize(self.model(**batch).last_hidden_state[:, 0], dim=1).numpy()

    def ranked(self, query):
        scores = self.vectors @ self.encode([QUERY_PREFIX + query])[0]
        return sorted(zip((r["id"] for r in self.rows), map(float, scores), strict=True),
                      key=lambda item: (-item[1], item[0]))


def hybrid(lexical, dense):
    votes = {}
    for ranking in (lexical, dense):
        for rank, row_id in enumerate(ranking[:CANDIDATES], 1):
            votes[row_id] = votes.get(row_id, 0) + 1 / (60 + rank)
    return sorted(votes, key=lambda row_id: (-votes[row_id], row_id))[:CANDIDATES]


def rerank(query, pool, rows):
    terms = set(query_words(query))

    def coverage(row_id):
        row = rows[row_id]
        return len(terms.intersection(query_words(passage(row)))) + len(terms.intersection(query_words(row["heading"])))

    return sorted(pool, key=coverage, reverse=True)


def summarize(results, ranks):
    positives = [case for case in results if case["expected"]]
    negatives = [case for case in results if not case["expected"]]
    expected = sum(len(case["expected"]) for case in positives)
    hits = sum(len(case["expected"] & set(case[ranks])) for case in positives)
    return {"relevant_sections": expected, "sections_in_top_3": hits, "recall_at_3": round(hits / expected, 4),
            "all_evidence_queries": sum(case["expected"] <= set(case[ranks]) for case in positives),
            "answerable_queries": len(positives), "retrievals_on_no_evidence_queries": sum(bool(case[ranks]) for case in negatives),
            "no_evidence_queries": len(negatives)}


def evaluate(model, folder):
    tests = json.loads((FIXTURES / "retrieval.json").read_text(encoding="utf-8"))
    state = State(folder / "eval.sqlite3", "outreach-synthetic")
    knowledge = Knowledge(state)
    knowledge.sync(FIXTURES / "knowledge")
    with state.transaction("BEGIN") as db:
        rows = knowledge.corpus(db)
    by_id = {row["id"]: row for row in rows}
    keys = {row_id: (row["path"], row["heading"]) for row_id, row in by_id.items()}
    build_started = perf_counter()
    embedding = EmbeddingIndex(model, rows, folder / "embeddings.npz")
    build_ms = (perf_counter() - build_started) * 1000
    development_scores = {case["id"]: embedding.ranked(case["query"])[0][1] for case in tests["development"]}
    floor = max(development_scores[case["id"]] for case in tests["development"] if not case["expected"]) + 0.02
    results, times = [], {name: [] for name in ("bm25", "hybrid", "hybrid_reranked")}
    for case in tests["held_out"]:
        expected = set(map(tuple, case["expected"]))
        if not expected <= set(keys.values()):
            raise ValueError(f"Invalid evidence label for {case['id']}.")
        start = perf_counter()
        with state.transaction("BEGIN") as db:
            lexical = [row["id"] for row in knowledge.search(db, case["query"], CANDIDATES)]
        lexical_ms = (perf_counter() - start) * 1000
        dense = [row_id for row_id, score in embedding.ranked(case["query"]) if score >= floor]
        fusion = hybrid(lexical, dense)
        hybrid_ms = (perf_counter() - start) * 1000
        reordered = rerank(case["query"], fusion, by_id)
        rerank_ms = (perf_counter() - start) * 1000
        for name, ms in zip(times, (lexical_ms, hybrid_ms, rerank_ms), strict=True):
            times[name].append(ms)
        results.append({"id": case["id"], "expected": expected, "bm25": [keys[i] for i in lexical[:3]],
                        "hybrid": [keys[i] for i in fusion[:3]], "hybrid_reranked": [keys[i] for i in reordered[:3]]})
    summary = {name: summarize(results, name) | {"query_mean_ms": round(sum(values) / len(values), 3)}
               for name, values in times.items()}
    return {"index": embedding.metadata, "index_bytes": (folder / "embeddings.npz").stat().st_size,
            "sections": len(rows), "build_ms_with_model_load": round(build_ms, 2),
            "development_top_cosine": development_scores, "cosine_floor": floor,
            "summary": summary, "held_out": [r | {"expected": sorted(r["expected"])} for r in results]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        report = evaluate(args.model, Path(folder))
    with args.out.open("w", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
