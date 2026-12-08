"""Compare explicit/lexical routing with a gated, offline embedding fallback."""

import argparse
import json
from pathlib import Path

from jarvis.routing import MENTION_ONLY, PATH, Route, lexical_route
from jarvis.tool_schema import TOOLS

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "tool-routing.json"
SEMANTIC_TOOLS = {
    "file_read": "Open and read an existing local text file or summarize the contents of a document.",
    "draft_create": "Create and save a new written draft or export new content to a Markdown or text file.",
}


def baseline(row):
    if row["text"].startswith("--tool "):
        name = row["text"].removeprefix("--tool ")
        return Route((name,), decision="explicit") if name in TOOLS else Route(decision="denied")
    return lexical_route(row["text"], TOOLS)


def embedding_indices(rows, routes):
    indices = {}
    for index, (row, route) in enumerate(zip(rows, routes, strict=True)):
        prompt = row["text"].partition("\n")[0]
        targets = tuple(dict.fromkeys(a or b for a, b in PATH.findall(prompt)))
        if route.decision == "text" and len(targets) == 1 and not MENTION_ONLY.search(prompt):
            indices[index] = targets[0]
    return indices


def scores(model_path, prompts):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True, use_safetensors=True).cpu().eval()
    inputs = tokenizer(list(SEMANTIC_TOOLS.values()) + prompts, padding=True, truncation=True,
                       max_length=256, return_tensors="pt")
    with torch.inference_mode():
        vectors = torch.nn.functional.normalize(model(**inputs).last_hidden_state[:, 0], dim=1)
        return (vectors[len(SEMANTIC_TOOLS):] @ vectors[:len(SEMANTIC_TOOLS)].T).tolist()


def match(row, route):
    return row["expected"] == route.decision and (
        "tool" not in row or route.names[:1] == (row["tool"],)
    )


def measurements(rows, routes):
    positives = [(r, p) for r, p in zip(rows, routes, strict=True) if "tool" in r]
    lexical = [(r, p) for r, p in positives if r["expected"] == "propose"]
    return {
        "expected_tool_cases": len(positives),
        "recall_at_3_hits": sum(r["tool"] in p.names[:3] for r, p in positives),
        "lexical_tool_cases": len(lexical),
        "lexical_recall_at_3_hits": sum(r["tool"] in p.names[:3] for r, p in lexical),
        "correct_decisions": sum(match(r, p) for r, p in zip(rows, routes, strict=True)),
        "incorrect_decisions": [
            {"id": r["id"], "expected": r["expected"], "expected_tool": r.get("tool"),
             "decision": p.decision, "shortlist": p.names}
            for r, p in zip(rows, routes, strict=True) if not match(r, p)
        ],
    }


def evaluate(rows, model_path):
    routes = [baseline(row) for row in rows]
    indices = embedding_indices(rows, routes)
    result = {
        "fixtures": len(rows), "lexical_and_explicit": measurements(rows, routes),
        "eligible_for_embedding_fallback": len(indices),
    }
    if model_path is None or not indices:
        return result
    # Experimental operating point, used only on a lexical miss with a named target.
    floor, margin = 0.55, 0.025
    values = scores(model_path, [rows[i]["text"] for i in indices])
    names = tuple(SEMANTIC_TOOLS)
    hybrid = routes.copy()
    changed = []
    for (i, target), pair in zip(indices.items(), values, strict=True):
        best, other = sorted(range(len(pair)), key=lambda n: -pair[n])
        if pair[best] >= floor and pair[best] - pair[other] >= margin:
            hybrid[i] = Route((names[best],), target, "propose")
            changed.append({"id": rows[i]["id"], "tool": names[best], "correct": match(rows[i], hybrid[i]),
                            "baseline_correct": match(rows[i], routes[i])})
    result["embedding_comparison"] = {
        "model_snapshot": model_path.name, "floor": floor, "margin": margin,
        "changed_route_decisions": len(changed),
        "corrected": sum(item["correct"] and not item["baseline_correct"] for item in changed),
        "introduced_errors": sum(not item["correct"] and item["baseline_correct"] for item in changed),
        "changes": changed,
        **measurements(rows, hybrid),
    }
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--embeddings", type=Path, help="Local BGE-small snapshot folder")
    cli.add_argument("--out", type=Path, help="Write reproducible JSON measurements")
    args = cli.parse_args()
    rows = json.loads(FIXTURES.read_text(encoding="utf-8"))
    report = json.dumps(evaluate(rows, args.embeddings), indent=2)
    if args.out:
        args.out.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
