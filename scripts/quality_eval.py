"""Answer-quality check: a fixed set of questions with verifiable answers, scored automatically.

Complements benchmark.py (which measures speed only). Each item has a deterministic
check (exact value, regex, JSON structure, sentence count) instead of an LLM judge,
so scores are reproducible and unbiased toward any model. All raw answers are saved
for manual review.

Usage (gateway running):
  python scripts/quality_eval.py --models fast general analysis
"""
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark import read_admin_key  # noqa: E402


def norm(text: str) -> str:
    return text.strip().lower()


def has_number(expected: str):
    pattern = re.compile(rf"(?<![\d.]){re.escape(expected)}(?:\.0+)?(?![\d])")
    return lambda a: bool(pattern.search(a.replace(",", "").replace("$", "")))


def has_word(word: str):
    return lambda a: re.search(rf"\b{re.escape(word)}\b", a, re.IGNORECASE) is not None


def json_colors(a: str) -> bool:
    text = re.sub(r"^```(?:json)?|```$", "", a.strip(), flags=re.MULTILINE).strip()
    try:
        data = json.loads(text)
    except ValueError:
        return False
    return isinstance(data, list) and sorted(data) == ["blue", "green", "red"]


def two_sentences(a: str) -> bool:
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", a.strip()) if s.strip()]
    return len(sentences) == 2


def brief(check, max_words: int):
    """A correctness check plus a 'just the answer' format limit (scored separately)."""
    check.max_words = max_words
    return check


# (id, category, prompt, check, what a correct answer looks like)
ITEMS = [
    ("capital", "factual", "What is the capital of Australia? Answer with just the city name.",
     brief(has_word("canberra"), 3), "Canberra"),
    ("symbol", "factual", "What is the chemical symbol for gold? Answer with just the symbol.",
     brief(lambda a: re.search(r"\bAu\b", a) is not None, 3), "Au"),
    ("red-planet", "factual", "Which planet is known as the Red Planet? Answer in one word.",
     brief(has_word("mars"), 3), "Mars"),
    ("speed", "arithmetic", "A train travels 180 km in 2.5 hours. What is its average speed in km/h? "
     "Reply with just the number.", brief(has_number("72"), 4), "72"),
    ("discount", "arithmetic", "A shirt costs 40 dollars. It is discounted by 25%, then the discounted price "
     "is increased by 10%. What is the final price in dollars? Reply with just the number.",
     brief(has_number("33"), 4), "33"),
    ("strawberry", "reasoning", "How many times does the letter r appear in the word strawberry? "
     "Reply with just the number.", brief(has_number("3"), 4), "3"),
    ("ordering", "reasoning", "Alice is taller than Bob. Bob is taller than Carol. Who is the shortest? "
     "Answer with one name.", brief(has_word("carol"), 3), "Carol"),
    ("code-sum", "code", "What does this Python code print? Reply with just the output.\n"
     "print(sum(x * x for x in range(4)))", brief(has_number("14"), 4), "14"),
    ("code-str", "code", "What does this Python code print? Reply with just the output.\n"
     "s = 'hello'\nprint(s[::-1].upper())", brief(lambda a: "OLLEH" in a, 4), "OLLEH"),
    ("json", "instruction", "List the three primary colors of light as a JSON array of lowercase strings. "
     "Output only the JSON array, nothing else.", json_colors, '["red","green","blue"] in any order'),
    ("two-sentences", "instruction", "Write exactly two sentences about the ocean.", two_sentences,
     "exactly 2 sentences"),
    ("extract", "extraction", "Extract the year from this sentence and reply with only the year: "
     "'The company was founded in Lisbon in 1987 by two engineers.'",
     brief(has_number("1987"), 3), "1987"),
]


def ask(client: httpx.Client, headers: dict, alias: str, prompt: str, max_tokens: int) -> dict:
    start = time.perf_counter()
    try:
        r = client.post("/v1/chat/completions", headers=headers, json={
            "model": alias, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "seed": 42, "max_tokens": max_tokens, "cache": False})
    except httpx.HTTPError as exc:  # count as a failed item instead of aborting the run
        return {"answer": None, "error": f"client {type(exc).__name__}", "ms": (time.perf_counter() - start) * 1000}
    elapsed = (time.perf_counter() - start) * 1000
    if r.status_code != 200:
        return {"answer": None, "error": r.json().get("error", {}).get("code"), "ms": elapsed}
    d = r.json()
    return {"answer": d["choices"][0]["message"]["content"], "model_id": d["llmops"]["model_id"],
            "fallback": d["llmops"]["fallback_used"], "ms": elapsed}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("LLMOPS_BASE_URL", "http://127.0.0.1:8100"))
    ap.add_argument("--models", nargs="+", default=["fast", "general"])
    ap.add_argument("--max-tokens", type=int, default=400, help="room for reasoning models' hidden reasoning")
    args = ap.parse_args()

    headers = {"Authorization": f"Bearer {read_admin_key()}"}
    client = httpx.Client(base_url=args.base_url, timeout=600)
    results: dict[str, list[dict]] = {}
    for alias in args.models:
        print(f"\n[{alias}]")
        rows = []
        for item_id, category, prompt, check, expected in ITEMS:
            res = ask(client, headers, alias, prompt, args.max_tokens)
            answer = res["answer"]
            correct = answer is not None and check(answer)
            limit = getattr(check, "max_words", None)
            ok = correct and (limit is None or len(answer.split()) <= limit)  # correct AND followed format
            rows.append({"id": item_id, "category": category, "expected": expected, "correct": correct,
                         "pass": ok, **res})
            mark = "PASS" if ok else ("FMT " if correct else "FAIL")
            shown = (answer or f"ERROR {res.get('error')}").replace("\n", " ")[:70]
            print(f"  {mark}  {item_id:<14} {res['ms']:8.0f} ms  {shown}")
        results[alias] = rows

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = ROOT / "benchmarks" / "quality"
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"# Quality check {datetime.now().isoformat(timespec='seconds')}", "",
             f"{len(ITEMS)} items, temperature 0, seed 42, max_tokens {args.max_tokens}, cache off. "
             "Deterministic checks. **Correct** = right answer. **Strict** = right answer AND followed the "
             "format instruction (e.g. 'reply with just the number', at most a few words). "
             "Per-category columns use the strict score.", "",
             "| alias | model | correct | strict | factual | arithmetic | reasoning | code | instruction "
             "| extraction | median ms |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    cats = ["factual", "arithmetic", "reasoning", "code", "instruction", "extraction"]
    for alias, rows in results.items():
        per = []
        for c in cats:
            cr = [r for r in rows if r["category"] == c]
            per.append(f"{sum(r['pass'] for r in cr)}/{len(cr)}")
        model_ids = sorted({r.get("model_id") for r in rows if r.get("model_id")})
        ms = sorted(r["ms"] for r in rows)
        lines.append(f"| {alias} | {', '.join(model_ids)} | {sum(r['correct'] for r in rows)}/{len(rows)} | "
                     f"**{sum(r['pass'] for r in rows)}/{len(rows)}** | "
                     + " | ".join(per) + f" | {ms[len(ms) // 2]:.0f} |")
    lines += ["", "## Answers", ""]
    for alias, rows in results.items():
        lines += [f"### {alias}", "", "| item | expected | result | answer |", "|---|---|---|---|"]
        for r in rows:
            ans = (r["answer"] or f"ERROR {r.get('error')}").replace("|", "\\|").replace("\n", " ")
            result = "✅" if r["pass"] else ("✅ correct, ⚠️ format" if r["correct"] else "❌")
            lines.append(f"| {r['id']} | {r['expected']} | {result} | {ans[:160]} |")
        lines.append("")
    md = "\n".join(lines) + "\n"
    (out / f"{stamp}.md").write_text(md, encoding="utf-8")
    (out / f"{stamp}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n" + "\n".join(lines[:5 + len(results) + 2]))
    print(f"Saved: benchmarks/quality/{stamp}.md")


if __name__ == "__main__":
    main()
