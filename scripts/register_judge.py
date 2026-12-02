"""Register the distilled evidence judge (Project 3, rp-judge) and its evaluation aliases.

The seed file only applies to an empty database, so this script adds the models through the
admin API (the registry reloads live). It is idempotent: existing models are patched, not duplicated.

Aliases created:
  judge       rp-judge:q8 (priority 10), qwen3.5:4b fallback (priority 1)   <- ResearchPilot EVALUATE_MODEL
  judge-q4    rp-judge:q4 only (4-bit; 94% parity on the full model) <- evaluation J4
  judge-base  qwen2.5:1.5b with num_ctx 8192 (untrained student)             <- evaluation J0 / J1
  judge-4b    qwen3.5:4b, thinking off, num_ctx 4096 (current judge)         <- evaluation J5, Level 2 baseline
  helper      qwen/qwen3.8-27b on Groq (own daily quota)                    <- rp-judge question writing
  grader      openai/gpt-oss-20b on Groq (own daily quota)                  <- ResearchPilot JUDGE_MODEL

Every judge alias pins num_ctx to 4096 so long evidence is never silently truncated, and every
evaluation call is made with allow_fallback=false so a result always comes from the named model.

Usage (gateway running):
  python scripts/register_judge.py
  python scripts/register_judge.py --skip-q8          # if you only exported Q4_K_M
"""
import argparse
import os
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark import read_admin_key  # noqa: E402

CTX = {"num_ctx": 4096}

MODELS = [
    {"id": "rp-judge-q4", "display_name": "Distilled evidence judge (Q4_K_M, 94% parity) - evaluation alias",
     "alias": "judge-q4", "provider_id": "ollama-local", "provider_model": "rp-judge:q4", "priority": 10,
     "timeout_s": 60, "max_retries": 0, "context_limit": 4096, "tags": ["local", "cpu", "distilled"],
     "options": {"temperature": 0, **CTX}},
    {"id": "judge-4b-fallback", "display_name": "Qwen 3.5 4B (fallback for judge)", "alias": "judge",
     "provider_id": "ollama-local", "provider_model": "qwen3.5:4b", "priority": 1, "timeout_s": 180,
     "max_retries": 0, "context_limit": 4096, "options": {"think": False, **CTX}},
    # Served model: Q8_0. Q4_K_M changed borderline verdicts (parity 83% vs 98% for Q8_0).
    {"id": "rp-judge-q8", "display_name": "Distilled evidence judge (Qwen2.5-1.5B LoRA, Q8_0) - served", "alias": "judge",
     "provider_id": "ollama-local", "provider_model": "rp-judge:q8", "priority": 10, "timeout_s": 90,
     "max_retries": 0, "context_limit": 4096, "tags": ["local", "cpu", "distilled", "eval"],
     "options": {"temperature": 0, **CTX}},
    # 8k context: the 4-shot prompting baseline (J1) carries four worked examples with full evidence.
    {"id": "judge-base-1.5b", "display_name": "Qwen 2.5 1.5B base (untrained judge baseline)",
     "alias": "judge-base", "provider_id": "ollama-local", "provider_model": "qwen2.5:1.5b", "priority": 10,
     "timeout_s": 180, "max_retries": 0, "context_limit": 8192, "tags": ["local", "cpu", "eval"],
     "options": {"num_ctx": 8192}},
    # Groq's free tier gives each model its own quota (200K tokens/day), so rp-judge spreads work across three:
    # analysis (gpt-oss-120b) = teacher labels only; helper (qwen3.8-27b) = question writing;
    # grader (gpt-oss-20b) = ResearchPilot's evaluation judge (JUDGE_MODEL), a different family from the Qwen answerer.
    {"id": "groq-qwen3.8-27b-helper", "display_name": "Qwen3.8 27B on Groq (rp-judge question writer)",
     "alias": "helper", "provider_id": "groq", "provider_model": "qwen/qwen3.8-27b", "priority": 10, "timeout_s": 60,
     "max_retries": 2, "context_limit": 32768, "tags": ["hosted"], "options": {"reasoning_effort": "none"}},
    {"id": "groq-gpt-oss-20b-grader", "display_name": "GPT-OSS 20B on Groq (ResearchPilot evaluation judge)",
     "alias": "grader", "provider_id": "groq", "provider_model": "openai/gpt-oss-20b", "priority": 10, "timeout_s": 60,
     "max_retries": 2, "context_limit": 131072, "tags": ["hosted"], "options": {"reasoning_effort": "low"}},
    {"id": "judge-4b", "display_name": "Qwen 3.5 4B as judge (v0.1 behaviour)", "alias": "judge-4b",
     "provider_id": "ollama-local", "provider_model": "qwen3.5:4b", "priority": 10, "timeout_s": 240,
     "max_retries": 0, "context_limit": 4096, "tags": ["local", "cpu", "eval"],
     "options": {"think": False, **CTX}},
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("LLMOPS_BASE_URL", "http://127.0.0.1:8100"))
    ap.add_argument("--skip-q8", action="store_true")
    args = ap.parse_args()
    key = read_admin_key()
    if not key:
        sys.exit("LLMOPS_ADMIN_API_KEY not found in the environment or .env")
    h = {"Authorization": f"Bearer {key}"}
    with httpx.Client(base_url=args.base_url, headers=h, timeout=30) as c:
        existing = {m["id"] for m in c.get("/admin/models").raise_for_status().json()}
        for m in MODELS:
            if args.skip_q8 and m["id"] == "rp-judge-q8":
                continue
            if m["id"] in existing:
                patch = {k: v for k, v in m.items() if k not in ("id", "provider_id")}
                r = c.patch(f"/admin/models/{m['id']}", json=patch)
                verb = "updated"
            else:
                r = c.post("/admin/models", json=m)
                verb = "created"
            if r.status_code >= 400:
                sys.exit(f"{m['id']}: HTTP {r.status_code} {r.text}")
            print(f"{verb:8} {m['id']:18} alias={m['alias']:11} -> {m['provider_model']}")
        aliases = sorted({x["id"] for x in c.get("/v1/models").json()["data"]})
        print("aliases now served:", ", ".join(aliases))


if __name__ == "__main__":
    main()
