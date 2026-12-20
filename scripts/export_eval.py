"""Write the Evaluation page's data, web/data/eval.json, from results/.

    python scripts/export_eval.py

results/ is not committed, so the web build reads this file instead. It takes
the latest run of each suite on the real corpus and the default dataset -- the
runs the README reports -- and re-scores the agent's answers case by case with
the evaluator's own rules, so the page cannot disagree with the headline metric.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from finrag.eval.agent_eval import AgentCaseResult
from finrag.eval.checkpoint import checkpoint_path
from finrag.eval.schema import load_agent_cases

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = ROOT / "web" / "data" / "eval.json"
# The settings a reader can act on; the run files carry everything.
CONFIG = (
    "resolved_model",
    "thinking_budget",
    "retrieval_mode",
    "rerank",
    "rerank_candidates",
    "rerank_max_tokens",
    "retrieval_k",
    "chunk_strategy",
    "index",
)


def latest(run: str, **match: str) -> dict:
    runs = []
    for path in RESULTS.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        params = data.get("params", {})
        wanted = {"corpus": "real", "dataset": "default", **match}
        if data.get("run") == run and all(params.get(k) == v for k, v in wanted.items()):
            runs.append(data)
    if not runs:
        sys.exit(f"no '{run}' run on the real corpus and default dataset in {RESULTS}")
    return max(runs, key=lambda d: d["timestamp"])


def summary(data: dict) -> dict:
    stamp = data["timestamp"]
    return {
        "date": f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}",
        "config": {k: data["params"].get(k) for k in CONFIG},
        "metrics": data["metrics"],
    }


def agent_cases(run: dict) -> list[dict]:
    answers = {}
    for line in checkpoint_path("agent", run["params"], RESULTS).read_text().splitlines():
        record = json.loads(line)
        if "answer" in record:
            answers[record["id"]] = record
    cases = []
    for case in load_agent_cases():
        record = answers.get(case.id)
        if record is None:
            continue
        result = AgentCaseResult(case, record["answer"], record.get("tools_called", []))
        cases.append(
            {
                "id": case.id,
                "category": case.category,
                "question": case.question,
                "reference": case.reference_answer,
                "answer": result.answer,
                "correct": result.answer_correct,
                "tool_path_ok": result.tool_path_ok,
                "calculator_ok": result.used_calculator_when_required,
            }
        )
    return cases


def main() -> None:
    agent = latest("agent", llm_backend="vertex")
    cases = agent_cases(agent)
    scored = [c["correct"] for c in cases if c["correct"] is not None]
    # The page shows these cases under this metric; they must be the same run.
    if round(sum(scored) / len(scored), 4) != agent["metrics"]["answer_accuracy"]:
        sys.exit(
            "re-scored cases disagree with the run's answer_accuracy; is the checkpoint stale?"
        )
    data = {
        "agent": {**summary(agent), "cases": cases},
        "retrieval": summary(latest("retrieval")),
        "ragas": {
            "retrieved": summary(latest("ragas-retrieved")),
            "gold": summary(latest("ragas-gold")),
        },
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(cases)} agent cases")


if __name__ == "__main__":
    main()
