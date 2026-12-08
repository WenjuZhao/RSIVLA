"""Build each RSI arm's experience only from completed waves of this campaign."""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "Harness VLA")]
from reproducible import qwen_seed  # noqa: E402
from rsi_eval import memory, reflection  # noqa: E402

SCOPE = {3: "task", 4: "action"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save_immutable(path, value):
    """Recover safely after interruption, and reject inconsistent existing evidence."""
    contents = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != contents:
            raise ValueError(f"Saved learning history disagrees with reconstruction: {path}")
        return
    temporary = path.with_suffix(".partial")
    temporary.write_bytes(contents)
    temporary.replace(path)


def record_reflection(cell, outcome):
    if outcome["verdict"] not in ("success", "failure"):
        return None, {"status": "skipped", "reason": outcome["reason"]}
    episode = Path(outcome["archive"]) / "run-1/episode"
    path = episode / "reflection.json"
    if not path.is_file():
        return None, {"status": "missing"}
    raw = path.read_bytes()
    try:
        return verified_lesson(cell, outcome, episode, raw)
    except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
        # Keep the independent native score and explicitly record why no lesson was committed.
        return None, {"status": "invalid", "reason": str(exc), "reflection_sha256": digest(raw)}


def verified_lesson(cell, outcome, episode, raw):
    report = json.loads(raw)
    details = {"status": report["status"], "reflection_sha256": digest(raw)}
    if report["status"] == "error":
        return None, {**details, "reason": report.get("error", "reflection_failed")}
    scope = SCOPE[cell.arm]
    evidence = reflection.extract_evidence(episode, scope, verdict=outcome["verdict"])
    checked = reflection._validate(report["raw_response"], scope, evidence)
    if (
        report["status"] != "ok"
        or report["scope"] != scope
        or report["verdict"] != outcome["verdict"]
        or report["evidence"] != evidence
        or report["reflection"] != checked
        or report["inference_calls"] != 1
    ):
        raise ValueError(f"Reflection conflicts with its scored episode: {episode}")

    journal = episode / "qwen_requests.jsonl"
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    reviewer = [r for r in rows if r["role"] == "reflection"]
    wire = json.loads((episode / "reflection_wire.json").read_bytes())
    request, decisions = wire["request"], wire["decisions"]
    master = json.loads((episode.parent / "protocol.json").read_bytes())["master_seed"]
    sequence = qwen_seed.ChatSequence(
        base_seed=master,
        suite=cell.suite,
        task=cell.task,
        scene_seed=cell.seed,
        journal=journal,
        role="reflection",
    )
    seed = sequence.prepare({})["seed"]
    if (
        len(reviewer) != 1
        or reviewer[0]["index"] != 1
        or (reviewer[0]["params"]["seed"], reviewer[0]["seed"], request["seed"]) != (seed, seed, seed)
        or reviewer[0]["request_sha256"] != qwen_seed._hash(request)
        or reviewer[0]["response_sha256"] != qwen_seed._hash(decisions)
        or len(decisions) != 1
        or decisions[0]["message"]["content"] != report["raw_response"]
        or request["model"] != reflection.MODEL
        or request["temperature"] != 0
        or len(request["messages"]) != 2
        or request["messages"][0]
        != {"role": "system", "content": reflection.COMMON + "\n" + reflection.PROMPTS[scope]}
        or request["messages"][1]["role"] != "user"
        or json.loads(request["messages"][1]["content"]) != {"scope": scope, "evidence": evidence}
    ):
        raise ValueError(f"Reflection input or output does not match the seeded model journal: {episode}")
    details.update(
        request_sha256=reviewer[0]["request_sha256"],
        response_sha256=reviewer[0]["response_sha256"],
        seed=seed,
    )
    return json.loads(memory.build_memory([report], scope)), details


class WaveMemory:
    """Both scenes in a wave get one immutable snapshot regardless of completion order."""

    def __init__(self, root, arm, cells):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.arm = arm
        self.scope = SCOPE[arm]
        self.cells = cells
        if len(cells) % 2 or any(c.arm != arm for c in cells):
            raise ValueError("Expected two scenes per wave, all from the same RSI arm")
        self.wave = 0
        self.lessons = []
        self.write_bank()

    @property
    def bank(self):
        return self.root / f"wave-{self.wave + 1:03d}.json"

    @property
    def current(self):
        return self.cells[self.wave * 2 : self.wave * 2 + 2]

    def write_bank(self):
        if self.current:
            bank = {"task": [], "action": []}
            bank[self.scope] = self.lessons
            save_immutable(self.bank, bank)

    def advance(self, scores):
        while self.current and all(cell.key in scores for cell in self.current):
            self.write_bank()
            snapshot_sha = digest(self.bank.read_bytes())
            sources, learned = [], []
            for cell in self.current:
                outcome = scores[cell.key]
                if outcome.get("snapshot_sha256") != snapshot_sha:
                    raise ValueError(f"{cell.key} used an unexpected pre-wave memory")
                lesson, details = record_reflection(cell, outcome)
                sources.append(
                    {
                        "cell": cell.key,
                        "archive": outcome["archive"],
                        "verdict": outcome["verdict"],
                        "run_id": outcome.get("run_id"),
                        **details,
                    }
                )
                if lesson is not None:
                    learned.append(lesson)
            commit = {
                "wave": self.wave + 1,
                "arm": self.arm,
                "input_sha256": snapshot_sha,
                "prior_count": len(self.lessons),
                "sources": sources,
                "lessons_added": learned,
            }
            save_immutable(self.root / f"commit-{self.wave + 1:03d}.json", commit)
            self.lessons.extend(learned)
            self.wave += 1
            self.write_bank()
        if not self.current:
            save_immutable(self.root / "final.json", {self.scope: self.lessons})

    def audit_frontier(self, scores):
        if self.current:
            self.write_bank()
        if any(c.key in scores for c in self.cells[(self.wave + 1) * 2 :]):
            raise ValueError(f"Arm {self.arm} contains scored episodes beyond the learning frontier")
