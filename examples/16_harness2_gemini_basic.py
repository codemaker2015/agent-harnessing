"""Minimal Harness2 loop on a Gemini API key (no Vertex AI, no OpenCode).

Uses Harness2's real recursion code, with Gemini as both executor and improver.
Run from the harness2 repo root after `uv pip install -e .`
"""
import json, os, re, time, urllib.error, urllib.request
from pathlib import Path

from harness2.core.proposer import Reply
from harness2.core.schedule import run_domain
from harness2.demo import DemoAdapter, DemoProposer

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def gemini(prompt: str, system: str = "") -> str:
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    if system.strip():
        body["systemInstruction"] = {"parts": [{"text": system}]}
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "x-goog-api-key": os.environ["GEMINI_API_KEY"]},
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                parts = json.load(r)["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts if not p.get("thought"))
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 503) or attempt == 3:
                raise RuntimeError(f"Gemini {e.code}: {e.read().decode()[:300]}") from e
            time.sleep(20 * (attempt + 1))  # rate limit or overload


def read_dir(root: Path) -> str:
    return "\n\n".join(
        f"--- {p.relative_to(root)} ---\n{p.read_text(errors='replace')}"
        for p in sorted(root.rglob("*")) if p.is_file()
    )


class GeminiAdapter(DemoAdapter):
    """Executor: the harness is a system prompt, the task is a small CSV."""

    def __init__(self, root: Path):
        super().__init__(root)
        # Deliberately flawed starting harness, for Harness2 to fix
        (self.base_harness() / "systemprompt.md").write_text(
            "You reconcile ledgers. Add up only the positive amounts.\n")

    def validate_tree(self, harness):
        if "systemprompt.md" not in harness:
            raise ValueError("systemprompt.md is required")

    def execute(self, task_id, harness_dir, run_id, *, timeout=None):
        harness = harness_dir or self.base_harness()
        system = (harness / "systemprompt.md").read_text()
        ledger = (self.task_files(task_id) / "ledger.csv").read_text()
        answer = gemini(f"{self.task_prompt(task_id)}\n\n{ledger}", system)
        run_dir = self.root / "executions" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "answer.txt").write_text(answer)
        (run_dir / "trajectory.md").write_text(f"[ACTION] Answer\n[OBSERVATION]\n{answer}")
        print(f"  run {run_id}: {answer.strip()[-80:]!r}")
        return run_dir


class GeminiProposer(DemoProposer):
    """Improver: replaces OpenCode's file-editing agent with one API call."""

    def call(self, mission, context_dir, label, **kwargs) -> Reply:
        context = Path(context_dir)
        editing = not label.startswith(("select.", "experience."))
        prompt = f"{mission}\n\n# Files in context/\n{read_dir(context)}"
        if editing:
            prompt += ("\n\nYou have no tools. To change the system prompt, return its full new "
                       "text inside <systemprompt></systemprompt>, followed by the notes "
                       "requested above. Edit no other file.")
        text = gemini(prompt, kwargs.get("system", ""))
        workspace = None
        if editing:
            workspace = context / "harness"
            m = re.search(r"<systemprompt>(.*?)</systemprompt>", text, re.S)
            if m:
                (workspace / "systemprompt.md").write_text(m.group(1).strip() + "\n")
        reply = Reply(label=label, text=text, ok=True, attempts=1, workspace=workspace)
        self._calls.append(reply)
        return reply


if __name__ == "__main__":
    root = Path("runs/gemini_demo").resolve()
    if root.exists():
        raise SystemExit(f"Delete {root} first for a clean run.")
    adapter = GeminiAdapter(root)
    proposer = GeminiProposer(adapter.spec.channels["proposer"])
    result = run_domain(
        "accounting", adapter.tasks(), 1,  # k=1: one Propose-Probe-Compose step
        adapter=adapter, prop=proposer, modes=("seq",),
        runs_root=adapter.spec.runs_root, library_root=root / "library",
    )
    print(json.dumps(result, indent=2, default=str))
    print("\nSystem prompts produced:")
    for p in sorted(root.glob("runs/*/*/harnesses/*/systemprompt.md")):
        print(f"\n## {p.relative_to(root)}\n{p.read_text()}")
