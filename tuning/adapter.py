"""Connects the voice tuning job to Harness² (https://github.com/google-research/harness2).

One rollout = one Claude Code session that tunes the voice with `tune`. Harness² rewrites the
session's instructions (prompt, guardrails, memory, tool guidance, skills) between rollouts.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
from pathlib import Path

from harness2 import config
from harness2.core import runmark, tree
from harness2.core.proposer import Proposer
from harness2.core.spec import BenchPrompts, BenchSpec, ChannelSpec
from harness2.substrate.opencode import OpencodeSubstrate

from tuning.experiments import CURRENT, HOME, KEYS
from tuning.final import final
from tuning.measure import ROOT

TUNE = ROOT / "tuning/tune"
GOALS = {
    "clean": "Make the voice cleaner: bring `ripple` down towards 1 (the teacher's level) without raising `buzz`.",
    "natural": "Make the voice sound more natural: raise `quality`, and `naturalness` along with it.",
    "faithful": "Bring the voice closer to the teacher speaker: raise `likeness` without making it less clean or natural.",
}
TASK = """# Tune the Vietnamese voice

Goal: {goal}

You fine-tune a small text-to-speech model (0.8M parameters, streaming, runs in a browser) in a few
short experiments. Its size, speed and streaming are fixed; you choose the training settings.
The owner's order of importance: natural reading with no buzz first, likeness to the speaker second.
Words must stay as clear as they are now (`char_err`).

Your only shell command is `{tune}`:
  {tune} status
  {tune} run --why "..." [--from current|e1] [--steps N] [--w-mel X] ...   (about 5 minutes; see `{tune} run --help`)
  {tune} choose e2        (or `choose current` when no experiment is clearly better)

You have {budget} experiments. Then `choose` one and write `report.md` here: what you tried, what each
experiment showed, why you chose this one, and what remains uncertain. Report failures plainly.
"""


def claude(prompt: str, cwd: Path, model: str, budget_usd: float, timeout: int, extra: list[str],
           env: dict[str, str]) -> subprocess.CompletedProcess:
    """One Claude Code session on the local login. It can edit only `cwd`; anything else is refused."""
    cmd = ["claude", "-p", "--model", model, "--permission-mode", "acceptEdits", "--setting-sources", "project",
           "--strict-mcp-config", "--no-session-persistence", "--max-budget-usd", str(budget_usd), *extra]
    env = {k: v for k, v in env.items() if not k.startswith(("CLAUDECODE", "CLAUDE_CODE_"))}
    p = subprocess.Popen(cmd, cwd=cwd, env=env, text=True, start_new_session=True,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        out, err = p.communicate(prompt, timeout=timeout)
    except BaseException:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        raise
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)


class LocalProposer(Proposer):
    """Harness²'s improver on the local Claude login, with file tools only.

    Upstream sends this channel to Vertex AI with every permission check switched off.
    """

    budget_usd = 3.0

    def _claude_cli(self, cwd: Path, mission: str, system: str, wall: int) -> tuple[str, float, str]:
        p = claude(f"{system}\n\n{mission}" if system else mission, cwd, self.spec.model, self.budget_usd, wall,
                   ["--output-format", "json", "--tools", "Read,Edit,Write,Glob,Grep"], config.scrub_env())
        try:
            got = json.loads(p.stdout)
        except json.JSONDecodeError:
            return "", 0.0, f"rc={p.returncode}: {(p.stderr or p.stdout)[-300:]}"
        text, cost = str(got.get("result") or ""), float(got.get("total_cost_usd") or 0)
        return ("", cost, f"{got.get('subtype')}: {text[:200]}") if got.get("is_error") else (text, cost, "")


class Agent(OpencodeSubstrate):
    name = "cc"  # Claude Code; only OpenCode's file layout is reused


class VoiceAdapter:
    def __init__(self, model: str, improver: str, experiments: int = 3, budget_usd: float = 3.0):
        self.model, self.experiments, self.budget_usd = model, experiments, budget_usd
        self.substrate = Agent()
        channel = ChannelSpec("claude_cli", improver, timeout=1800)
        self.spec = BenchSpec(
            name="voice", runs_root=HOME / "loop", install_mode="workspace_config",
            channels={"proposer": channel, "selector": channel}, leak_globs=("final/*", "*.wav", "*.pt"),
            prompts=BenchPrompts(
                work="plan and read short fine-tuning experiments for a small Vietnamese text-to-speech model",
                deliverable_word="report",
                domain_guidance="Only always-on text files and skills can be edited. Scripts, plugins and subagents "
                                "are refused, and the training code and its limits are fixed.",
            ),
        )

    def tasks(self, split: str = "all") -> list[str]:
        return list(GOALS)

    def domain_of(self, task_id: str) -> str:
        return "voice"  # one domain, so lessons carry from goal to goal

    def task_prompt(self, task_id: str) -> str:
        return TASK.format(goal=GOALS[task_id], tune=TUNE, budget=self.experiments)

    def task_files(self, task_id: str) -> None:
        return None

    def base_harness(self) -> Path:
        return ROOT / "tuning/base"

    def validate_tree(self, files: tree.Tree) -> None:
        # Text only: nothing a model wrote is ever executed on this machine.
        bad = [f for f in files if f not in self.substrate.surface().always_on and not f.endswith("/SKILL.md")]
        if bad:
            raise ValueError(f"only the always-on text files and skills/<name>/SKILL.md are allowed; remove {bad}")

    def execute(self, task_id: str, harness_dir: Path | None, run_id: str, *, timeout: int | None = None) -> Path:
        run = HOME / "rollouts" / run_id
        done = run / "done.json"
        key = {"harness": runmark.fingerprint(harness_dir or self.base_harness()), "model": self.model,
               "task": self.task_prompt(task_id), "from": [str(CURRENT), CURRENT.stat().st_mtime]}
        if done.is_file() and json.loads(done.read_text()) == key:
            return run
        if run.exists():  # an interrupted or outdated try: keep it aside, start clean
            run.rename(Path(tempfile.mkdtemp(prefix=f"{run.name}.old-", dir=run.parent)) / run.name)
        work = run / "work"
        work.mkdir(parents=True)
        files = tree.read_tree(self.substrate.surface(), harness_dir or self.base_harness())
        self.validate_tree(files)
        (work / "CLAUDE.md").write_text(tree.always_on_text(self.substrate.surface(), files), encoding="utf-8")
        for name, body in files.items():
            if name.endswith("/SKILL.md"):
                path = work / ".claude" / name
                path.parent.mkdir(parents=True)
                path.write_text(body, encoding="utf-8")
        env = {**config.scrub_env(), "FLASH_TUNE_RUN": str(run), "FLASH_TUNE_BUDGET": str(self.experiments),
               "BASH_DEFAULT_TIMEOUT_MS": "3600000", "BASH_MAX_TIMEOUT_MS": "3600000"}
        p = claude(self.task_prompt(task_id), work, self.model, self.budget_usd, timeout or 3 * 3600,
                   ["--output-format", "stream-json", "--verbose", "--tools", "Read,Edit,Write,Glob,Grep,Bash,Skill",
                    "--allowedTools", f"Bash({TUNE} *)", "Skill"], env)
        (run / "session.jsonl").write_text(p.stdout, encoding="utf-8")
        if p.returncode:
            raise RuntimeError(f"agent session failed (rc={p.returncode}): {(p.stderr or p.stdout)[-400:]}")
        done.write_text(json.dumps(key))
        return run

    def delivered(self, run_dir: Path) -> bool:
        return (run_dir / "choice.json").is_file() and (run_dir / "work/report.md").is_file()

    def trajectory(self, run_dir: Path, *, obs_trunc: int) -> str:
        out = []
        for line in (run_dir / "session.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            content = (event.get("message") or {}).get("content") if event.get("type") in ("assistant", "user") else None
            for part in content if isinstance(content, list) else []:
                kind = part.get("type")
                if kind == "text":
                    out.append(f"[ASSISTANT] {part['text']}")
                elif kind == "tool_use":
                    out.append(f"[ACTION] {part['name']}({json.dumps(part['input'], ensure_ascii=False)})")
                elif kind == "tool_result":
                    body = part.get("content")
                    if isinstance(body, list):
                        body = "\n".join(x.get("text", "") for x in body)
                    out.append(f"[{'ERROR' if part.get('is_error') else 'OBSERVATION'}] {str(body)[:obs_trunc]}")
        return "\n".join(out)

    def deliverable_text(self, run_dir: Path) -> str:
        if not self.delivered(run_dir):
            return ""
        return f"{(run_dir / 'choice.json').read_text()}\n\n{(run_dir / 'work/report.md').read_text(encoding='utf-8')}"

    def score(self, run_dir: Path, task_id: str) -> dict:
        """The last check, on 75 lines no agent has seen results for."""
        name = json.loads((run_dir / "choice.json").read_text())["choice"]
        table, worse = final(run_dir, name)
        return {"n_passed": len(KEYS) - len(worse), "n_criteria": len(KEYS), "choice": name, "table": table, "worse": worse}
