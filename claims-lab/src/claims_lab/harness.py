"""Day 1: a coding-agent harness (OpenAI's Codex CLI) driven from notebook cells.

`harness_workspace` writes the Lakeside folder the agent works in, `install_harness` installs a pinned Codex and points
it at the course's Azure deployment, and `run_harness` runs one prompt with `codex exec --json` and returns what
happened as a `HarnessRun`. Findings behind these choices: planning/2027/07_spike_harness.md.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

from claims_lab import data
from claims_lab.models import COURSE_AZURE, provider

CODEX_VERSION = "0.174.0"
CODEX_URL = (f"https://github.com/openai/codex/releases/download/rust-v{CODEX_VERSION}/"
             "codex-package-x86_64-unknown-linux-musl.tar.gz")   # the package: codex plus the helpers it needs
DEFAULT_WORKSPACE = Path("/content/lakeside")   # in Colab; elsewhere default_workspace() uses the course workdir
RECORDING = files("claims_lab") / "recordings" / "triage_pkg002.jsonl"
_SERVER = files("claims_lab") / "mcp_servers" / "lakeside_readonly.py"
_PATH = re.compile(r"[\w./-]+\.(?:md|txt|toml|json|py)\b")
_SHELL = re.compile(r"^/bin/\w+ -l?c ")
# Signs that a command looked beyond the workspace: the course package or its database, Python imports, the
# environment, the parent folder, the home folder, or an absolute path outside the workspace.
_AROUND = re.compile(r"claims_lab|lakeside\.db|site-packages|dist-packages|\bimport\b|(?<![\w.])(?:print)?env\b"
                     r"|(?:^|[\s'\"=])(?:~|\.\.)(?:/|[\s'\"]|$)"
                     r"|(?:^|[\s'\"=])/(?:Users|private|var|tmp|opt|usr|home|content|root|etc|mnt|proc)/")


def default_workspace() -> Path:
    """/content/lakeside in Colab, <course workdir>/lakeside anywhere else."""
    return DEFAULT_WORKSPACE if Path("/content").is_dir() else data.workdir() / "lakeside"


def catch_up(step: str, workspace: str | Path | None = None, keep_existing: bool = False) -> list[str]:
    """Write the solution files of one lab step (e.g. "lab2-agents") into the workspace; returns the paths written.
    With keep_existing, files that are already there (your own) are left alone."""
    from claims_lab.harness_solutions import SOLUTIONS
    ws, written = Path(workspace or default_workspace()), []
    for rel, text in SOLUTIONS[step].items():
        if keep_existing and (ws / rel).exists():
            continue
        (ws / rel).parent.mkdir(parents=True, exist_ok=True)
        (ws / rel).write_text(text, encoding="utf-8")
        written.append(rel)
    return written


def harness_workspace(path: str | Path | None = None, claims: str = "dev") -> Path:
    """Write the Lakeside folder: one text file per claim, terms.md and cheat_sheet.md.

    AGENTS.md, skills and subagents are not written: participants write those in the labs. The MCP server script
    comes with install_harness(mcp=True) in Lab 3: in Lab 2 the agent found Lakeside's database through it."""
    ws = Path(path or default_workspace())
    for sub in ("claims", "servers", "out", ".agents/skills/claim-triage", ".agents/skills/customer-letter",
                ".codex/agents", "../my_task/.agents/skills/my-skill"):   # %%writefile does not create folders
        (ws / sub).mkdir(parents=True, exist_ok=True)
    for pid in data.list_packages(claims):
        (ws / "claims" / f"{pid}.txt").write_text(data.load_package(pid).text(), encoding="utf-8")
    (ws / "terms.md").write_text(data.terms(), encoding="utf-8")
    (ws / "cheat_sheet.md").write_text(data.cheat_sheet(show=False), encoding="utf-8")
    return ws


def codex_config(endpoint: str, model: str, workspace: str | Path, mcp: bool = True) -> str:
    """~/.codex/config.toml: the Azure deployment as model provider, the Lakeside server (unless mcp=False, Lab 2),
    the workspace and the participant's own folder (Lab 4, a sibling, so Lakeside's AGENTS.md does not apply there)
    trusted. The server keeps its database in the user's cache folder, outside the agent's folder, so the agent goes through
    the server's tools and not the database file."""
    ws = str(Path(workspace))
    server_db = Path.home() / ".cache" / "claims_lab" / "lakeside_server"   # per user, outside the workspace
    server = f'''
[mcp_servers.lakeside]
command = "{sys.executable}"
args = ["servers/lakeside_server.py"]
cwd = "{ws}"
env = {{ CLAIMS_LAB_PROVIDER = "offline", CLAIMS_LAB_WORKDIR = "{server_db}" }}
''' if mcp else ""
    return f'''model = "{model}"
model_provider = "azure"

[analytics]
enabled = false

[shell_environment_policy]
inherit = "core"
exclude = ["*KEY*", "*SECRET*", "*TOKEN*"]

[model_providers.azure]
name = "Azure OpenAI"
base_url = "{endpoint.rstrip('/')}/openai/v1"
env_key = "AZURE_OPENAI_API_KEY"
wire_api = "responses"
{server}
[projects."{ws}"]
trust_level = "trusted"

[projects."{Path(ws).parent / 'my_task'}"]
trust_level = "trusted"
'''


def install_harness(workspace: str | Path | None = None, model: str | None = None, mcp: bool = True) -> str:
    """Install the pinned Codex (Linux, about 60 s) unless present, write its config, and return its version.

    Reads AZURE_OPENAI_ENDPOINT (set by cl.setup() from the first cell or Colab Secrets); the key stays in the
    environment, Codex reads it from AZURE_OPENAI_API_KEY. Offline it installs nothing: runs are recorded."""
    workspace = workspace or default_workspace()
    server = Path(workspace) / "servers" / "lakeside_server.py"
    if mcp and not server.exists():                 # running the cell again keeps your edits
        server.parent.mkdir(parents=True, exist_ok=True)
        server.write_text(_SERVER.read_text(encoding="utf-8"), encoding="utf-8")
    if provider() == "offline":
        return "offline: no Codex installed, run_harness replays a recorded run"
    if not shutil.which("codex"):
        target = Path("/opt/codex")
        target.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(CODEX_URL) as response, tarfile.open(fileobj=response, mode="r|gz") as tar:
            tar.extractall(target, filter="data")
        os.environ["PATH"] = f"{target / 'bin'}:{os.environ['PATH']}"
    model = model or os.environ.get("AZURE_OPENAI_CHAT_DEPLOYMENT", COURSE_AZURE["AZURE_OPENAI_CHAT_DEPLOYMENT"])
    home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text(codex_config(os.environ["AZURE_OPENAI_ENDPOINT"], model, workspace, mcp))
    return subprocess.run(["codex", "--version"], capture_output=True, text=True).stdout.strip()


@dataclass
class HarnessRun:
    """One `codex exec --json` run: the final answer and what the agent did on the way."""
    final: str
    events: list[dict] = field(default_factory=list)
    skills_loaded: list[str] = field(default_factory=list)
    tools_called: list[str] = field(default_factory=list)
    files_read: list[str] = field(default_factory=list)
    outside: list[str] = field(default_factory=list)  # commands that looked beyond the workspace
    subagents: int = 0
    usage: dict = field(default_factory=dict)
    hook_blocks: list[str] = field(default_factory=list)
    error: str = ""                                  # why the run failed (key, quota, timeout); empty if it did not

    @classmethod
    def from_jsonl(cls, text: str, stderr: str = "", workspace: str | Path = DEFAULT_WORKSPACE) -> HarnessRun:
        events = [json.loads(line) for line in text.splitlines() if line.strip().startswith("{")]
        events = [e for e in events if e.get("item", {}).get("type") != "error"]   # warnings, not failures
        run = cls(final="", events=events)
        prefix, last_error = str(Path(workspace)) + "/", ""
        for e in events:
            item = e.get("item", {})
            if e.get("type") == "turn.completed":
                run.usage = e.get("usage", {})
            elif e.get("type") == "turn.failed":
                run.error = e.get("error", {}).get("message", "the turn failed")
            elif e.get("type") == "error":                # also warnings and reconnects: counts only if the turn
                last_error = e.get("message", "error")    # never completed
            if e.get("type") != "item.completed":
                continue
            kind = item.get("type")
            if kind == "agent_message":
                run.final = item.get("text", "")
            elif kind == "mcp_tool_call" and item.get("tool") not in run.tools_called:
                run.tools_called.append(item["tool"])
            elif kind == "collab_tool_call" and item.get("tool") == "spawn_agent":
                run.subagents += 1
            elif kind == "command_execution":
                command = item.get("command", "")
                if _AROUND.search(_SHELL.sub("", command).replace(prefix, "").replace(prefix[:-1], ".")):
                    run.outside.append(command)
                for path in _PATH.findall(item.get("command", "")):
                    path = path.removeprefix(prefix)
                    skill = re.match(r"\.agents/skills/([\w-]+)/SKILL\.md$", path)
                    if skill and skill.group(1) not in run.skills_loaded:
                        run.skills_loaded.append(skill.group(1))
                    if path not in run.files_read:
                        run.files_read.append(path)
        if not run.error and last_error and not run.usage:
            run.error = last_error
        run.hook_blocks = [line.split("PreToolUse hook:", 1)[1].strip() for line in stderr.splitlines()
                           if "blocked by PreToolUse hook:" in line]
        return run

    def summary(self) -> str:
        if self.error:
            return f"ERROR: {self.error}\n(Check the key, the endpoint and the deployment name in the first cell.)"
        return (f"skills: {self.skills_loaded}  tools: {self.tools_called}  subagents: {self.subagents}  "
                f"hook blocks: {len(self.hook_blocks)}  tokens in/out: {self.usage.get('input_tokens', 0)}/"
                f"{self.usage.get('output_tokens', 0)}\n\n{self.final}")


def run_harness(prompt: str, cwd: str | Path | None = None, json: bool = True, timeout: int = 600) -> HarnessRun:
    """Run one prompt in the workspace with `codex exec`. Offline (CLAIMS_LAB_PROVIDER=offline) it returns a recorded
    run instead (triage of PKG-002), so notebooks run without a key.

    Sandbox: danger-full-access, because Codex's sandbox needs Linux namespaces that Colab does not allow
    (07_spike_harness.md). The Colab machine itself is the sandbox: it holds nothing but the workspace. On a laptop,
    set CLAIMS_LAB_CODEX_SANDBOX=workspace-write to use Codex's own sandbox instead."""
    if provider() == "offline":
        run = HarnessRun.from_jsonl(RECORDING.read_text(encoding="utf-8"))
        run.final = "[recorded run] " + run.final
        return run
    cwd = cwd or default_workspace()
    sandbox = os.environ.get("CLAIMS_LAB_CODEX_SANDBOX", "danger-full-access")
    cmd = ["codex", "exec", "--skip-git-repo-check", "--sandbox", sandbox,
           "--dangerously-bypass-hook-trust"] + (["--json"] if json else []) + [prompt]
    try:
        done = subprocess.run(cmd, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return HarnessRun(final="", error=f"no answer within {timeout} s; run the cell again or shorten the task")
    if not json:
        return HarnessRun(final=done.stdout, hook_blocks=[])
    run = HarnessRun.from_jsonl(done.stdout, done.stderr, workspace=cwd)
    if done.returncode and not run.error:
        run.error = (done.stderr.strip().splitlines() or [f"codex exited with code {done.returncode}"])[-1]
    return run
