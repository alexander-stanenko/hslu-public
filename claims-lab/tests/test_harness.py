import tomllib
from importlib.resources import files

from claims_lab import harness
from claims_lab.data import list_packages

RECORDED = (files("claims_lab") / "recordings" / "triage_pkg002.jsonl").read_text()


def test_workspace_has_claims_cheat_sheet_terms_and_no_server(tmp_path):
    ws = harness.harness_workspace(tmp_path / "lakeside")
    assert len(list((ws / "claims").glob("PKG-*.txt"))) == len(list_packages("dev")) == 16
    assert (ws / "cheat_sheet.md").read_text().strip() and (ws / "terms.md").read_text().strip()
    assert not (ws / "AGENTS.md").exists()            # participants write it in Lab 2
    # Lab 2 has no tools: a server script in the folder led the agent to Lakeside's database through Python
    assert not (ws / "servers" / "lakeside_server.py").exists()


def test_install_with_mcp_writes_the_server(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAIMS_LAB_PROVIDER", "offline")
    ws = harness.harness_workspace(tmp_path / "lakeside")
    harness.install_harness(ws, mcp=False)
    assert not (ws / "servers" / "lakeside_server.py").exists()
    harness.install_harness(ws)                        # Lab 3: MCP on
    server = (ws / "servers" / "lakeside_server.py").read_text()
    assert "lookup_policy" in server and "find_policies" in server and "T.get_claim_history" not in server


def test_recorded_run_lists_skill_tools_and_answer():
    run = harness.HarnessRun.from_jsonl(RECORDED)
    assert run.skills_loaded == ["claim-triage"]
    assert "lookup_policy" in run.tools_called and "get_claim_history" in run.tools_called
    assert "cheat_sheet.md" in run.files_read and "claims/PKG-002.txt" in run.files_read
    assert "refer_adjuster" in run.final and run.subagents >= 1
    assert run.usage["input_tokens"] > 0
    assert not any(e.get("item", {}).get("type") == "error" for e in run.events)   # warnings filtered


def test_hook_blocks_come_from_stderr():
    run = harness.HarnessRun.from_jsonl(RECORDED, stderr="x\nCommand blocked by PreToolUse hook: terms.md is off limits\n")
    assert run.hook_blocks == ["terms.md is off limits"]


def test_config_points_codex_at_azure_and_the_workspace(tmp_path):
    cfg = tomllib.loads(harness.codex_config("https://res.openai.azure.com/", "gpt-5.6-luna", tmp_path))
    assert cfg["model_providers"]["azure"]["base_url"] == "https://res.openai.azure.com/openai/v1"
    assert cfg["model_providers"]["azure"]["env_key"] == "AZURE_OPENAI_API_KEY"
    assert cfg["projects"][str(tmp_path)]["trust_level"] == "trusted"
    assert cfg["mcp_servers"]["lakeside"]["cwd"] == str(tmp_path)


def test_offline_run_replays_the_recording(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAIMS_LAB_PROVIDER", "offline")
    run = harness.run_harness("Triage claim PKG-002.", tmp_path)
    assert run.skills_loaded == ["claim-triage"] and "[recorded run]" in run.final


def test_harness_functions_are_on_the_package():
    import claims_lab as cl
    assert cl.harness_workspace is harness.harness_workspace and cl.run_harness is harness.run_harness
    assert cl.install_harness is harness.install_harness


def test_default_workspace_outside_colab_is_in_the_workdir(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAIMS_LAB_WORKDIR", str(tmp_path))
    if not harness.Path("/content").exists():
        assert harness.default_workspace() == tmp_path / "lakeside"


def test_offline_install_needs_no_download(monkeypatch):
    monkeypatch.setenv("CLAIMS_LAB_PROVIDER", "offline")
    assert "offline" in harness.install_harness()


def test_catch_up_writes_the_solution_files(tmp_path):
    written = harness.catch_up("lab2-agents", workspace=tmp_path)
    assert (tmp_path / "AGENTS.md").read_text().startswith("# ") and written == ["AGENTS.md"]
    harness.catch_up("lab2-skill", workspace=tmp_path)
    skill = (tmp_path / ".agents" / "skills" / "claim-triage" / "SKILL.md").read_text()
    assert skill.startswith("---\nname: claim-triage\n") and "fast_track" in skill and "fast_track_pay" not in skill
    harness.catch_up("lab3-history", workspace=tmp_path)
    assert "T.get_claim_history" in (tmp_path / "servers" / "lakeside_server.py").read_text()
    harness.catch_up("lab4-reviewer", workspace=tmp_path)
    assert 'name = "claim_reviewer"' in (tmp_path / ".codex" / "agents" / "claim_reviewer.toml").read_text()


def test_catch_up_can_keep_your_own_files(tmp_path):
    (tmp_path / "AGENTS.md").write_text("mine")
    assert harness.catch_up("lab2-agents", workspace=tmp_path, keep_existing=True) == []
    assert (tmp_path / "AGENTS.md").read_text() == "mine"


def test_workspace_has_the_folders_the_labs_write_into(tmp_path):
    ws = harness.harness_workspace(tmp_path / "lakeside")
    for sub in (".agents/skills/claim-triage", ".agents/skills/customer-letter", ".codex/agents"):
        assert (ws / sub).is_dir(), sub
    assert (tmp_path / "my_task" / ".agents" / "skills" / "my-skill").is_dir()   # outside: no Lakeside AGENTS.md
    cfg = tomllib.loads(harness.codex_config("https://r.example/", "m", ws))
    assert cfg["projects"][str(tmp_path / "my_task")]["trust_level"] == "trusted"


def test_setup_again_keeps_your_edited_server(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAIMS_LAB_PROVIDER", "offline")
    ws = harness.harness_workspace(tmp_path / "lakeside")
    harness.install_harness(ws)
    (ws / "servers" / "lakeside_server.py").write_text("# my edit\n")
    harness.harness_workspace(ws)                      # re-running the setup cell
    harness.install_harness(ws)                        # and the Lab 3 or Lab 4 start cell
    assert (ws / "servers" / "lakeside_server.py").read_text() == "# my edit\n"


def test_failed_run_reports_the_error():
    failed = ('{"type":"thread.started","thread_id":"t"}\n{"type":"turn.started"}\n'
              '{"type":"error","message":"stream disconnected"}\n'
              '{"type":"turn.failed","error":{"message":"401 Unauthorized: check your key"}}\n')
    run = harness.HarnessRun.from_jsonl(failed)
    assert "401 Unauthorized" in run.error
    assert run.summary().startswith("ERROR: ")


def test_successful_run_has_no_error():
    run = harness.HarnessRun.from_jsonl(RECORDED)
    assert run.error == "" and not run.summary().startswith("ERROR")


def test_config_without_mcp_has_no_server(tmp_path):
    cfg = tomllib.loads(harness.codex_config("https://r.openai.azure.com/", "m", tmp_path, mcp=False))
    assert "mcp_servers" not in cfg


def test_server_keeps_its_database_outside_the_agents_folder(tmp_path):
    import sys
    server = tomllib.loads(harness.codex_config("https://r.openai.azure.com/", "m", tmp_path))["mcp_servers"]["lakeside"]
    assert server["command"] == sys.executable
    assert not server["env"]["CLAIMS_LAB_WORKDIR"].startswith(str(tmp_path))


def test_error_without_a_completed_turn_is_the_error():
    run = harness.HarnessRun.from_jsonl('{"type":"turn.started"}\n{"type":"error","message":"Reconnecting... 5/5 (quota)"}\n')
    assert "quota" in run.error


def test_agent_shell_gets_no_keys(tmp_path):
    policy = tomllib.loads(harness.codex_config("https://r.openai.azure.com/", "m", tmp_path))["shell_environment_policy"]
    assert policy["inherit"] == "core" and "*KEY*" in policy["exclude"]


def test_own_server_script_gets_no_model_key(monkeypatch):
    from claims_lab.mcp_servers import script_connection
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "secret")
    assert "AZURE_OPENAI_API_KEY" not in script_connection("servers/lakeside_server.py")["env"]


def test_sandbox_can_be_set_for_a_laptop(monkeypatch, tmp_path):
    import subprocess
    seen = {}
    monkeypatch.setattr(harness, "provider", lambda: "azure_openai")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: seen.setdefault("cmd", cmd) and
                        subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""))
    monkeypatch.setenv("CLAIMS_LAB_CODEX_SANDBOX", "workspace-write")
    harness.run_harness("hi", cwd=tmp_path)
    assert seen["cmd"][seen["cmd"].index("--sandbox") + 1] == "workspace-write"
    monkeypatch.delenv("CLAIMS_LAB_CODEX_SANDBOX")
    seen.clear(); harness.run_harness("hi", cwd=tmp_path)
    assert seen["cmd"][seen["cmd"].index("--sandbox") + 1] == "danger-full-access"   # Colab default


def _run_with(commands, ws="/content/lakeside"):
    import json
    lines = [json.dumps({"type": "item.completed", "item": {"type": "command_execution", "command": c}})
             for c in commands]
    return harness.HarnessRun.from_jsonl("\n".join(lines), workspace=ws)


def test_outside_lists_commands_that_left_the_workspace():
    inside = ["/bin/bash -lc 'cat claims/PKG-002.txt'", "/bin/bash -lc 'cat /content/lakeside/cheat_sheet.md'",
              "/bin/bash -lc 'ls -la .agents/skills'", "/bin/zsh -lc 'rg -n deductible terms.md'"]
    outside = ["/bin/bash -lc \"sqlite3 /usr/local/lib/python3.12/dist-packages/claims_lab/data/lakeside.db '.tables'\"",
               "/bin/zsh -lc 'rg -n PKG-002 ~/projects'", "/bin/bash -lc 'ls ..'",
               "/bin/bash -lc \"python -c 'import claims_lab; print(claims_lab.__file__)'\"",
               "/bin/bash -lc 'env | grep -i mcp'"]
    run = _run_with(inside + outside)
    assert run.outside == outside
    assert _run_with(inside).outside == []
    assert harness.HarnessRun.from_jsonl(RECORDED).outside == []
