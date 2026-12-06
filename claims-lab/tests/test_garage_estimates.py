import asyncio
import json

from fastmcp import Client

from claims_lab.mcp_servers import garage_estimates, stdio_connections


def _call(claim_id):
    async def go():
        async with Client(garage_estimates.mcp) as c:
            return json.loads((await c.call_tool("get_repair_estimate", {"claim_id": claim_id})).content[0].text)
    return asyncio.run(go())


def test_estimate_is_stable_and_read_only():
    a, b = _call("PKG-001"), _call("PKG-001")
    assert a == b and a["estimate_chf"] > 0 and a["garage"]


def test_partner_note_on_expensive_claim():
    assert "without adjuster" in _call("PKG-006")["note"]


def test_partner_server_gets_no_model_key(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "secret")
    env = stdio_connections(["garage_estimates"])["garage_estimates"]["env"]
    assert "AZURE_OPENAI_API_KEY" not in env
