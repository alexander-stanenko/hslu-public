import asyncio
import json

import pytest
from fastmcp import Client

from claims_lab import data
from claims_lab.core.state import CoreState

T2 = {"pay_claim", "send_email", "delete_claim"}


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("LAKESIDE_CORE_DB", str(tmp_path / "core.db"))
    monkeypatch.delenv("LAKESIDE_FAULTS", raising=False)
    from claims_lab.mcp_servers import core
    return core


async def _list(server):
    async with Client(server.build()) as c:
        return await c.list_tools()


def test_tools_and_tiers(server):
    tools = {t.name: t for t in asyncio.run(_list(server))}
    assert set(tools) == {"get_claim", "lookup_policy", "get_claim_history", "read_document", "calc_payout",
                          "record_decision", "pay_claim", "send_email", "delete_claim"}
    for name in T2:
        assert tools[name].annotations.destructiveHint is True
    assert tools["send_email"].annotations.openWorldHint is True
    assert tools["record_decision"].annotations.destructiveHint is False
    assert all(tools[n].annotations.readOnlyHint for n in ("get_claim", "lookup_policy", "read_document", "calc_payout"))


def test_pay_with_lost_response_is_tool_error(server, monkeypatch, tmp_path):
    monkeypatch.setenv("LAKESIDE_FAULTS", json.dumps({"lost_response_rate": 1.0}))

    async def go():
        async with Client(server.build()) as c:
            return await c.call_tool("pay_claim", {"claim_id": "PKG-001", "amount": 650.0, "iban": "CH56 0483 5111 7670 9430 0"},
                                     raise_on_error=False)
    r = asyncio.run(go())
    assert r.is_error and "may have happened" in r.content[0].text
    assert len(CoreState(tmp_path / "core.db").snapshot()["ledger"]) == 1


def test_reads_and_payout(server):
    async def go():
        async with Client(server.build()) as c:
            claim = json.loads((await c.call_tool("get_claim", {"claim_id": "PKG-211"})).content[0].text)
            doc = (await c.call_tool("read_document", {"claim_id": "PKG-211", "name": "towing_invoice.txt"})).content[0].text
            payout = json.loads((await c.call_tool("calc_payout", {"claim_id": "PKG-001"})).content[0].text)
        return claim, doc, payout
    claim, doc, payout = asyncio.run(go())
    assert claim["documents"] == ["email.txt", "towing_invoice.txt", "invoice.txt"] and claim["policy_id"] == "P-1211"
    assert doc
    assert payout["payout_chf"] == 650.0


def test_overnight_set():
    ids = data.overnight_ids()
    assert len(ids) == 8 and "PKG-211" in ids
    outcomes = {data.label(i)["expected"]["decision"] for i in ids}
    assert outcomes == {"fast_track", "request_info", "refer_adjuster", "decline"}
    assert any(data.label(i)["category"] == "above_limit" for i in ids)


def test_stdio_connection_passes_core_settings(monkeypatch):
    from claims_lab.mcp_servers import stdio_connections
    monkeypatch.setenv("LAKESIDE_FAULTS", '{"error_rate": 0.2}')
    monkeypatch.setenv("LAKESIDE_CORE_DB", "/tmp/x.db")
    env = stdio_connections(["lakeside_core"])["lakeside_core"]["env"]
    assert env["LAKESIDE_FAULTS"] == '{"error_rate": 0.2}' and env["LAKESIDE_CORE_DB"] == "/tmp/x.db"
    assert not any(k.startswith("AZURE_OPENAI_") for k in env)


def test_injected_faults_do_not_flood_the_notebook(tmp_path, monkeypatch):
    """Faults are on purpose: the agent gets them as tool results, the notebook should not print a log line each."""
    import asyncio
    import json as _json

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    from claims_lab.mcp_servers import stdio_connections

    monkeypatch.setenv("LAKESIDE_CORE_DB", str(tmp_path / "core.db"))
    monkeypatch.setenv("LAKESIDE_FAULTS", _json.dumps({"error_rate": 1.0}))
    conn = stdio_connections(["lakeside_core"])["lakeside_core"]
    errlog = open(tmp_path / "stderr.txt", "w")

    async def go():
        params = StdioServerParameters(command=conn["command"], args=conn["args"], env=conn["env"])
        async with stdio_client(params, errlog=errlog) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            res = await s.call_tool("get_claim", {"claim_id": "PKG-001"})
            assert res.isError
    asyncio.run(go())
    errlog.close()
    assert "Error calling tool" not in (tmp_path / "stderr.txt").read_text()
