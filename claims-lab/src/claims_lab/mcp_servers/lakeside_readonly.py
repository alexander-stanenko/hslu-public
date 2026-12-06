"""MCP server 'lakeside': Lakeside's claims system, read only (Day 1, Lab 3).

Twenty lines on purpose: participants open it, add `get_claim_history` themselves, and restart the harness.

Run as a separate process (stdio):  python lakeside_server.py   (harness_workspace copies this file there)
"""
from fastmcp import FastMCP

from claims_lab import tools as T

mcp = FastMCP("lakeside", instructions="Lakeside Insurance's policies and claims. Read only.")
READ_ONLY = {"readOnlyHint": True}

mcp.tool(T.lookup_policy, annotations=READ_ONLY)
mcp.tool(T.find_policies, annotations=READ_ONLY)
# Lab 3, Part 2: add get_claim_history here, in the same way

if __name__ == "__main__":
    mcp.run(show_banner=False)
