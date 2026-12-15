"""End to end: start the MCP server over stdio and call every tool as an agent would."""
import sys
from pathlib import Path

import anyio
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

ROOT = Path(__file__).resolve().parent.parent


async def call_all():
    params = StdioServerParameters(command=sys.executable, args=["-W", "ignore", str(ROOT / "mcp_server.py")], cwd=ROOT)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = sorted(t.name for t in (await session.list_tools()).tools)
            listed = await session.call_tool("list_findings", {})
            explained = await session.call_tool("explain_finding", {"name": "delayed_free"})
            leak = await session.call_tool("compare", {"name": "leak_loss_accumulation"})
            delayed = await session.call_tool("compare", {"name": "delayed_free"})
            bad_name = await session.call_tool("explain_finding", {"name": "no_such_finding"})
            bad_variant = await session.call_tool("run_check", {"name": "delayed_free", "variant": "sideways"})
            missing_arg = await session.call_tool("run_check", {"name": "delayed_free"})
            return tools, listed, explained, leak, delayed, bad_name, bad_variant, missing_arg


def test_agent_can_find_and_verify_fixes():
    tools, listed, explained, leak, delayed, bad_name, bad_variant, missing_arg = anyio.run(call_all)

    assert tools == ["compare", "explain_finding", "list_findings", "run_check"]
    assert len(listed.structured_content["findings"]) == 3
    assert "one iteration late" in explained.structured_content["cause"]

    # The leak grows 36 MB per batch before the fix and not at all after.
    assert leak.structured_content["before"] == 360
    assert leak.structured_content["after"] == 0
    assert leak.structured_content["fix_works"] is True

    # The delayed free holds about one batch of logits plus probs (196 MB) at the peak.
    assert 190 <= delayed.structured_content["before"] <= 205
    assert delayed.structured_content["after"] <= 5

    # Bad input comes back as a tool error the agent can read, not a crash.
    assert bad_name.is_error
    assert bad_variant.is_error
    assert missing_arg.is_error
