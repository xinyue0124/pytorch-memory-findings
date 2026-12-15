"""MCP server: lets an AI agent run the memory findings and read their diagnosis.

Run with: uv run python mcp_server.py   (stdio transport)
"""
import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).parent / "findings"))

from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import checks  # noqa: E402

FindingName = Literal["leak_loss_accumulation", "delayed_free", "unnecessary_copies"]


class FindingSummary(BaseModel):
    name: str
    kind: str
    file: str


class FindingList(BaseModel):
    findings: list[FindingSummary]


class Diagnosis(BaseModel):
    name: str
    kind: str
    file: str
    symptom: str
    cause: str
    fix: str
    metric: str


class Measurement(BaseModel):
    finding: str
    variant: str
    device: str
    metric: str
    value: float
    per_batch_mb: list[int] | None = None


class Comparison(BaseModel):
    name: str
    metric: str
    before: float
    after: float
    fix_works: bool


server = MCPServer("pytorch-memory-findings")


def _measure(name: str, variant: str) -> Measurement:
    try:
        r = checks.run(name, variant)
    except ValueError as e:
        raise ToolError(str(e)) from e
    value = r.get("growth_mb", r.get("peak_mb", r.get("seconds")))
    return Measurement(finding=name, variant=variant, device=r["device"], metric=r["metric"], value=value, per_batch_mb=r.get("per_batch_mb"))


@server.tool()
def list_findings() -> FindingList:
    """List the memory findings this server can reproduce, with their kind and file."""
    return FindingList(findings=[FindingSummary(name=n, kind=f["kind"], file=f["file"]) for n, f in checks.FINDINGS.items()])


@server.tool()
def explain_finding(name: FindingName) -> Diagnosis:
    """Return the symptom, cause and fix for one finding."""
    return Diagnosis(name=name, **checks.FINDINGS[name])


@server.tool()
def run_check(name: FindingName, variant: Literal["before", "after"]) -> Measurement:
    """Run one finding on this machine's GPU, 'before' (the bug) or 'after' (the fix), and return the measured number."""
    return _measure(name, variant)


@server.tool()
def compare(name: FindingName) -> Comparison:
    """Run a finding before and after the fix, and report whether the fix lowered the metric."""
    before, after = _measure(name, "before"), _measure(name, "after")
    return Comparison(name=name, metric=before.metric, before=before.value, after=after.value, fix_works=after.value < before.value)


if __name__ == "__main__":
    server.run()
