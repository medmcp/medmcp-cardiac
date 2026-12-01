"""MCP server entrypoint for medmcp-cardiac."""

from importlib.resources import files as _pkg_files

from mcp.server.fastmcp import FastMCP

from medmcp_cardiac import __version__
from medmcp_cardiac.effects import tool_effect
from medmcp_cardiac.tools import _warm
from medmcp_cardiac.tools.calcium import cardiac_calcium_score
from medmcp_cardiac.tools.function import cardiac_function
from medmcp_cardiac.tools.regional import regional_wall_analysis
from medmcp_cardiac.tools.segmentation import (
    RUNNER,
    RUNNER_PRELOAD,
    segment_cine_lax4c,
    segment_cine_sax,
)

mcp = FastMCP("medmcp-cardiac")

# Report this stack's own version in the MCP handshake (serverInfo.version). FastMCP
# takes no version argument and otherwise reports the mcp library's version.
mcp._mcp_server.version = __version__  # pyright: ignore[reportPrivateUsage]

mcp.add_tool(segment_cine_sax, **tool_effect("writes_new", "gpu"))
mcp.add_tool(segment_cine_lax4c, **tool_effect("writes_new", "gpu"))
mcp.add_tool(cardiac_function, **tool_effect("writes_new", "cpu"))
mcp.add_tool(regional_wall_analysis, **tool_effect("writes_new", "cpu"))
mcp.add_tool(cardiac_calcium_score, **tool_effect("writes_new", "cpu"))


def server_config() -> dict[str, object]:
    """Return MCP server metadata for autodiscovery by the local agent."""
    return {
        "name": "medmcp-cardiac",
        "command": "medmcp-cardiac",
        # A 30-frame cine is well under a minute on a GPU, but on CPU every frame is a
        # few forward passes of a 100M-parameter network and a series can take an hour.
        # Keep in sync with the Dockerfile label and segmentation.SUBPROCESS_TIMEOUT_SEC.
        "tool_timeout_sec": 3600.0,
        "skills_path": str(_pkg_files("medmcp_cardiac") / "skills"),
    }


def main() -> None:
    """Launch the MCP server over stdio (JSON-RPC)."""
    if _warm.enabled():
        # Kept warm for a batch: import torch and the model code while the server
        # starts answering, so the first segmentation does not wait for it.
        _warm.start(RUNNER, RUNNER_PRELOAD)
    mcp.run(transport="stdio")
