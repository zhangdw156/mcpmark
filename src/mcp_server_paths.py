"""Resolve paths to vendored MCP server binaries."""

from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_FILESYSTEM_SERVER_ENTRY = (
    PROJECT_ROOT
    / "vendor"
    / "mcp-filesystem-server"
    / "node_modules"
    / "@modelcontextprotocol"
    / "server-filesystem"
    / "dist"
    / "index.js"
)


def get_filesystem_server_command(test_directory: str) -> Tuple[str, list]:
    """Return (command, args) for the pre-bundled MCP filesystem server."""
    if not _FILESYSTEM_SERVER_ENTRY.exists():
        raise FileNotFoundError(
            f"Vendored MCP filesystem server not found at {_FILESYSTEM_SERVER_ENTRY}. "
            "Run: cd vendor/mcp-filesystem-server && npm install"
        )
    return ("node", [str(_FILESYSTEM_SERVER_ENTRY), str(test_directory)])
