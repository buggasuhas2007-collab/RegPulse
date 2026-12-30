"""
MCP Database Client
===================
Async interface that agents use to call DB tools via MCP.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from mcp import StdioServerParameters
from mcp.client.session import ClientSession
from mcp.client.stdio import stdio_client

logger = logging.getLogger(__name__)

_SERVER_SCRIPT = str(Path(__file__).parent / "db_server.py")


class DBClient:
    """Thin async wrapper around the MCP client session."""

    def __init__(self):
        self._server_params = StdioServerParameters(
            command=sys.executable,
            args=[_SERVER_SCRIPT],
        )
        self._cm = None
        self._session: Optional[ClientSession] = None

    async def __aenter__(self) -> "DBClient":
        self._cm = stdio_client(self._server_params)
        read, write = await self._cm.__aenter__()
        self._session = ClientSession(read, write)
        await self._session.__aenter__()
        await self._session.initialize()
        return self

    async def __aexit__(self, *args):
        if self._session:
            try:
                await self._session.__aexit__(*args)
            except Exception:
                pass
        if self._cm:
            try:
                await self._cm.__aexit__(*args)
            except Exception:
                pass

    async def _call(self, tool_name: str, args: Dict[str, Any]) -> Any:
        result = await self._session.call_tool(tool_name, arguments=args)
        if result.content:
            text = result.content[0].text
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return text
        return None

    async def upsert_regulation_record(self, **kwargs) -> str:
        return await self._call("upsert_regulation_record", kwargs)

    async def update_regulation_status(self, **kwargs) -> str:
        return await self._call("update_regulation_status", kwargs)

    async def get_team_regulations(self, team_id: str) -> List[Dict]:
        result = await self._call("get_team_regulations", {"team_id": team_id})
        return result if isinstance(result, list) else []

    async def get_regulation_records(self, task_id: str) -> List[Dict]:
        result = await self._call("get_regulation_records", {"task_id": task_id})
        return result if isinstance(result, list) else []

    async def upsert_team(self, **kwargs) -> str:
        return await self._call("upsert_team", kwargs)

    async def get_all_teams(self) -> List[Dict]:
        result = await self._call("get_all_teams", {})
        return result if isinstance(result, list) else []