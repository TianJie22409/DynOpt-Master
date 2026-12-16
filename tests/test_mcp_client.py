"""第 9 关零 Token 单元测试：配置驱动外部科研 MCP（stdio / streamable_http / sse 解析、真实本地协议握手、工具过滤与故障优雅降级）。"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from dynopt.agents import build_research_team
from dynopt.config import load_settings
from dynopt.mcp_client import (
    MCPServerEntry,
    MCPServersConfig,
    ResearchMCPManager,
    load_mcp_config,
)
from dynopt.mcp_client.arxiv_server import parse_arxiv_atom_feed


def test_load_mcp_config_handles_missing_file_both_schemas_and_env_expansion(
    tmp_path: Path, monkeypatch
) -> None:
    """验证缺配置文件优雅空降级、两种 JSON 格式兼容、环境变量展开，以及项目根目录真实配置完整。"""
    settings = load_settings()

    # 1. 配置文件不存在 -> 优雅返回空配置不崩溃
    empty_cfg = load_mcp_config(tmp_path / "does_not_exist.json", settings=settings)
    assert empty_cfg.servers == []

    # 2. 标准 servers 列表格式 + 占位符展开（含环境变量密钥）
    monkeypatch.setenv("TEST_LACUNA_TOKEN", "demo-token-999")
    std_file = tmp_path / "std_mcp.json"
    std_file.write_text(
        json.dumps(
            {
                "servers": [
                    {
                        "name": "local_stdio",
                        "transport": "stdio",
                        "command": "${SCIENCE_PYTHON}",
                        "args": ["-B", "-m", "demo"],
                        "cwd": "${PROJECT_ROOT}",
                    },
                    {
                        "name": "remote_http",
                        "transport": "streamable_http",
                        "url": "https://example.com/api/mcp",
                        "headers": {"Authorization": "Bearer ${TEST_LACUNA_TOKEN}"},
                        "allowed_tools": ["search_lacuna"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    std_cfg = load_mcp_config(std_file, settings=settings)
    assert len(std_cfg.servers) == 2
    assert std_cfg.servers[0].command and "python" in std_cfg.servers[0].command.lower()
    assert std_cfg.servers[0].cwd == str(settings.project_root.resolve())
    assert std_cfg.servers[1].headers["Authorization"] == "Bearer demo-token-999"
    assert std_cfg.servers[1].allowed_tools == ["search_lacuna"]

    # 3. 兼容 Cursor / Claude Desktop 风格的 mcpServers 字典格式
    cursor_file = tmp_path / "cursor_mcp.json"
    cursor_file.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "lacuna-research": {
                        "url": "https://lacuna.tiptreesystems.com/api/mcp",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    cursor_cfg = load_mcp_config(cursor_file, settings=settings)
    assert len(cursor_cfg.servers) == 1
    assert cursor_cfg.servers[0].name == "lacuna-research"
    assert cursor_cfg.servers[0].transport == "streamable_http"

    # 4. 校验项目根目录真实 mcp_servers.json 同时配置了 stdio(arxiv) 与 streamable_http(lacuna)
    root_cfg = load_mcp_config(settings.project_root / "mcp_servers.json", settings=settings)
    by_name = {s.name: s for s in root_cfg.servers}
    assert "arxiv_research" in by_name and by_name["arxiv_research"].transport == "stdio"
    assert "lacuna_research" in by_name and by_name["lacuna_research"].transport == "streamable_http"
    assert by_name["lacuna_research"].url == "https://lacuna.tiptreesystems.com/api/mcp"


def test_parse_arxiv_atom_feed_extracts_metadata() -> None:
    """验证 arXiv Atom XML 确定性解析逻辑（零网络依赖）。"""
    sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2401.12345v2</id>
        <updated>2024-02-01T10:00:00Z</updated>
        <published>2024-01-22T09:00:00Z</published>
        <title>Physics-Informed Neural Operators for
          Mean-Field Games</title>
        <summary>We study coupled HJB and FPK equations.</summary>
        <author><name>Alice Zhang</name></author>
        <author><name>Bob Li</name></author>
        <link title="pdf" href="https://arxiv.org/pdf/2401.12345v2.pdf" rel="related" type="application/pdf"/>
        <category term="math.OC"/>
        <category term="cs.LG"/>
      </entry>
    </feed>
    """
    papers = parse_arxiv_atom_feed(sample_xml)
    assert len(papers) == 1
    p = papers[0]
    assert p["arxiv_id"] == "2401.12345v2"
    assert p["title"] == "Physics-Informed Neural Operators for Mean-Field Games"
    assert p["authors"] == ["Alice Zhang", "Bob Li"]
    assert p["categories"] == ["math.OC", "cs.LG"]
    assert p["pdf_url"].endswith("2401.12345v2.pdf")


def test_real_local_stdio_mcp_handshake_tool_filter_and_fault_isolation(tmp_path: Path) -> None:
    """零外网实测：真实本地 stdio MCP 协议握手、工具白名单过滤、与坏 stdio/坏 HTTP 混配时的单点优雅降级。"""
    dummy_server_py = tmp_path / "dummy_stdio_mcp.py"
    dummy_server_py.write_text(
        "from mcp.server.mcpserver import MCPServer\n"
        "srv = MCPServer('dummy_local')\n"
        "@srv.tool()\n"
        "def ping_echo(msg: str) -> str:\n"
        "    return f'ECHO:{msg}'\n"
        "@srv.tool()\n"
        "def hidden_secret_tool() -> str:\n"
        "    return 'SHOULD_BE_FILTERED'\n"
        "if __name__ == '__main__':\n"
        "    srv.run(transport='stdio')\n",
        encoding="utf-8",
    )

    cfg = MCPServersConfig(
        servers=[
            MCPServerEntry(
                name="dummy_stdio",
                transport="stdio",
                enabled=True,
                command=sys.executable,
                args=["-B", str(dummy_server_py)],
                timeout_seconds=10.0,
                allowed_tools=["ping_echo"],
            ),
            MCPServerEntry(
                name="broken_stdio",
                transport="stdio",
                enabled=True,
                command="definitely_nonexistent_mcp_cmd_xyz_999",
                args=[],
                timeout_seconds=2.0,
            ),
            MCPServerEntry(
                name="broken_http",
                transport="streamable_http",
                enabled=True,
                url="http://127.0.0.1:1/unreachable_mcp",
                timeout_seconds=1.5,
            ),
            MCPServerEntry(
                name="disabled_demo",
                transport="streamable_http",
                enabled=False,
                url="https://example.invalid/mcp",
            ),
        ]
    )

    async def _run() -> None:
        async with ResearchMCPManager(cfg, connect_timeout_seconds=8.0) as mgr:
            assert len(mgr.active_servers) == 1
            active = mgr.active_servers[0]
            assert active.name == "dummy_stdio"

            by_name = {s.name: s for s in mgr.statuses}
            assert by_name["dummy_stdio"].connected is True
            assert by_name["dummy_stdio"].tool_names == ["ping_echo"]
            assert by_name["broken_stdio"].connected is False and by_name["broken_stdio"].error
            assert by_name["broken_http"].connected is False and by_name["broken_http"].error
            assert by_name["disabled_demo"].enabled is False and by_name["disabled_demo"].connected is False

            # 真实通过 MCP stdio 协议调用 ping_echo 工具
            call_res = await active.call_tool("ping_echo", {"msg": "dynopt_stage9"})
            text_out = str(call_res)
            assert "ECHO:dynopt_stage9" in text_out

    asyncio.run(_run())


def test_coordinator_and_formulator_enforce_non_strict_mcp_schema_for_minimax() -> None:
    """铁律核验：挂载外部 MCP 时必须强制关闭 convert_schemas_to_strict 以兼容 MiniMax。"""
    team = build_research_team(model="dummy-model", mcp_servers=[])
    assert team.coordinator.mcp_config.get("convert_schemas_to_strict") is False
    assert team.formulator.mcp_config.get("convert_schemas_to_strict") is False
