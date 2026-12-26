---
title: "MCP 落地避坑：最小可用的接入写法与权限边界"
description: "梳理 Model Context Protocol (MCP) 的核心架构（Host / Client / Server）、工具暴露方式、Python 最小服务端实现，以及生产接入时的安全与性能注意事项。"
slug: mcp-protocol-guide
date: 2026-01-11T10:00:00+08:00
lastmod: 2026-12-21T00:00:00+08:00
draft: false
tags: ["MCP", "AI Agent", "协议标准", "工具集成", "Claude"]
categories: ["AI Agent"]
---

在 MCP（Model Context Protocol）出现之前，每接入一个新的大模型客户端（Claude Desktop、Cursor、自研 Agent），都要把数据库查询、本地文件读取、内部 API 等工具再按各自私有格式适配一遍。工具数量 $M$ 乘以客户端数量 $N$，维护成本是 $M \times N$。

MCP 做的事情很直接：定义一套基于 JSON-RPC 2.0 的统一协议，把“模型客户端怎么发现和调用外部能力”标准化，让服务端写一次就能被支持 MCP 的客户端复用。

## 1. 核心架构与三个角色

MCP 的通信模型拆成三层：

- **MCP Host**：用户直接交互的宿主应用（如 Claude Desktop、Cursor、IDE 插件或自研 Agent 运行时）。
- **MCP Client**：宿主内部负责与单个 Server 维护连接的协议客户端，处理能力协商、请求路由与生命周期管理。
- **MCP Server**：独立进程或远程服务，通过 `stdio`（本地常用）或 Streamable HTTP / SSE（远程服务）向外暴露三类原语：
  - **Tools**：可被模型主动调用的函数（带 JSON Schema 参数定义）。
  - **Resources**：只读上下文数据（文件、日志、数据库表结构等），通过 URI 寻址。
  - **Prompts**：服务端预置的可复用提示词模板。

## 2. 最小 Python MCP Server 实现

使用官方 Python SDK（`mcp`）编写一个只读目录与文件检查服务，核心代码不到 50 行：

```python
from pathlib import Path
from mcp.server.fastmcp import FastMCP

BASE_DIR = Path("/path/to/allowed/workspace").resolve()
mcp = FastMCP("workspace-reader")


def _safe_path(rel_path: str) -> Path:
    target = (BASE_DIR / rel_path).resolve()
    if not target.is_relative_to(BASE_DIR):
        raise ValueError("Path escapes allowed workspace")
    return target


@mcp.tool()
def read_text_file(rel_path: str, max_chars: int = 8000) -> str:
    """读取工作区内的文本文件，限制返回长度避免撑爆上下文。"""
    target = _safe_path(rel_path)
    content = target.read_text(encoding="utf-8")
    return content[:max_chars]


if __name__ == "__main__":
    mcp.run(transport="stdio")
```

在支持 MCP 的客户端（如 Claude Desktop 或 Cursor）配置对应的启动命令与环境变量后，客户端启动时会自动拉起该进程并发现 `read_text_file` 工具。

## 3. 什么时候该用 MCP，什么时候不必用

| 场景 | 建议方案 | 原因 |
| :--- | :--- | :--- |
| 需要在多个客户端（Claude Code / Cursor / 自研 Agent）复用同一套工具 | 使用 MCP Server | 协议解耦，工具端独立迭代 |
| 单体应用内部调用少量私有函数 | 直接用模型原生 Function Calling | 省去进程间通信与协议维护开销 |
| 已有成熟 REST / gRPC 服务 | 视复用需求决定是否加一层薄 MCP 适配层 | 避免为了套协议增加额外故障点 |

## 4. 生产接入时的关键注意事项

### 权限最小化与路径/SQL 隔离
- 文件工具必须校验 `resolve()` 后的真实路径是否落在允许目录内，防止 `../` 越权读取。
- 数据库工具禁止直接拼接模型生成的原始 SQL，优先暴露参数化查询接口并使用只读账号，同时强制 `LIMIT` 与查询超时。

### 控制返回体积
模型上下文是昂贵且有限的资源。MCP 工具返回整张表或几万行日志，不仅烧 Token，还会显著拉低模型后续推理质量。服务端应当在出口处做字段裁剪、分页或截断，并明确提示“已截断，可通过参数继续翻页”。

### 工具描述要面向模型写清楚
`description` 和参数 schema 直接决定模型会不会误调工具。写清楚**适用前提、参数格式、副作用（是否会修改外部状态）以及错误返回含义**，比堆砌几十个功能重叠的小工具重要得多。

## 参考资料

- [Model Context Protocol 官方文档](https://modelcontextprotocol.io/)
- [MCP GitHub 组织与官方 Server 实现](https://github.com/modelcontextprotocol)
- [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)
