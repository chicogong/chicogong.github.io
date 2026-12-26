---
title: "Claude Code 工程化配置：用 Hooks 兜底门禁，用 SubAgent 隔绝脏上下文"
description: "梳理 Claude Code 的四项进阶扩展能力：通过 MCP 接入外部数据源、用 Hooks 固定门禁检查、合理拆分 SubAgent 与维护 CLAUDE.md。"
slug: claude-code-advanced-features
date: 2025-12-26T10:00:00+08:00
lastmod: 2026-12-21T00:00:00+08:00
draft: false
weight: 1
tags: ["Claude Code", "MCP", "Hooks", "SubAgent", "AI编程"]
categories: ["开发指南"]
---

如果只把 Claude Code 当成命令行里的聊天框用，仓库稍微大一点就会撞上三个瓶颈：查不到外部系统的实时状态（数据库、Issue、日志）、每次改完都得手动催它跑格式化和单测、会话拉长后它开始遗忘仓库里的硬规矩。

Claude Code 提供的四套扩展机制——**MCP**、**Hooks**、**SubAgent** 和 **`CLAUDE.md` / Slash Commands**——分别把这几个问题从“靠嘴提醒”变成“靠机制约束”。


![Claude Code 四套扩展机制协作闭环](/images/diagrams/claude-code-hooks-loop.svg)

## 1. MCP：按需接入只读上下文，严控工具数量

通过 MCP（Model Context Protocol），可以把内部文档库、只读数据库、Issue Tracker 或浏览器调试能力直接挂进 Claude Code，省掉手动复制日志和 SQL 结果的来回。

在仓库根目录放一份团队共享的 `.mcp.json`（凭证一律走环境变量，不要硬编码进文件）：

```json
{
  "mcpServers": {
    "postgres-readonly": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-postgres", "${READONLY_DB_URL}"]
    }
  }
}
```

**避坑点：不要贪多。** 每个 MCP Server 暴露的工具 Schema 都会在会话启动时注入系统上下文。一旦同时挂上七八个 Server、塞进上百个工具定义，还没开始干活上下文就已经被吃掉上万 Token，而且模型选错工具的概率会明显上升。原则是每个项目只挂 1–3 个真正高频用到的只读数据源。

## 2. Hooks：把确定性门禁从提示词搬进脚本

在 `CLAUDE.md` 里写“每次改完文件请运行 ruff format”属于软约束，上下文一长模型偶尔会漏；把这类确定性规则写进 **Hooks**，由运行时在工具调用前后强制执行，才算真正兜底。

下面是一份可直接落地的 `.claude/settings.json` 片段：写文件后自动格式化，执行命令前拦截高危操作（Hook 脚本返回退出码 `2` 会直接阻断该次工具调用并把错误原因回传给模型）：

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Bash",
        "hooks": [
          {
            "type": "command",
            "command": "python3 -c \"import json,sys; cmd=json.load(sys.stdin)['tool_input'].get('command',''); sys.exit(2 if any(k in cmd for k in ['rm -rf /', 'git push --force', '.env']) else 0)\""
          }
        ]
      }
    ],
    "PostToolUse": [
      {
        "matcher": "Edit|Write",
        "hooks": [
          {
            "type": "command",
            "command": "ruff format --quiet $(jq -r '.tool_input.file_path // empty') 2>/dev/null || true"
          }
        ]
      }
    ]
  }
}
```

## 3. SubAgent：核心价值是隔离脏上下文

很多人用 SubAgent 是冲着“多开并发提速”，但在工程实战里，它最大的收益其实是**保持主会话上下文干净**：

- **适合派给 SubAgent**：全仓搜调用链、翻几百行构建日志、调研第三方 SDK 源码、独立模块的只读代码审查。这些动作会产生大量中间噪音，放进子会话消化完，只把 10 行结构化结论带回主会话。
- **不适合盲目并发**：让多个 SubAgent 同时改同一个目录里强耦合的业务文件。它们各自看不到对方的未提交改动，极易互相覆盖或引入隐蔽回归——需要真并行开发时，配合独立 `git worktree` 隔离目录更稳妥。

## 4. `CLAUDE.md` 与 `.claude/commands/` 分工

把“长期事实”和“按需流程”分开存放，上下文利用率最高：

- **`CLAUDE.md`（常驻）**：只放跨任务不变的硬约束——包管理器、目录边界、构建测试命令、不可修改的历史迁移目录，控制在 50–100 行以内。
- **`.claude/commands/*.md`（按需触发）**：把重复性流程沉淀成自定义命令，例如建一个 `.claude/commands/pr-check.md`：

```markdown
检查当前分支相对 `origin/main` 的全部改动：
1. 运行 `git diff --stat origin/main...HEAD`
2. 逐文件排查未处理的错误分支、硬编码敏感信息与缺失的单测
3. 运行项目测试套件并贴出真实退出码与摘要
4. 按“阻断项 / 建议项 / 通过项”输出简洁清单
```

之后在终端里直接敲 `/pr-check` 就能按固定标准跑完自检，不用每次重新组织提示词。

## 落地顺序建议

不要第一天就把四套机制全铺满，按收益从高到低逐步加最稳：

1. 先把 50 行以内的 `CLAUDE.md` 写准（重点写死测试与构建命令）。
2. 配好 `PostToolUse` 自动格式化和 `PreToolUse` 高危命令拦截。
3. 把最高频的 1–2 个流程（如 `/pr-check`、`/release-notes`）写进 `.claude/commands/`。
4. 确实需要查外部数据或隔离长调研噪音时，再按需接入只读 `MCP` 和 `SubAgent`。
