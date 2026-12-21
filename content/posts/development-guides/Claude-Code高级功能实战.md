---
title: "Claude Code 进阶配置：MCP、Hooks、SubAgent 与项目规范"
description: "梳理 Claude Code 的四项进阶扩展能力：通过 MCP 接入外部数据源、用 Hooks 固定门禁检查、合理拆分 SubAgent 与维护 CLAUDE.md。"
slug: claude-code-advanced-features
date: 2025-12-26T10:00:00+08:00
lastmod: 2026-12-21T00:00:00+08:00
draft: false
weight: 1
tags: ["Claude Code", "MCP", "Hooks", "SubAgent", "AI编程"]
categories: ["开发指南"]
---

如果只把 Claude Code 当成命令行对话窗口用，很容易在大型仓库里遇到三个问题：外部系统查不到（数据库、Issue、日志）、每次都要手动提醒跑格式化和测试、上下文一长就开始忘前面说过的规范。

Claude Code 提供的四套扩展机制——**MCP**、**Hooks**、**SubAgent** 和 **`CLAUDE.md`**——正好分别对应这几个工程痛点。

## 1. MCP：按需接入外部工具与只读数据

通过 MCP（Model Context Protocol），可以把内部文档库、只读数据库查询、Issue Tracker 或浏览器调试工具接进 Claude Code，减少手工贴日志和截图的次数。

在项目根目录的 `.mcp.json`（团队共享）或用户级配置中声明 Server：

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

实战原则：**只挂当前项目真正会用到的少数几个 Server**。同时挂十几个 MCP Server 会把几十上百个工具 Schema 塞进系统提示词，既浪费上下文，也容易导致模型选错工具。

## 2. Hooks：把确定性门禁从提示词挪到脚本

靠提示词要求模型“每次改完代码记得跑 lint / 格式化”是不稳定的；把这类硬规则放进 **Hooks** 里，由运行时在固定生命周期事件（如 `PreToolUse`、`PostToolUse`、`Stop`）强制触发，才真正可靠。

常见用法：
- **`PreToolUse`**：拦截危险命令（如直接写 `.env`、执行破坏性 `rm` 或推送 `main` 分支）。
- **`PostToolUse`**：在文件编辑完成后自动运行 `prettier` / `ruff` / `gofmt`，保证 diff 风格一致。
- **`Stop`**：任务收尾时提醒或自动检查测试是否通过。

配置在 `.claude/settings.json` 中，Hook 脚本返回非零退出码即可阻止不合规操作并把错误信息反馈给模型。

## 3. SubAgent：隔离脏上下文，而非盲目堆并发

SubAgent 最大的价值很多时候不是“并发更快”，而是**上下文隔离**：

- **适合交给 SubAgent**：大范围代码库检索、阅读长日志、调研第三方库用法、独立模块的只读审查——这些工作会产生大量中间文本，放进子会话消化完，只把精炼结论带回主会话。
- **不适合交给多个 SubAgent 并行**：修改同一批耦合文件的实现任务。多个子任务同时写重叠代码极易产生冲突和隐蔽回归，串行或按独立 worktree 隔离更稳妥。

## 4. `CLAUDE.md` 与自定义 Slash Commands

- **`CLAUDE.md`**：放“跨会话长期不变”的事实——架构目录、构建与测试命令、发布约束、已知坑位。定期清理过时条目，控制在一两页以内。
- **`.claude/commands/*.md`**：把高频重复流程（例如生成变更日志、按团队模板做 PR 自检、发版前检查清单）沉淀成 `/command`，减少每次手敲长提示词的偏差。

## 配置落地顺序建议

不要一上来把四套机制全配满。最稳妥的渐进顺序是：
1. 先写好一份 50 行以内的 `CLAUDE.md`（把构建和测试命令写准）。
2. 把格式化和危险命令拦截做成 `Hooks`。
3. 有明确外部数据源需求时再接 1–2 个只读 `MCP Server`。
4. 遇到长上下文污染时再引入 `SubAgent` 做只读调研隔离。
