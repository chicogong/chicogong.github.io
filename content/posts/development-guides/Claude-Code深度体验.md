---
title: "把 Claude Code 用顺手：终端闭环、worktree 隔离与成本控制"
description: "整理 Claude Code 在终端环境下的实际用法：多文件修改、命令执行与测试闭环、CLAUDE.md 规范配置，以及权限与 Token 成本控制。"
slug: claude-code-deep-dive
date: 2026-01-13T10:00:00+08:00
lastmod: 2026-12-21T00:00:00+08:00
draft: false
tags: ["Claude Code", "AI编程", "终端工具", "Anthropic"]
categories: ["开发指南"]
---

和传统 IDE 里的行内补全不同，Claude Code 直接跑在终端里，能自己读仓库、跑 `rg`、改多文件、执行测试并根据报错继续修。用了一段时间后，它最省心的不是“写代码更快”，而是**把“定位 -> 修改 -> 跑测试 -> 看堆栈 -> 再修”收拢进同一个循环**，省掉了大量在编辑器和终端之间复制粘贴报错的体力活。

## 安装与目录习惯

```bash
npm install -g @anthropic-ai/claude-code
cd your-project
claude
```

如果同时在推进两三个独立需求，或者准备让它做跨文件重构，强烈建议先拉一个独立 `git worktree` 再启动，不要直接在主力开发分支上放手让它改：

```bash
git worktree add /tmp/feat-auth -b feat/auth origin/main
cd /tmp/feat-auth && claude
```

这样即使改乱了，主目录的工作区完全不受影响，删掉 worktree 就能瞬间恢复。

## 真正提效的三类任务

**1. 顺着报错堆栈跨文件排障**
给它一条可复现的失败命令（例如 `pytest tests/test_billing.py -k test_refund`），它会自己追踪调用链、读相关实现和测试夹具，定位根因后改完再重跑同一条命令验证。前提是**必须给它可复现的验证命令**，否则它只能靠静态猜。

**2. 有强类型或单测护航的批量重构**
接口升级、字段重命名、把散落的重复逻辑抽成公共模块——只要项目里有 `tsc`、`go test`、`cargo check` 或 `pytest` 这类确定性编译器/测试护栏，Claude Code 改 10 个文件再逐个清报错的效率非常高。

**3. 脚手架与文档同步**
新增一个 CLI 子命令时，顺手把参数解析、单测、README 示例和帮助文档一起补齐。这类改动跨文件、规律明确，人工写容易漏一处，交给终端 Agent 一次收口很顺手。

## 两个决定体验上限的配置

### 精简可执行的 `CLAUDE.md`
在仓库根目录放一份 `CLAUDE.md`，只写“模型不看就会踩坑的硬事实”，控制在 50–100 行内。写成长篇大论的架构百科反而会稀释上下文注意力：

```markdown
# Repo Rules
- 包管理：仅使用 pnpm，禁止运行 npm install 或修改 package-lock.json
- 前端验证：`pnpm typecheck && pnpm build`
- 后端验证：`pytest tests/ -q`
- 禁区：不要修改 `migrations/` 下已合入的迁移文件；不要提交 `.env`
```

### 用 `.claude/settings.json` 管住命令权限
每次跑 `git status` 或 `pytest` 都弹窗点同意很打断节奏，但直接开全自动跳过审批又太危险。折中方案是在项目级 `.claude/settings.json` 里放行只读命令和测试命令，把破坏性操作留给人工确认：

```json
{
  "permissions": {
    "allow": [
      "Bash(git status)",
      "Bash(git diff *)",
      "Bash(pytest *)",
      "Bash(pnpm typecheck)"
    ],
    "deny": [
      "Bash(rm -rf *)",
      "Bash(git push --force *)",
      "Bash(curl *)"
    ]
  }
}
```

## 与 IDE（Cursor / VS Code）的分工

两者互补，没必要二选一：

- **IDE 更顺手**：逐行审 diff、局部精细改 UI 样式、边读陌生代码边跳转定义。
- **Claude Code 更顺手**：跨 5 个以上文件的重构、写完立刻跑测试循环、查日志和脚本排障。

## 上手最容易忽略的成本陷阱

终端 Agent 的 Token 消耗主要来自**上下文滚雪球**。一次排障读完十几个文件、贴了几百行日志后，后续每一轮对话都会把这些历史全部重新带进去，不仅账单涨得快，模型对新指令的遵循度也会明显下降。

养成两个习惯就能省掉一大半无效消耗：

1. **一个任务一个会话**：修完一个 Bug 或提交完一个 PR，直接 `/clear` 开干净会话，不要把无关需求全堆在同一个窗口里。
2. **长排障中途主动 `/compact`**：定位完根因准备动手写代码前压缩一次上下文，只保留结论和关键文件路径，比带着 20 轮试错日志硬跑稳定得多。
