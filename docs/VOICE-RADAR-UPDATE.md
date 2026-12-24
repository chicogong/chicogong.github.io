# Voice AI Radar 维护指南（供 Grok Bot 每周巡检使用）

## 数据源位置
- `data/voice_radar.json`

## 字段规范
- `updated_at`: `YYYY-MM-DD`
- `items`: 按日期倒序排列，每条包含：
  - `id`: 唯一 kebab-case 标识
  - `date`: `YYYY-MM-DD`
  - `category`: 必须是 `端到端语音` | `TTS` | `ASR` | `RTC 与打断` | `开源框架` 之一
  - `title`: 精炼中文标题
  - `metrics`: 2–3 个关键指标短标签（延迟/价格/协议/语种）
  - `verdict`: 一句克制的工程师判断（适用场景或边界）
  - `source_name`: 一手来源名称
  - `url`: 一手原文链接

## 绝对红线
- 严禁删除或修改 `content/posts/` 下任何已有博客文章，以及 `/about/`、`/projects/` 路径。

## 本地验证命令
```bash
hugo --minify
```

## 完整顶层字段说明（供 `grok-bot` 周更核对）
- `updated_at`: `YYYY-MM-DD` 字符串，每次增量更新必改。
- `maintainer`: 维护者标识（默认 `"Chico Gong + grok-bot"`）。
- `categories`: 固定 5 个标签数组 `["端到端语音", "TTS", "ASR", "RTC 与打断", "开源框架"]`，新增 `items[].category` 必须严格命中其一。
- `items`: 按 `date` 倒序排列的动态数组，每条含 `id / date / category / title / metrics / verdict / source_name / url`。
- `stack_matrix`: 主流实时语音模型与框架延迟速查表数组，当 OpenAI Realtime / Gemini Live / Qwen3-TTS / CosyVoice / Deepgram / LiveKit / Pipecat 有实测延迟或版本迭代时同步更新。

## 方案 A：小杰单人每周三 10:00 SGT 定时闭环（4 步硬门禁）

每周三 10:00（Asia/Singapore）由 `小杰 | 全栈开发`（`grok-bot`）自动执行增量巡检，严格遵守以下 4 步硬门禁：

1. **一手源采集（禁二手搬运）**
   - 仅检索过去 7 天内的一手发布源（官方博客、GitHub Releases、Hugging Face 模型卡、arXiv 论文），重点覆盖 OpenAI Realtime / Gemini Live / Qwen-Omni & Qwen3-TTS / CosyVoice / Deepgram / Cartesia / ElevenLabs / LiveKit Agents / Pipecat / Daily。
   - 每条必须附真实一手 `url` 与具体量化指标（`metrics`）及一句工程师适用边界判断（`verdict`）。
2. **去重与空跑保护**
   - 与现有 `data/voice_radar.json` 中的 `items[].id`、`items[].url` 及核心事件比对去重。
   - 若过去 7 天无实质性一手更新（仅有营销稿或旧闻翻炒），直接跳过本次提交并在日志记为「本周无实质更新，跳过」。
3. **变更白名单门禁**
   - 执行 `git diff --name-only` 检查，本次更新**仅允许改动 `data/voice_radar.json`**（严禁触碰 `content/posts/`、`/about/`、`/projects/` 或样式模板）。
   - `items[].category` 必须严格命中 5 个既定分类之一；若有实测延迟或新模型迭代，同步更新 `stack_matrix` 与 `updated_at`。
4. **本地构建 + 推送 + 线上核验**
   - 运行 `hugo --gc --minify`，确认 0 错误、归档文章数不少于 62、且生成的 `public/llms.txt` 包含最新 `updated_at` 与新增条目。
   - Commit 并 push 到 `origin/main`（commit message 示例：`chore(radar): weekly voice ai radar update YYYY-MM-DD`）。
   - 等待 GitHub Pages 部署完成后，校验 `/radar/` 与 `/llms.txt` 均返回 HTTP 200 且内容已生效。
