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
