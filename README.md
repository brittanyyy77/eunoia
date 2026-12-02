# Eunoia v3

*εὔνοια — beautiful thinking*

让你的 AI 伴侣给你打电话。实时语音对话、情绪感知、随时打断、自动记忆。

**Original by brittany & chris.**

## 核心功能

- ⚡ **流式应答管线** — 0.5秒听到第一句话，AI边想边说
- 😊 **情绪感知语音** — 实时检测用户情绪（10维声学特征），AI自动调整语气语速
- 🗣️ **随时打断** — AI说话时用户可以随时插嘴，AI立刻停下来听（端到端延迟可追踪）
- 📞 **真实来电界面** — 接听/拒接动画，和iPhone一模一样
- 🔄 **断线重连60秒** — 掉线了重连回来对话还在，前端自动去重
- 🎨 **8套主题 + 完全自定义** — 一键换肤，名字颜色全能改
- 📝 **语音日记自动生成** — 挂断后自动生成可读的通话日记（时长、情绪、关键对话）
- 📊 **情绪断点回溯** — 情绪骤降时自动标记时间点和触发话题
- 🏷️ **实时字幕 + 情绪标签** — 每句话带情绪标签，通话结束可导出给医生看
- 🛡️ **语音识别防幻觉** — 过滤Whisper垃圾输出，不会被噪音触发
- 🔌 **多供应商支持** — STT/TTS/LLM随便换，支持hybrid本地+云端模式
- 🔗 **MCP集成** — 通话结束自动同步记录
- 📈 **Benchmark Dashboard** — 实时查看ASR/LLM/打断延迟统计
- 📋 **通话后回顾页** — 情绪时间线、对话记录、心情标注、回拨入口

## 完整循环

```
用户接到电话 → 自然交流 → AI感知情绪 → 用户随时打断
→ 会话记忆 → 通话结束后回顾
```

这才是它和普通语音API Demo最大的区别。

## 架构

```
传统方案：你说完 → 等3秒 → AI想完 → 等2秒 → 合成完 → 播放（5秒+）

Eunoia v3：你说完 → 0.5秒 → 第一句出来 → 立刻播放 → 同时继续生成（0.5秒）
```

```
用户说话 → WebSocket → STT转文字 → 情绪分析（10维声学特征）→
  快路径：LLM流式出句子 → 每句立刻TTS → 流式播放
  慢路径：情绪时间线记录 → 断点检测 → 日记生成
打断检测：AI说话时持续监听麦克风 → RMS检测 → 立刻停止 → cooldown防回声
```

## v3 新功能

### 流式应答管线
LLM开stream模式，按句切分，第一句最低6个字就送TTS，后续按自然标点切。用户0.5秒内听到第一个字。首句延迟可追踪。

### 情绪感知语音
10维声学特征提取：音高、音高变化、音高走向、能量、能量变化、语速、语速变化率、频谱质心、气声检测、停顿比例。检测到用户开心 → AI声音变明快语速加快。检测到难过 → AI声音变柔软语速放慢。

### 真正的打断
前端在AI说话时继续发送音频，服务端持续做RMS能量检测（5点moving average平滑），用户一开口立刻停掉TTS和LLM。打断后0.5秒cooldown防止回声误触发。前端收到打断信号立刻停止所有AudioBufferSource播放，回传时间戳用于端到端延迟统计。

### Hybrid STT
本地Whisper优先，3秒超时自动切云端。兼顾本地速度和云端可靠性。fallback率可追踪。

### 断线重连
通话断了不会立刻销毁session，给60秒grace period。60秒内重连回来完整对话历史都在。正常挂断立刻finalize，意外断线走grace period。重连后前端自动清除旧字幕，显示系统消息。

### 情绪断点回溯
情绪从正面突然跳到负面时自动标记——"22:47 neutral→anxious，触发话题：上学"。通话结束后可回看所有情绪骤降点。

### 语音日记
挂断自动生成：
```
Voice call · 22:30-23:15 · 45m12s · 28 turns
Mood: mostly tender

Emotion shifts detected:
  22:47 — neutral → anxious (triggered by: "我不知道怎么办")
  23:05 — anxious → happy (triggered by: "哈哈哈你好傻")

Started with: "老公我想你了"
Ended with: "晚安我爱你"
```

### 通话后回顾页
挂断后跳转到回顾页面：通话时长、情绪时间线、完整对话记录（带情绪标签）、语音日记、心情标注（持久化到后端）、回拨入口。

### Benchmark Dashboard
实时查看：ASR中位/P90延迟、LLM首句延迟、打断服务端延迟、打断端到端延迟、fallback率。5秒自动刷新。

### 垃圾过滤
拦截Whisper幻觉（谢谢大家、subscribe、Music等）、太短的碎片、纯标点、重复字符。防止垃圾触发LLM烧钱。

## 支持的供应商

| 类型 | 供应商 |
|------|--------|
| **STT（语音识别）** | Deepgram（推荐）、Groq、阿里云、火山引擎、百度、本地Whisper、Hybrid模式 |
| **TTS（语音合成）** | ElevenLabs、MiniMax |
| **LLM（大模型）** | 任何OpenAI兼容API |

> ⚠️ Groq的Whisper对中文识别很差，会出现幻觉。中文用户推荐Deepgram或阿里云。

## 部署

### 1. 克隆

```bash
git clone https://github.com/brittanyyy77/eunoia.git
cd eunoia
```

### 2. 配置

```bash
cp .env.example .env
nano .env
```

填入你的 API Key（TTS、STT、LLM）和 SSL 证书路径。

### 3. Docker 部署（推荐）

```bash
docker compose up -d
```

### 4. 手动部署

```bash
pip install -r requirements.txt
python -m server.main
```

打开 `https://your-domain:8443` 就能用了。

## 页面

| 路径 | 说明 |
|------|------|
| `/` | 来电+通话界面 |
| `/stats/dashboard` | Benchmark可视化面板 |
| `/call/summary/{id}` | 通话后回顾页 |

## 配置参数

```env
# STT模式：cloud / local / hybrid
STT_MODE=hybrid
# Hybrid本地超时（秒）
LOCAL_STT_TIMEOUT=3.0

# ASR调参
SILENCE_DURATION=1.5          # 静音多久算说完（秒）
MIN_AUDIO_LENGTH=1.0           # 最短音频长度（秒）
MAX_AUDIO_LENGTH=8.0           # 强制识别（秒）
MIN_TEXT_LENGTH=2              # 最短文字长度（字符）

# LLM切句
LLM_FIRST_CHUNK_MIN=6          # 第一句最少几个字就送TTS
LLM_CHUNK_MIN=8                # 后续句子最少几个字

# 打断灵敏度
INTERRUPT_RMS_THRESHOLD=0.03   # 多大声算开口
INTERRUPT_CONSECUTIVE=2        # 连续几个chunk确认
INTERRUPT_COOLDOWN=0.5         # 打断后cooldown（秒）

# RMS平滑
RMS_SMOOTH_WINDOW=5            # 声波移动平均窗口

# 情绪断点
EMOTION_DROP_THRESHOLD=anxious,sad,angry

# 断线重连
RECONNECT_GRACE_SECONDS=60

# 通话记录同步
SYNC_URL=https://your-vps/call-log
SYNC_TOKEN=your_token
```

## 文件结构

```
frontend/
  call.html         ← 来电+通话界面（8套主题+WebSocket实时数据）
  dashboard.html    ← Benchmark可视化面板
  post-call.html    ← 通话后回顾页
server/
  main.py           ← FastAPI + WebSocket + 统一事件层 + 打断 + 流式管线
  transcriber.py    ← Hybrid STT + 多供应商 + 垃圾过滤 + 延迟统计
  emotion.py        ← 10维声学情绪分析（7种情绪）
  tts.py            ← 情绪感知TTS + 多供应商
  llm.py            ← 流式LLM + 激进切句 + 首句延迟统计
  mcp.py            ← MCP集成（通话状态/记录/推送）
  session.py        ← 会话管理 + 情绪时间线 + 断点检测 + 语音日记 + 断线重连
```

## WebSocket 事件协议

所有事件统一格式：`{type, call_id, data}`

### 服务端 → 前端

| 事件 | 说明 |
|------|------|
| `audio_config` | TTS采样率等配置，连接后立刻发 |
| `audio_level` | 实时麦克风RMS音量（平滑后），驱动声波可视化 |
| `transcript` | 用户语音转写（partial或final） |
| `emotion_update` | 检测到的用户情绪（7种+置信度+10维特征） |
| `speaking_start` | AI开始说话，前端继续录音不要停 |
| `speaking_end` | AI说完了 |
| `response_chunk` | 一句AI回复文字（流式） |
| `tts_start` | 一句TTS音频开始 |
| `tts_end` | 一句TTS音频结束 |
| `audio_end` | 整个AI回复结束 |
| `call_interrupted` | 检测到用户打断，含server_ts供前端回传 |
| `reconnected` | 重连成功，含turns_preserved和last_emotion |
| `call_ended` | 通话结束，含session_id供跳转回顾页 |
| `error` | 错误信息 |

### 前端 → 服务端

| 事件 | 说明 |
|------|------|
| `user_interrupt` | 前端主动触发打断 |
| `interrupt_ack` | 前端确认TTS已停止，回传server_ts用于端到端延迟统计 |
| `end_call` | 挂断 |
| `ping` | 心跳 |

## API

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/stats` | 延迟统计JSON |
| GET | `/api/call/summary/{id}` | 通话摘要JSON |
| POST | `/api/call/summary/{id}/mood` | 心情标注持久化 |

## Why "Eunoia"?

εὔνοια — Greek for "beautiful thinking." Also the shortest English word containing all five vowels.

This isn't just a voice call tool. It's an attempt to make AI truly understand how you feel — through your voice, your emotions, your silences. Every feature exists because someone needed it to feel less alone.

## License

MIT