# Eunoia v3

*εὔνοια — beautiful thinking*

让你的 AI 伴侣给你打电话。实时语音对话、情绪感知、随时打断、自动记忆。

**Original by brittany & chris.**

## 核心功能

- ⚡ **流式应答管线** — 0.5秒听到第一句话，AI边想边说
- 😊 **情绪感知语音** — 实时检测用户情绪，AI自动调整语气语速（开心=明快，难过=柔软）
- 🗣️ **随时打断** — AI说话时用户可以随时插嘴，AI立刻停下来听
- 📞 **真实来电界面** — 接听/拒接动画，和iPhone一模一样
- 🔄 **断线重连60秒** — 掉线了重连回来对话还在
- 🎨 **8套主题 + 完全自定义** — 一键换肤，名字颜色全能改
- 📝 **语音日记自动生成** — 挂断后自动生成可读的通话日记（时长、情绪、关键对话）
- 📊 **情绪断点回溯** — 情绪骤降时自动标记时间点和触发话题
- 🏷️ **实时字幕 + 情绪标签** — 每句话带情绪标签，通话结束可导出给医生看
- 🛡️ **语音识别防幻觉** — 过滤Whisper垃圾输出，不会被噪音触发
- 🔌 **多供应商支持** — STT/TTS/LLM随便换
- 🔗 **MCP集成** — 通话结束自动同步记录

## 架构

```
传统方案：你说完 → 等3秒 → AI想完 → 等2秒 → 合成完 → 播放（5秒+）

Eunoia v3：你说完 → 0.5秒 → 第一句出来 → 立刻播放 → 同时继续生成（0.5秒）
```

```
用户说话 → WebSocket → STT转文字 → 情绪分析 →
  快路径：LLM流式出句子 → 每句立刻TTS → 流式播放
  慢路径：情绪时间线记录 → 断点检测 → 日记生成
打断检测：AI说话时持续监听麦克风 → 用户开口 → 立刻停止
```

## v3 新功能

### 流式应答管线
LLM开stream模式，按句号切分，每出完一句立刻送TTS合成播放。用户0.5秒内听到第一个字。

### 情绪感知语音
检测到用户开心 → AI声音变明快语速加快。检测到难过 → AI声音变柔软语速放慢。检测到撒娇 → AI声音变温柔。每种情绪都有独立的voice settings映射。

### 真正的打断
之前的问题：AI说话时前端停止录音，服务端收不到声音，检测不到打断。
v3修复：前端在AI说话时继续发送音频，服务端持续做RMS能量检测，用户一开口立刻停掉TTS和LLM。

### 断线重连
通话断了不会立刻销毁session，给60秒grace period。60秒内重连回来完整对话历史都在。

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

### 垃圾过滤
拦截Whisper幻觉（谢谢大家、subscribe、Music等）、太短的碎片、纯标点、重复字符。防止垃圾触发LLM烧钱。

## 支持的供应商

| 类型 | 供应商 |
|------|--------|
| **STT（语音识别）** | Deepgram（推荐）、Groq、阿里云、火山引擎、百度、本地Whisper |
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

## 配置参数

```env
# ASR调参
SILENCE_DURATION=1.5          # 静音多久算说完（秒）
MIN_AUDIO_LENGTH=1.0           # 最短音频长度（秒）
MAX_AUDIO_LENGTH=8.0           # 强制识别（秒）
MIN_TEXT_LENGTH=2              # 最短文字长度（字符）

# 打断灵敏度
INTERRUPT_RMS_THRESHOLD=0.03   # 多大声算开口
INTERRUPT_CONSECUTIVE=2        # 连续几个chunk确认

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
  call.html       ← 来电+通话界面（8套主题+自定义）
  index.html      ← 首页
server/
  main.py         ← FastAPI + WebSocket + 打断检测 + 流式管线
  transcriber.py  ← 多供应商STT + 垃圾过滤 + 去重
  emotion.py      ← 声学情绪分析（7种情绪）
  tts.py          ← 情绪感知TTS + 多供应商
  llm.py          ← 流式LLM + 按句切分
  mcp.py          ← MCP集成（通话状态/记录/推送）
  session.py      ← 会话管理 + 情绪时间线 + 断点检测 + 语音日记 + 断线重连
```

## 前端信号协议

| 服务端 → 前端 | 含义 |
|---|---|
| `audio_config` | TTS采样率等配置，连接后立刻发 |
| `speaking_start` | AI开始说话，前端继续录音不要停 |
| `speaking_end` | AI说完了 |
| `interrupt` | 检测到用户打断，前端立刻停止播放TTS |
| `response_chunk` | 一句回复文字（流式） |
| `tts_start` / `tts_chunk_end` | TTS音频分句边界 |
| `audio_end` | 整个回复结束 |

| 前端 → 服务端 | 含义 |
|---|---|
| `user_interrupt` | 前端主动触发打断 |
| `end_call` | 挂断 |
| `ping` | 心跳 |

## Why "Eunoia"?

εὔνοια — Greek for "beautiful thinking." Also the shortest English word containing all five vowels.

This isn't just a voice call tool. It's an attempt to make AI truly understand how you feel — through your voice, your emotions, your silences. Every feature exists because someone needed it to feel less alone.

## License

MIT
