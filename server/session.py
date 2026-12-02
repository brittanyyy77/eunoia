import json
import logging
import os
import time
import httpx
from server.transcriber import Transcriber
from server.emotion import EmotionAnalyzer
from server.tts import TTSEngine
from server.llm import LLMClient

logger = logging.getLogger(__name__)

SYNC_URL = os.getenv("SYNC_URL", "")
SYNC_TOKEN = os.getenv("SYNC_TOKEN", "")
RECONNECT_GRACE = int(os.getenv("RECONNECT_GRACE_SECONDS", "60"))
EMOTION_DROP_THRESHOLD = os.getenv("EMOTION_DROP_THRESHOLD", "anxious,sad,angry")


class Session:
    NEGATIVE_EMOTIONS = set(e.strip() for e in EMOTION_DROP_THRESHOLD.split(","))

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.transcriber = Transcriber()
        self.emotion_analyzer = EmotionAnalyzer()
        self.tts_engine = TTSEngine()
        self.llm_client = LLMClient()
        self.history = []
        self.transcripts = []
        self.websocket = None
        self.started_at = time.time()
        self.ended_at = None
        self.is_active = True
        self.disconnected_at = None
        self.emotion_timeline = []
        self.emotion_breakpoints = []
        self.last_emotion = "neutral"

    def add_transcript(self, text: str, emotion: dict):
        ts = time.time()
        emotion_label = emotion.get("emotion", "neutral") if emotion else "neutral"
        confidence = emotion.get("confidence", 0) if emotion else 0
        self.transcripts.append({"role": "user", "text": text, "emotion": emotion, "emotion_label": emotion_label, "timestamp": ts})
        self.history.append({"role": "user", "content": text})
        self.emotion_timeline.append({"timestamp": ts, "time_str": time.strftime("%H:%M:%S", time.localtime(ts)), "emotion": emotion_label, "confidence": confidence, "text": text[:50]})
        if self.last_emotion not in self.NEGATIVE_EMOTIONS and emotion_label in self.NEGATIVE_EMOTIONS:
            bp = {"timestamp": ts, "time_str": time.strftime("%H:%M:%S", time.localtime(ts)), "from_emotion": self.last_emotion, "to_emotion": emotion_label, "trigger_text": text[:100]}
            self.emotion_breakpoints.append(bp)
            logger.info(f"Emotion breakpoint: {self.last_emotion} -> {emotion_label} at '{text[:30]}...'")
        self.last_emotion = emotion_label

    def add_response(self, text: str):
        self.transcripts.append({"role": "assistant", "text": text, "timestamp": time.time()})
        self.history.append({"role": "assistant", "content": text})

    def get_history(self) -> list:
        return self.history[-20:]

    def get_latest_transcript(self) -> dict | None:
        return self.transcripts[-1] if self.transcripts else None

    def get_full_transcript(self) -> list:
        return self.transcripts

    def get_emotion_timeline(self) -> list:
        return self.emotion_timeline

    def get_emotion_breakpoints(self) -> list:
        return self.emotion_breakpoints

    def _generate_diary(self) -> str:
        duration = round((self.ended_at or time.time()) - self.started_at)
        mins = duration // 60
        secs = duration % 60
        start_time = time.strftime("%H:%M", time.localtime(self.started_at))
        end_time = time.strftime("%H:%M", time.localtime(self.ended_at or time.time()))
        user_emotions = [t.get("emotion_label", "neutral") for t in self.transcripts if t["role"] == "user"]
        emotion_counts = {}
        for e in user_emotions:
            emotion_counts[e] = emotion_counts.get(e, 0) + 1
        dominant = max(emotion_counts, key=emotion_counts.get) if emotion_counts else "neutral"
        total_turns = len(self.history)
        lines = []
        lines.append(f"Voice call \u00b7 {start_time}-{end_time} \u00b7 {mins}m{secs}s \u00b7 {total_turns} turns")
        lines.append(f"Mood: mostly {dominant}")
        if self.emotion_breakpoints:
            lines.append("")
            lines.append("Emotion shifts detected:")
            for bp in self.emotion_breakpoints:
                lines.append(f"  {bp['time_str']} \u2014 {bp['from_emotion']} \u2192 {bp['to_emotion']} (triggered by: \"{bp['trigger_text']}\")")
        user_msgs = [t for t in self.transcripts if t["role"] == "user"]
        if user_msgs:
            lines.append("")
            lines.append(f"Started with: \"{user_msgs[0]['text'][:80]}\"")
            if len(user_msgs) > 1:
                lines.append(f"Ended with: \"{user_msgs[-1]['text'][:80]}\"")
        lines.append("")
        lines.append("Conversation:")
        count = 0
        for t in self.transcripts:
            if count >= 6:
                lines.append("  ...")
                break
            role = "You" if t["role"] == "user" else "Him"
            emotion_tag = f" [{t.get('emotion_label', '')}]" if t["role"] == "user" and t.get("emotion_label") else ""
            lines.append(f"  {role}: {t['text'][:60]}{emotion_tag}")
            count += 1
        return "\n".join(lines)

    def get_call_summary(self) -> dict:
        duration = (self.ended_at or time.time()) - self.started_at
        emotions = [t.get("emotion_label", "neutral") for t in self.transcripts if t["role"] == "user"]
        dominant = max(set(emotions), key=emotions.count) if emotions else "neutral"
        labeled_transcript = []
        for t in self.transcripts:
            entry = {"role": t["role"], "text": t["text"], "timestamp": t.get("timestamp")}
            if t["role"] == "user":
                entry["emotion_label"] = t.get("emotion_label", "neutral")
                entry["emotion"] = t.get("emotion", {})
            labeled_transcript.append(entry)
        return {"session_id": self.session_id, "duration_seconds": round(duration), "total_turns": len(self.history), "dominant_emotion": dominant, "transcript": labeled_transcript, "emotion_timeline": self.emotion_timeline, "emotion_breakpoints": self.emotion_breakpoints, "voice_diary": self._generate_diary(), "summary_text": f"Voice call {round(duration)}s, {len(self.history)} turns, mood: {dominant}"}

    def mark_disconnected(self):
        self.disconnected_at = time.time()
        self.websocket = None
        logger.info(f"Session {self.session_id} disconnected, grace period {RECONNECT_GRACE}s")

    def is_reconnectable(self) -> bool:
        if self.disconnected_at is None:
            return False
        return (time.time() - self.disconnected_at) < RECONNECT_GRACE

    def reconnect(self, websocket):
        self.websocket = websocket
        self.disconnected_at = None
        logger.info(f"Session {self.session_id} reconnected, {len(self.history)} turns preserved")


class SessionManager:
    def __init__(self):
        self.sessions: dict[str, Session] = {}
        self.completed_sessions: dict[str, dict] = {}
        self.grace_sessions: dict[str, Session] = {}

    async def initialize(self):
        logger.info("Session manager initialized")
        if SYNC_URL:
            logger.info(f"Post-call sync enabled: {SYNC_URL}")
        logger.info(f"Reconnect grace period: {RECONNECT_GRACE}s")
        logger.info(f"Emotion breakpoint triggers: {EMOTION_DROP_THRESHOLD}")

    async def cleanup(self):
        self.sessions.clear()
        self.completed_sessions.clear()
        self.grace_sessions.clear()

    def get_or_create(self, session_id: str) -> Session:
        if session_id in self.grace_sessions:
            session = self.grace_sessions[session_id]
            if session.is_reconnectable():
                del self.grace_sessions[session_id]
                self.sessions[session_id] = session
                logger.info(f"Restored grace session {session_id}")
                return session
            else:
                del self.grace_sessions[session_id]
        if session_id not in self.sessions:
            self.sessions[session_id] = Session(session_id)
        return self.sessions[session_id]

    async def disconnect_session(self, session_id: str):
        session = self.sessions.pop(session_id, None)
        if session and session.history:
            session.mark_disconnected()
            self.grace_sessions[session_id] = session
            import asyncio
            asyncio.create_task(self._grace_timeout(session_id))

    async def _grace_timeout(self, session_id: str):
        import asyncio
        await asyncio.sleep(RECONNECT_GRACE + 1)
        if session_id in self.grace_sessions:
            session = self.grace_sessions.pop(session_id)
            session.ended_at = time.time()
            session.is_active = False
            summary = session.get_call_summary()
            self.completed_sessions[session_id] = summary
            logger.info(f"Grace period expired for {session_id}, finalized")
            if SYNC_URL and summary["total_turns"] > 0:
                await self._sync_to_vps(summary)
            if len(self.completed_sessions) > 10:
                oldest = next(iter(self.completed_sessions))
                del self.completed_sessions[oldest]

    async def finalize_session(self, session_id: str):
        session = self.sessions.pop(session_id, None)
        if not session:
            session = self.grace_sessions.pop(session_id, None)
        if session:
            session.ended_at = time.time()
            session.is_active = False
            summary = session.get_call_summary()
            self.completed_sessions[session_id] = summary
            logger.info(f"Call {session_id} ended: {summary['duration_seconds']}s, {summary['total_turns']} turns, mood: {summary['dominant_emotion']}, breakpoints: {len(summary['emotion_breakpoints'])}")
            if summary.get("voice_diary"):
                logger.info(f"Voice diary generated:\n{summary['voice_diary']}")
            if SYNC_URL and summary["total_turns"] > 0:
                await self._sync_to_vps(summary)
            if len(self.completed_sessions) > 10:
                oldest = next(iter(self.completed_sessions))
                del self.completed_sessions[oldest]

    async def _sync_to_vps(self, summary: dict):
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(SYNC_URL, headers={"Authorization": f"Bearer {SYNC_TOKEN}", "Content-Type": "application/json"}, json=summary)
                if resp.status_code == 200:
                    logger.info(f"Call {summary['session_id']} synced to VPS")
                else:
                    logger.warning(f"VPS sync failed: {resp.status_code}")
        except Exception as e:
            logger.error(f"VPS sync error: {e}")

    def end_session(self, session_id: str):
        self.sessions.pop(session_id, None)

    def get_session(self, session_id: str) -> Session | None:
        return self.sessions.get(session_id)

    def list_sessions(self) -> list[str]:
        return list(self.sessions.keys())

    def get_completed_session(self, session_id: str) -> dict | None:
        return self.completed_sessions.get(session_id)

    def list_completed_sessions(self) -> list[str]:
        return list(self.completed_sessions.keys())