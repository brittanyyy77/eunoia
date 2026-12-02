import os
import logging
import asyncio
import time
import httpx

logger = logging.getLogger(__name__)


class LLMClient:
    """Streaming LLM client with aggressive sentence-level chunking for minimal TTS latency.
    
    v3 pipeline optimization:
    - Sentence boundary detection fires as early as possible
    - First chunk targets ~8 chars (Chinese) for sub-500ms first-byte TTS
    - Subsequent chunks break at natural punctuation
    - Tracks time-to-first-sentence for benchmarking
    """

    def __init__(self):
        self.api_key = os.getenv("LLM_API_KEY", "")
        self.base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
        self.model = os.getenv("LLM_MODEL", "gpt-4o")
        self.system_prompt = os.getenv("SYSTEM_PROMPT", "You are a caring AI companion. Respond naturally and warmly.")
        self.first_chunk_min = int(os.getenv("LLM_FIRST_CHUNK_MIN", "6"))
        self.normal_chunk_min = int(os.getenv("LLM_CHUNK_MIN", "8"))

        # Latency tracking
        self._first_sentence_times = []
        self._total_calls = 0

    async def chat(self, user_text: str, emotion: dict | None = None, history: list | None = None) -> str:
        full_text = ""
        async for sentence in self.chat_stream(user_text, emotion=emotion, history=history):
            full_text += sentence
        return full_text

    async def chat_stream(self, user_text: str, emotion: dict | None = None, history: list | None = None):
        """Streaming chat that yields sentences as fast as possible.
        
        First sentence uses a shorter minimum length to get TTS started ASAP.
        Subsequent sentences use normal minimum length for natural breaks.
        
        Sentence boundary detection:
        1. Full stop punctuation (。！？；.!?;\n) - always break
        2. Pause punctuation (，、,：:) - break if buffer exceeds 2x min length
        3. Buffer overflow (3x min length) - force break at last space/punctuation
        """
        messages = [{"role": "system", "content": self._build_system(emotion)}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_text})

        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 300,
            "temperature": 0.8,
            "stream": True,
        }

        sentence_buffer = ""
        sentence_endings = set('\u3002\uff01\uff1f\uff1b\n.!?;')
        pause_endings = set('\uff0c\u3001,\uff1a:')
        is_first_sentence = True
        stream_start = time.monotonic()
        self._total_calls += 1

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        data = line[6:]
                        if data.strip() == "[DONE]":
                            break
                        try:
                            import json
                            chunk = json.loads(data)
                            delta = chunk["choices"][0].get("delta", {})
                            token = delta.get("content", "")
                            if not token:
                                continue

                            sentence_buffer += token
                            min_len = self.first_chunk_min if is_first_sentence else self.normal_chunk_min

                            if len(sentence_buffer) >= min_len:
                                result = self._try_split(sentence_buffer, sentence_endings, pause_endings, min_len)
                                if result:
                                    sentence, sentence_buffer = result
                                    if is_first_sentence:
                                        elapsed = time.monotonic() - stream_start
                                        self._first_sentence_times.append(elapsed)
                                        logger.info(f"First sentence in {elapsed*1000:.0f}ms: '{sentence[:30]}...'")
                                        is_first_sentence = False
                                    yield sentence

                        except Exception:
                            continue

            # Flush remaining buffer
            if sentence_buffer.strip():
                if is_first_sentence:
                    elapsed = time.monotonic() - stream_start
                    self._first_sentence_times.append(elapsed)
                yield sentence_buffer.strip()

        except Exception as e:
            logger.error(f"LLM stream error: {e}")
            yield "Sorry, I didn't catch that. Could you say it again?"

    def _try_split(self, buffer: str, endings: set, pauses: set, min_len: int) -> tuple[str, str] | None:
        """Try to split buffer at a natural boundary. Returns (sentence, remaining) or None."""
        # Priority 1: sentence-ending punctuation
        for i in range(len(buffer) - 1, min_len - 2, -1):
            if buffer[i] in endings:
                sentence = buffer[:i + 1].strip()
                remaining = buffer[i + 1:]
                if sentence:
                    return (sentence, remaining)

        # Priority 2: pause punctuation if buffer is getting long
        if len(buffer) > min_len * 2:
            for i in range(len(buffer) - 1, min_len - 2, -1):
                if buffer[i] in pauses:
                    sentence = buffer[:i + 1].strip()
                    remaining = buffer[i + 1:]
                    if sentence:
                        return (sentence, remaining)

        # Priority 3: force break if buffer is very long (3x min)
        if len(buffer) > min_len * 3:
            # Try to break at last space
            last_space = buffer.rfind(' ', min_len, len(buffer))
            if last_space > 0:
                sentence = buffer[:last_space].strip()
                remaining = buffer[last_space + 1:]
                if sentence:
                    return (sentence, remaining)
            # Hard break
            sentence = buffer[:min_len * 2].strip()
            remaining = buffer[min_len * 2:]
            if sentence:
                return (sentence, remaining)

        return None

    def _build_system(self, emotion: dict | None) -> str:
        prompt = self.system_prompt
        if emotion and emotion.get("emotion") != "neutral":
            prompt += f"\n\n[Voice emotion detected: {emotion['emotion']} (confidence: {emotion.get('confidence', 0)})]"
        return prompt

    def get_latency_stats(self) -> dict:
        """Get first-sentence latency statistics."""
        if not self._first_sentence_times:
            return {"total_calls": self._total_calls, "first_sentence": {"count": 0}}
        import statistics
        times = self._first_sentence_times
        return {
            "total_calls": self._total_calls,
            "first_sentence": {
                "count": len(times),
                "median_ms": round(statistics.median(times) * 1000),
                "p90_ms": round(sorted(times)[int(len(times) * 0.9)] * 1000) if len(times) >= 10 else None,
                "mean_ms": round(statistics.mean(times) * 1000),
                "min_ms": round(min(times) * 1000),
            },
        }