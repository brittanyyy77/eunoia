import os
import logging
import httpx

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self):
        self.api_key = os.getenv("LLM_API_KEY", "")
        self.base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
        self.model = os.getenv("LLM_MODEL", "gpt-4o")
        self.system_prompt = os.getenv("SYSTEM_PROMPT", "You are a caring AI companion. Respond naturally and warmly.")

    async def chat(self, user_text: str, emotion: dict | None = None, history: list | None = None) -> str:
        full_text = ""
        async for sentence in self.chat_stream(user_text, emotion=emotion, history=history):
            full_text += sentence
        return full_text

    async def chat_stream(self, user_text: str, emotion: dict | None = None, history: list | None = None):
        messages = [{"role": "system", "content": self._build_system(emotion)}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_text})

        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {"model": self.model, "messages": messages, "max_tokens": 300, "temperature": 0.8, "stream": True}

        sentence_buffer = ""
        sentence_endings = set('\u3002\uff01\uff1f\uff1b\n.!?;')
        pause_endings = set('\uff0c\u3001,\uff1a:')
        min_chunk_length = 8

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                async with client.stream("POST", f"{self.base_url}/chat/completions", headers=headers, json=payload) as response:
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
                            if len(sentence_buffer) >= min_chunk_length:
                                for i in range(len(sentence_buffer) - 1, -1, -1):
                                    if sentence_buffer[i] in sentence_endings:
                                        sentence = sentence_buffer[:i + 1].strip()
                                        sentence_buffer = sentence_buffer[i + 1:]
                                        if sentence:
                                            yield sentence
                                        break
                                    elif sentence_buffer[i] in pause_endings and len(sentence_buffer) > min_chunk_length * 2:
                                        sentence = sentence_buffer[:i + 1].strip()
                                        sentence_buffer = sentence_buffer[i + 1:]
                                        if sentence:
                                            yield sentence
                                        break
                        except Exception:
                            continue
            if sentence_buffer.strip():
                yield sentence_buffer.strip()
        except Exception as e:
            logger.error(f"LLM stream error: {e}")
            yield "Sorry, I didn't catch that. Could you say it again?"

    def _build_system(self, emotion: dict | None) -> str:
        prompt = self.system_prompt
        if emotion and emotion.get("emotion") != "neutral":
            prompt += f"\n\n[Voice emotion detected: {emotion['emotion']} (confidence: {emotion.get('confidence', 0)})]"
        return prompt