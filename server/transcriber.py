import asyncio
import io
import logging
import numpy as np
import os
import re
import time
import httpx

logger = logging.getLogger(__name__)


class Transcriber:
    """Speech-to-text with hybrid local-first + cloud fallback, silence detection and garbage filtering.
    
    STT_MODE options:
    - cloud: cloud-only (original behavior)
    - local: local-only whisper
    - hybrid: local whisper first, cloud fallback if local fails or times out
    
    In hybrid mode, local transcription runs first with a timeout. If it fails,
    times out, or returns empty/garbage, the audio is sent to cloud as fallback.
    This gives you local-speed latency with cloud reliability.
    """

    GARBAGE_PATTERNS = [
        r'^\s*$',
        r'^[.\u3002\uff0c,!\uff01?\uff1f\s]+$',
        r'^(\u5583|\u554a|\u54e6|\u5443|\u989d)+$',
        r'\u8b1d\u8b1d\u5927\u5bb6',
        r'\u8bf7\u4e0d\u541d\u70b9\u8d5e',
        r'\u8ba2\u9605',
        r'\u611f\u8c22\u6536\u770b',
        r'\u5b57\u5e55',
        r'Music',
        r'^\[.*\]$',
        r'^\(.*\)$',
        r'thank you for watching',
        r'subscribe',
        r'please like',
    ]

    def __init__(self):
        self.mode = os.getenv("STT_MODE", "cloud")  # cloud | local | hybrid
        self.language = os.getenv("LANGUAGE", "zh")
        self.audio_buffer = bytearray()
        self.sample_rate = 16000
        self.silence_threshold = float(os.getenv("SILENCE_THRESHOLD", "0.01"))
        self.silence_duration = float(os.getenv("SILENCE_DURATION", "1.5"))
        self.last_speech_time = 0
        self.chunk_count = 0
        self.min_audio_length = float(os.getenv("MIN_AUDIO_LENGTH", "1.0"))
        self.max_audio_length = float(os.getenv("MAX_AUDIO_LENGTH", "8.0"))
        self.min_text_length = int(os.getenv("MIN_TEXT_LENGTH", "2"))
        self.last_transcribed_text = ""
        self._garbage_re = [re.compile(p, re.IGNORECASE) for p in self.GARBAGE_PATTERNS]
        self.local_timeout = float(os.getenv("LOCAL_STT_TIMEOUT", "3.0"))  # seconds before falling back to cloud

        # Latency tracking
        self._local_times = []
        self._cloud_times = []
        self._fallback_count = 0
        self._total_transcriptions = 0

        self.local_model = None
        if self.mode in ("local", "hybrid"):
            self._init_local()
        if self.mode in ("cloud", "hybrid"):
            self._init_cloud()

        logger.info(f"STT mode: {self.mode}" + (f", local timeout: {self.local_timeout}s" if self.mode == "hybrid" else ""))

    def _init_local(self):
        try:
            from faster_whisper import WhisperModel
            model_size = os.getenv("WHISPER_MODEL", "base")
            device = "cuda" if self._has_gpu() else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"
            logger.info(f"Loading local whisper: {model_size} on {device}")
            self.local_model = WhisperModel(model_size, device=device, compute_type=compute_type)
        except ImportError:
            logger.warning("faster-whisper not installed, local STT unavailable")
            if self.mode == "local":
                raise
            # In hybrid mode, just skip local — will always use cloud
            self.local_model = None
        except Exception as e:
            logger.error(f"Failed to load local whisper: {e}")
            if self.mode == "local":
                raise
            self.local_model = None

    def _init_cloud(self):
        self.stt_provider = os.getenv("STT_PROVIDER", "groq")
        self.stt_api_key = os.getenv("STT_API_KEY", "")
        self.stt_model = os.getenv("STT_MODEL", "")
        providers = {
            "groq": {"url": "https://api.groq.com/openai/v1/audio/transcriptions", "default_model": "whisper-large-v3"},
            "deepgram": {"url": "https://api.deepgram.com/v1/listen", "default_model": "nova-2"},
            "aliyun": {"url": os.getenv("STT_ENDPOINT", "https://nls-gateway.aliyuncs.com/stream/v1/asr"), "default_model": "default"},
            "volcengine": {"url": os.getenv("STT_ENDPOINT", "https://openspeech.bytedance.com/api/v1/asr"), "default_model": "default"},
            "baidu": {"url": "https://vop.baidu.com/server_api", "default_model": "default"},
        }
        if self.stt_provider not in providers:
            raise ValueError(f"Unknown STT provider: {self.stt_provider}. Supported: {', '.join(providers.keys())}")
        cfg = providers[self.stt_provider]
        self.stt_url = cfg["url"]
        if not self.stt_model:
            self.stt_model = cfg["default_model"]
        logger.info(f"Cloud STT: {self.stt_provider} ({self.stt_model})")

    def _has_gpu(self):
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    def _is_garbage(self, text: str) -> bool:
        if not text:
            return True
        t = text.strip()
        if len(t) < self.min_text_length:
            return True
        for pattern in self._garbage_re:
            if pattern.search(t):
                return True
        if len(set(t.replace(' ', ''))) <= 1:
            return True
        return False

    async def process_chunk(self, audio_bytes: bytes) -> dict | None:
        self.audio_buffer.extend(audio_bytes)
        self.chunk_count += 1
        audio_data = self._bytes_to_numpy(self.audio_buffer)
        duration = len(audio_data) / self.sample_rate
        if duration < self.min_audio_length:
            return None
        window = min(int(self.sample_rate * 0.3), len(audio_data))
        recent_samples = audio_data[-window:]
        rms = np.sqrt(np.mean(recent_samples**2))
        if rms < self.silence_threshold:
            self.last_speech_time += 0.3
        else:
            self.last_speech_time = 0
        should_transcribe = (
            (self.last_speech_time >= self.silence_duration and duration >= self.min_audio_length)
            or duration >= self.max_audio_length
        )
        if should_transcribe:
            text = await self._transcribe(audio_data)
            if text and not self._is_garbage(text) and text != self.last_transcribed_text:
                is_final = self.last_speech_time >= self.silence_duration
                self.last_transcribed_text = text
                return {"text": text, "is_final": is_final}
            else:
                if text == self.last_transcribed_text:
                    logger.debug(f"Dedup: '{text[:30]}...'")
                self.clear_buffer()
        return None

    async def _transcribe(self, audio_data: np.ndarray) -> str:
        self._total_transcriptions += 1

        if self.mode == "local":
            return await self._transcribe_local(audio_data)
        elif self.mode == "cloud":
            return await self._transcribe_cloud_timed(audio_data)
        elif self.mode == "hybrid":
            return await self._transcribe_hybrid(audio_data)
        return ""

    async def _transcribe_hybrid(self, audio_data: np.ndarray) -> str:
        """Local-first with cloud fallback.
        
        1. Try local whisper with timeout
        2. If local succeeds and result is not garbage, return it
        3. If local fails/times out/returns garbage, fall back to cloud
        """
        # Try local first
        if self.local_model is not None:
            try:
                t0 = time.monotonic()
                local_text = await asyncio.wait_for(
                    self._transcribe_local(audio_data),
                    timeout=self.local_timeout
                )
                elapsed = time.monotonic() - t0
                self._local_times.append(elapsed)

                if local_text and not self._is_garbage(local_text):
                    logger.info(f"Local STT: {elapsed*1000:.0f}ms '{local_text[:40]}...'")
                    return local_text
                else:
                    logger.info(f"Local STT returned garbage ({elapsed*1000:.0f}ms), falling back to cloud")
            except asyncio.TimeoutError:
                logger.warning(f"Local STT timed out ({self.local_timeout}s), falling back to cloud")
            except Exception as e:
                logger.error(f"Local STT error: {e}, falling back to cloud")

        # Cloud fallback
        self._fallback_count += 1
        return await self._transcribe_cloud_timed(audio_data)

    async def _transcribe_cloud_timed(self, audio_data: np.ndarray) -> str:
        """Cloud transcription with latency tracking."""
        t0 = time.monotonic()
        text = await self._transcribe_cloud(audio_data)
        elapsed = time.monotonic() - t0
        self._cloud_times.append(elapsed)
        if text:
            logger.info(f"Cloud STT: {elapsed*1000:.0f}ms '{text[:40]}...'")
        return text

    async def _transcribe_local(self, audio_data: np.ndarray) -> str:
        loop = asyncio.get_event_loop()
        segments, _ = await loop.run_in_executor(
            None,
            lambda: self.local_model.transcribe(audio_data, language=self.language, beam_size=5, vad_filter=True)
        )
        text = "".join(s.text for s in segments).strip()
        return text

    async def _transcribe_cloud(self, audio_data: np.ndarray) -> str:
        import soundfile as sf
        wav_buffer = io.BytesIO()
        sf.write(wav_buffer, audio_data, self.sample_rate, format="WAV")
        wav_bytes = wav_buffer.getvalue()
        try:
            handler = {
                "groq": self._transcribe_groq,
                "deepgram": self._transcribe_deepgram,
                "aliyun": self._transcribe_aliyun,
                "volcengine": self._transcribe_volcengine,
                "baidu": self._transcribe_baidu,
            }.get(self.stt_provider)
            if handler:
                return await handler(wav_bytes)
            return ""
        except Exception as e:
            logger.error(f"Cloud STT error: {e}")
            return ""

    async def _transcribe_groq(self, wav_bytes: bytes) -> str:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(self.stt_url, headers={"Authorization": f"Bearer {self.stt_api_key}"}, files={"file": ("audio.wav", wav_bytes, "audio/wav")}, data={"model": self.stt_model, "language": self.language, "response_format": "json"})
            resp.raise_for_status()
            return resp.json().get("text", "").strip()

    async def _transcribe_deepgram(self, wav_bytes: bytes) -> str:
        params = {"model": self.stt_model, "language": self.language, "smart_format": "true"}
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(self.stt_url, headers={"Authorization": f"Token {self.stt_api_key}", "Content-Type": "audio/wav"}, params=params, content=wav_bytes)
            resp.raise_for_status()
            data = resp.json()
            channels = data.get("results", {}).get("channels", [])
            if channels:
                alts = channels[0].get("alternatives", [])
                if alts:
                    return alts[0].get("transcript", "").strip()
            return ""

    async def _transcribe_aliyun(self, wav_bytes: bytes) -> str:
        appkey = os.getenv("STT_APPKEY", "")
        token = self.stt_api_key
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(self.stt_url, headers={"X-NLS-Token": token, "Content-Type": "application/octet-stream"}, params={"appkey": appkey, "format": "wav", "sample_rate": self.sample_rate}, content=wav_bytes)
            resp.raise_for_status()
            data = resp.json()
            return data.get("result", "").strip()

    async def _transcribe_volcengine(self, wav_bytes: bytes) -> str:
        import base64
        appid = os.getenv("STT_APPID", "")
        payload = {"app": {"appid": appid, "cluster": "volcengine_streaming_common"}, "user": {"uid": "eunoia"}, "audio": {"format": "wav", "rate": self.sample_rate, "language": "zh-CN", "bits": 16, "channel": 1}, "request": {"sequence": 1, "nbest": 1}, "addition": {"with_speaker_info": False}}
        audio_b64 = base64.b64encode(wav_bytes).decode()
        payload["audio"]["data"] = audio_b64
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(self.stt_url, headers={"Authorization": f"Bearer;{self.stt_api_key}", "Content-Type": "application/json"}, json=payload)
            resp.raise_for_status()
            data = resp.json()
            utterances = data.get("result", {}).get("text", "")
            return utterances.strip() if utterances else ""

    async def _transcribe_baidu(self, wav_bytes: bytes) -> str:
        import base64
        audio_b64 = base64.b64encode(wav_bytes).decode()
        payload = {"format": "wav", "rate": self.sample_rate, "channel": 1, "cuid": "eunoia", "token": self.stt_api_key, "speech": audio_b64, "len": len(wav_bytes)}
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(self.stt_url, headers={"Content-Type": "application/json"}, json=payload)
            resp.raise_for_status()
            data = resp.json()
            results = data.get("result", [])
            return results[0].strip() if results else ""

    def _bytes_to_numpy(self, audio_bytes: bytearray) -> np.ndarray:
        try:
            import soundfile as sf
            audio_io = io.BytesIO(bytes(audio_bytes))
            audio_data, sr = sf.read(audio_io, dtype="float32")
            if sr != self.sample_rate:
                ratio = self.sample_rate / sr
                n_samples = int(len(audio_data) * ratio)
                audio_data = np.interp(np.linspace(0, len(audio_data), n_samples), np.arange(len(audio_data)), audio_data)
            return audio_data
        except Exception:
            audio_data = np.frombuffer(bytes(audio_bytes), dtype=np.int16).astype(np.float32)
            audio_data /= 32768.0
            return audio_data

    def get_audio_buffer(self) -> bytes:
        return bytes(self.audio_buffer)

    def clear_buffer(self):
        self.audio_buffer = bytearray()
        self.chunk_count = 0
        self.last_speech_time = 0

    def get_latency_stats(self) -> dict:
        """Get transcription latency statistics for benchmarking."""
        def _stats(times):
            if not times:
                return {"count": 0}
            import statistics
            return {
                "count": len(times),
                "median_ms": round(statistics.median(times) * 1000),
                "p90_ms": round(sorted(times)[int(len(times) * 0.9)] * 1000) if len(times) >= 10 else None,
                "mean_ms": round(statistics.mean(times) * 1000),
            }
        return {
            "mode": self.mode,
            "total_transcriptions": self._total_transcriptions,
            "fallback_count": self._fallback_count,
            "fallback_rate": f"{self._fallback_count / max(self._total_transcriptions, 1) * 100:.1f}%",
            "local": _stats(self._local_times),
            "cloud": _stats(self._cloud_times),
        }