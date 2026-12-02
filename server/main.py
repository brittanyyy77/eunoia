import os
import json
import asyncio
import logging
import time as _time
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from dotenv import load_dotenv

from server.transcriber import Transcriber
from server.emotion import EmotionAnalyzer
from server.tts import TTSEngine
from server.llm import LLMClient
from server.mcp import setup_mcp_routes
from server.session import SessionManager

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

session_manager = SessionManager()

INTERRUPT_RMS_THRESHOLD = float(os.getenv("INTERRUPT_RMS_THRESHOLD", "0.03"))
INTERRUPT_CONSECUTIVE = int(os.getenv("INTERRUPT_CONSECUTIVE", "2"))
INTERRUPT_COOLDOWN = float(os.getenv("INTERRUPT_COOLDOWN", "0.5"))
AUDIO_LEVEL_INTERVAL = float(os.getenv("AUDIO_LEVEL_INTERVAL", "0.1"))  # send audio_level every N seconds

_interrupt_latencies = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Eunoia server...")
    await session_manager.initialize()
    yield
    logger.info("Shutting down...")
    await session_manager.cleanup()


app = FastAPI(title="eunoia", lifespan=lifespan)

app.mount("/static", StaticFiles(directory="frontend"), name="static")

if os.getenv("MCP_ENABLED", "true").lower() == "true":
    setup_mcp_routes(app, session_manager)


@app.get("/")
async def index():
    return FileResponse("frontend/index.html")


@app.get("/stats")
async def stats():
    import statistics
    result = {
        "sessions": {
            "active": len(session_manager.list_sessions()),
            "completed": len(session_manager.list_completed_sessions()),
        },
        "interrupt": _interrupt_stats(),
    }
    for sid in session_manager.list_sessions():
        session = session_manager.get_session(sid)
        if session:
            result["transcriber"] = session.transcriber.get_latency_stats()
            result["llm"] = session.llm_client.get_latency_stats()
            break
    return JSONResponse(result)


@app.get("/stats/dashboard")
async def stats_dashboard():
    return FileResponse("frontend/dashboard.html")


@app.get("/call/summary/{session_id}")
async def call_summary_page(session_id: str):
    return FileResponse("frontend/post-call.html")


@app.get("/api/call/summary/{session_id}")
async def call_summary_api(session_id: str):
    summary = session_manager.get_completed_session(session_id)
    if summary:
        return JSONResponse(summary)
    return JSONResponse({"error": "session not found"}, status_code=404)


def _interrupt_stats() -> dict:
    if not _interrupt_latencies:
        return {"count": 0}
    import statistics
    return {
        "count": len(_interrupt_latencies),
        "median_ms": round(statistics.median(_interrupt_latencies)),
        "mean_ms": round(statistics.mean(_interrupt_latencies)),
        "min_ms": round(min(_interrupt_latencies)),
        "max_ms": round(max(_interrupt_latencies)),
        "p90_ms": round(sorted(_interrupt_latencies)[int(len(_interrupt_latencies) * 0.9)]) if len(_interrupt_latencies) >= 10 else None,
    }


def _compute_rms(audio_bytes: bytes) -> float:
    """Compute RMS energy from raw PCM16 audio bytes."""
    import numpy as np
    try:
        audio_data = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
        audio_data /= 32768.0
        if len(audio_data) == 0:
            return 0.0
        return float(np.sqrt(np.mean(audio_data**2)))
    except Exception:
        return 0.0


@app.websocket("/ws/call/{session_id}")
async def voice_call(websocket: WebSocket, session_id: str):
    """Streaming pipeline voice call with unified WebSocket event layer.
    
    All events follow a consistent format:
    {
        "type": "<event_type>",
        "call_id": "<session_id>",
        "data": { ... }
    }
    
    Server -> Client events:
        audio_config      - TTS sample rate and format, sent on connect
        audio_level       - Real-time mic RMS level for waveform visualization
        transcript        - User speech transcription (partial or final)
        emotion_update    - Detected emotion from user's voice
        speaking_start    - AI begins speaking
        speaking_end      - AI finished speaking
        response_chunk    - One sentence of AI reply text (streaming)
        tts_start         - TTS audio for one sentence begins
        tts_chunk_end     - TTS audio for one sentence ends
        audio_end         - Full AI response complete
        call_interrupted  - User interrupted AI mid-speech
        call_ended        - Call has ended, includes session_id for post-call page
        error             - Something went wrong
    
    Client -> Server events:
        end_call          - User hangs up
        user_interrupt    - Frontend-triggered interrupt
        ping              - Keepalive
    """
    await websocket.accept()
    logger.info(f"Voice call connected: {session_id}")

    session = session_manager.get_or_create(session_id)
    transcriber = session.transcriber
    emotion_analyzer = session.emotion_analyzer
    tts_engine = session.tts_engine
    llm_client = session.llm_client
    
    is_speaking = False
    interrupted = False
    interrupt_counter = 0
    interrupt_cooldown_time = 0.0
    speaking_start_time = 0.0
    first_loud_chunk_time = 0.0
    last_audio_level_time = 0.0

    session.websocket = websocket

    def _evt(event_type: str, data: dict = None) -> dict:
        """Build a unified event message."""
        msg = {"type": event_type, "call_id": session_id}
        if data:
            msg["data"] = data
        return msg

    try:
        await websocket.send_json(_evt("audio_config", tts_engine.get_audio_config()))
    except Exception as e:
        logger.error(f"Failed to send audio config: {e}")

    def check_interrupt(audio_bytes: bytes) -> bool:
        nonlocal interrupt_counter, first_loud_chunk_time
        rms = _compute_rms(audio_bytes)
        if rms > INTERRUPT_RMS_THRESHOLD:
            interrupt_counter += 1
            if interrupt_counter == 1:
                first_loud_chunk_time = _time.monotonic()
            if interrupt_counter >= INTERRUPT_CONSECUTIVE:
                return True
        else:
            interrupt_counter = 0
            first_loud_chunk_time = 0.0
        return False

    async def do_interrupt():
        nonlocal interrupted, is_speaking, interrupt_counter, interrupt_cooldown_time, first_loud_chunk_time
        interrupted = True
        is_speaking = False
        now = _time.monotonic()
        if first_loud_chunk_time > 0:
            latency_ms = (now - first_loud_chunk_time) * 1000
            _interrupt_latencies.append(latency_ms)
            logger.info(f"Interrupt latency: {latency_ms:.0f}ms")
            await websocket.send_json(_evt("call_interrupted", {"latency_ms": round(latency_ms)}))
        else:
            await websocket.send_json(_evt("call_interrupted", {}))
        interrupt_counter = 0
        first_loud_chunk_time = 0.0
        interrupt_cooldown_time = now
        transcriber.clear_buffer()
        await websocket.send_json(_evt("speaking_end"))

    def in_cooldown() -> bool:
        if interrupt_cooldown_time == 0.0:
            return False
        return (_time.monotonic() - interrupt_cooldown_time) < INTERRUPT_COOLDOWN

    try:
        while True:
            data = await websocket.receive()

            if "bytes" in data:
                audio_chunk = data["bytes"]

                # Send real-time audio level for waveform visualization
                now = _time.monotonic()
                if now - last_audio_level_time >= AUDIO_LEVEL_INTERVAL:
                    rms = _compute_rms(audio_chunk)
                    # Normalize to 0-1 range (clamp at 0.15 as practical max for speech)
                    level = min(rms / 0.15, 1.0)
                    await websocket.send_json(_evt("audio_level", {"level": round(level, 3), "rms": round(rms, 4)}))
                    last_audio_level_time = now
                
                if is_speaking:
                    if check_interrupt(audio_chunk):
                        await do_interrupt()
                    continue

                if in_cooldown():
                    continue

                result = await transcriber.process_chunk(audio_chunk)

                if result and result.get("text"):
                    emotion = await emotion_analyzer.analyze(transcriber.get_audio_buffer())

                    # Send transcript event
                    await websocket.send_json(_evt("transcript", {
                        "text": result["text"],
                        "is_final": result.get("is_final", False),
                    }))

                    # Send emotion_update event separately
                    if emotion:
                        await websocket.send_json(_evt("emotion_update", {
                            "emotion": emotion.get("emotion", "neutral"),
                            "confidence": emotion.get("confidence", 0),
                            "features": emotion.get("features", {}),
                        }))

                    if result.get("is_final"):
                        session.add_transcript(result["text"], emotion)
                        emotion_label = emotion.get("emotion", "neutral") if emotion else "neutral"
                        tts_engine.set_emotion(emotion_label)

                        is_speaking = True
                        interrupted = False
                        interrupt_counter = 0
                        first_loud_chunk_time = 0.0
                        speaking_start_time = _time.monotonic()
                        transcriber.clear_buffer()
                        await websocket.send_json(_evt("speaking_start"))

                        full_response = ""
                        sentence_index = 0

                        async for sentence in llm_client.chat_stream(result["text"], emotion=emotion, history=session.get_history()):
                            if interrupted:
                                break
                            full_response += sentence
                            sentence_index += 1
                            await websocket.send_json(_evt("response_chunk", {"text": sentence, "index": sentence_index}))
                            await websocket.send_json(_evt("tts_start", {"sentence_index": sentence_index}))
                            async for tts_chunk in tts_engine.synthesize_stream(sentence):
                                if interrupted:
                                    break
                                await websocket.send_bytes(tts_chunk)
                            await websocket.send_json(_evt("tts_end", {"sentence_index": sentence_index}))
                            if interrupted:
                                break

                        if full_response:
                            session.add_response(full_response)
                        await websocket.send_json(_evt("audio_end", {"text": full_response, "was_interrupted": interrupted}))

                        if not interrupted:
                            is_speaking = False
                            transcriber.clear_buffer()
                            await websocket.send_json(_evt("speaking_end"))

            elif "text" in data:
                msg = json.loads(data["text"])
                if msg.get("type") == "end_call":
                    await websocket.send_json(_evt("call_ended", {"session_id": session_id}))
                    break
                elif msg.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})
                elif msg.get("type") == "user_interrupt":
                    if is_speaking:
                        await do_interrupt()

    except WebSocketDisconnect:
        logger.info(f"Voice call disconnected: {session_id}")
    except Exception as e:
        logger.error(f"Error in voice call: {e}")
        try:
            await websocket.send_json(_evt("error", {"message": str(e)}))
        except Exception:
            pass
    finally:
        session.websocket = None
        await session_manager.finalize_session(session_id)


if __name__ == "__main__":
    ssl_cert = os.getenv("SSL_CERT")
    ssl_key = os.getenv("SSL_KEY")
    port = int(os.getenv("PORT", 8443))
    host = os.getenv("HOST", "0.0.0.0")
    ssl_kwargs = {}
    if ssl_cert and ssl_key and os.path.exists(ssl_cert):
        ssl_kwargs = {"ssl_certfile": ssl_cert, "ssl_keyfile": ssl_key}
    uvicorn.run("server.main:app", host=host, port=port, **ssl_kwargs)