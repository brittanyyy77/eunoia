import os
import json
import asyncio
import logging
import time as _time
import collections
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
AUDIO_LEVEL_INTERVAL = float(os.getenv("AUDIO_LEVEL_INTERVAL", "0.1"))
RMS_SMOOTH_WINDOW = int(os.getenv("RMS_SMOOTH_WINDOW", "5"))  # moving average window size

# Latency tracking
_interrupt_detect_latencies = []   # voice detect -> interrupt signal sent (server-side)
_interrupt_e2e_latencies = []      # voice detect -> TTS actually stopped on client (round-trip)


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


def _stat_summary(times):
    if not times:
        return {"count": 0}
    import statistics
    return {
        "count": len(times),
        "median_ms": round(statistics.median(times)),
        "mean_ms": round(statistics.mean(times)),
        "min_ms": round(min(times)),
        "max_ms": round(max(times)),
        "p90_ms": round(sorted(times)[int(len(times) * 0.9)]) if len(times) >= 10 else None,
    }


def _interrupt_stats() -> dict:
    return {
        "server_side": _stat_summary(_interrupt_detect_latencies),
        "end_to_end": _stat_summary(_interrupt_e2e_latencies),
    }


def _compute_rms(audio_bytes: bytes) -> float:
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
    """Streaming pipeline voice call with unified event layer.
    
    Server -> Client events:
        audio_config, audio_level, transcript, emotion_update,
        speaking_start, speaking_end, response_chunk, tts_start, tts_end,
        audio_end, call_interrupted, call_ended, reconnected, error
    
    Client -> Server events:
        end_call, user_interrupt, interrupt_ack, ping
    
    interrupt_ack: client sends this after stopping TTS playback,
    with {server_ts} echoed back so we can compute end-to-end latency.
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
    # RMS smoothing: moving average over last N samples
    rms_buffer = collections.deque(maxlen=RMS_SMOOTH_WINDOW)

    # Check if this is a reconnection
    is_reconnect = session.websocket is not None or len(session.history) > 0
    session.websocket = websocket

    def _evt(event_type: str, data: dict = None) -> dict:
        msg = {"type": event_type, "call_id": session_id}
        if data:
            msg["data"] = data
        return msg

    try:
        await websocket.send_json(_evt("audio_config", tts_engine.get_audio_config()))
        # If reconnecting, tell client to clear stale UI and send transcript count
        if is_reconnect:
            await websocket.send_json(_evt("reconnected", {
                "turns_preserved": len(session.history),
                "last_emotion": session.last_emotion,
            }))
            logger.info(f"Session {session_id} reconnected, {len(session.history)} turns preserved")
    except Exception as e:
        logger.error(f"Failed to send initial config: {e}")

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
        detect_latency_ms = 0
        if first_loud_chunk_time > 0:
            detect_latency_ms = round((now - first_loud_chunk_time) * 1000)
            _interrupt_detect_latencies.append(detect_latency_ms)
            logger.info(f"Interrupt detect latency: {detect_latency_ms}ms")
        # Send interrupt with server timestamp so client can echo it back for e2e measurement
        await websocket.send_json(_evt("call_interrupted", {
            "detect_latency_ms": detect_latency_ms,
            "server_ts": now,  # client echoes this back in interrupt_ack
        }))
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

                # RMS smoothing: moving average
                raw_rms = _compute_rms(audio_chunk)
                rms_buffer.append(raw_rms)
                smooth_rms = sum(rms_buffer) / len(rms_buffer)

                # Send smoothed audio level for waveform visualization
                now = _time.monotonic()
                if now - last_audio_level_time >= AUDIO_LEVEL_INTERVAL:
                    level = min(smooth_rms / 0.15, 1.0)
                    await websocket.send_json(_evt("audio_level", {
                        "level": round(level, 3),
                        "rms": round(smooth_rms, 4),
                    }))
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

                    await websocket.send_json(_evt("transcript", {
                        "text": result["text"],
                        "is_final": result.get("is_final", False),
                    }))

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
                msg_type = msg.get("type", "")

                if msg_type == "end_call":
                    await websocket.send_json(_evt("call_ended", {"session_id": session_id}))
                    break
                elif msg_type == "ping":
                    await websocket.send_json({"type": "pong"})
                elif msg_type == "user_interrupt":
                    if is_speaking:
                        await do_interrupt()
                elif msg_type == "interrupt_ack":
                    # Client reports when TTS actually stopped playing
                    server_ts = msg.get("server_ts", 0)
                    if server_ts > 0:
                        e2e_ms = round((_time.monotonic() - server_ts) * 1000)
                        _interrupt_e2e_latencies.append(e2e_ms)
                        logger.info(f"Interrupt e2e latency: {e2e_ms}ms (detect -> TTS stopped on client)")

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