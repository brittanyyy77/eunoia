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

# Global interrupt latency tracking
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
    """Latency statistics endpoint for benchmarking and the dashboard."""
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
    """Serve the benchmark visualization dashboard."""
    return FileResponse("frontend/dashboard.html")


@app.get("/call/summary/{session_id}")
async def call_summary_page(session_id: str):
    """Serve the post-call review page."""
    return FileResponse("frontend/post-call.html")


@app.get("/api/call/summary/{session_id}")
async def call_summary_api(session_id: str):
    """API: get call summary data for the post-call review page."""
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


@app.websocket("/ws/call/{session_id}")
async def voice_call(websocket: WebSocket, session_id: str):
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
    # Track when AI started speaking for interrupt latency measurement
    speaking_start_time = 0.0
    # Track when first loud chunk was detected (start of interrupt attempt)
    first_loud_chunk_time = 0.0

    session.websocket = websocket

    try:
        await websocket.send_json({"type": "audio_config", **tts_engine.get_audio_config()})
    except Exception as e:
        logger.error(f"Failed to send audio config: {e}")

    def check_interrupt(audio_bytes: bytes) -> bool:
        nonlocal interrupt_counter, first_loud_chunk_time
        import numpy as np
        try:
            audio_data = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
            audio_data /= 32768.0
            if len(audio_data) == 0:
                return False
            rms = float(np.sqrt(np.mean(audio_data**2)))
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
        except Exception:
            return False

    async def do_interrupt():
        nonlocal interrupted, is_speaking, interrupt_counter, interrupt_cooldown_time, first_loud_chunk_time
        interrupted = True
        is_speaking = False
        now = _time.monotonic()
        
        # Measure interrupt latency: from first loud chunk detection to interrupt signal sent
        if first_loud_chunk_time > 0:
            latency_ms = (now - first_loud_chunk_time) * 1000
            _interrupt_latencies.append(latency_ms)
            logger.info(f"Interrupt latency: {latency_ms:.0f}ms (voice detect -> signal sent)")
        
        interrupt_counter = 0
        first_loud_chunk_time = 0.0
        interrupt_cooldown_time = now
        transcriber.clear_buffer()
        await websocket.send_json({"type": "interrupt"})
        await websocket.send_json({"type": "speaking_end"})

    def in_cooldown() -> bool:
        if interrupt_cooldown_time == 0.0:
            return False
        return (_time.monotonic() - interrupt_cooldown_time) < INTERRUPT_COOLDOWN

    try:
        while True:
            data = await websocket.receive()

            if "bytes" in data:
                audio_chunk = data["bytes"]
                
                if is_speaking:
                    if check_interrupt(audio_chunk):
                        await do_interrupt()
                    continue

                if in_cooldown():
                    continue

                result = await transcriber.process_chunk(audio_chunk)

                if result and result.get("text"):
                    emotion = await emotion_analyzer.analyze(transcriber.get_audio_buffer())
                    transcript_msg = {"type": "transcript", "text": result["text"], "is_final": result.get("is_final", False), "emotion": emotion}
                    await websocket.send_json(transcript_msg)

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
                        await websocket.send_json({"type": "speaking_start"})

                        full_response = ""
                        sentence_index = 0

                        async for sentence in llm_client.chat_stream(result["text"], emotion=emotion, history=session.get_history()):
                            if interrupted:
                                break
                            full_response += sentence
                            sentence_index += 1
                            await websocket.send_json({"type": "response_chunk", "text": sentence, "index": sentence_index})
                            await websocket.send_json({"type": "tts_start"})
                            async for tts_chunk in tts_engine.synthesize_stream(sentence):
                                if interrupted:
                                    break
                                await websocket.send_bytes(tts_chunk)
                            await websocket.send_json({"type": "tts_chunk_end"})
                            if interrupted:
                                break

                        if full_response:
                            session.add_response(full_response)
                        await websocket.send_json({"type": "response", "text": full_response, "was_interrupted": interrupted})
                        await websocket.send_json({"type": "audio_end"})

                        if not interrupted:
                            is_speaking = False
                            transcriber.clear_buffer()
                            await websocket.send_json({"type": "speaking_end"})

            elif "text" in data:
                msg = json.loads(data["text"])
                if msg.get("type") == "end_call":
                    # Send session_id so frontend can redirect to post-call page
                    await websocket.send_json({"type": "call_ended", "session_id": session_id})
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
            await websocket.send_json({"type": "error", "message": str(e)})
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