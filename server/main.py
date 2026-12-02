import os
import json
import asyncio
import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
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

    session.websocket = websocket

    try:
        await websocket.send_json({"type": "audio_config", **tts_engine.get_audio_config()})
    except Exception as e:
        logger.error(f"Failed to send audio config: {e}")

    def check_interrupt(audio_bytes: bytes) -> bool:
        nonlocal interrupt_counter
        import numpy as np
        try:
            audio_data = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
            audio_data /= 32768.0
            if len(audio_data) == 0:
                return False
            rms = float(np.sqrt(np.mean(audio_data**2)))
            if rms > INTERRUPT_RMS_THRESHOLD:
                interrupt_counter += 1
                if interrupt_counter >= INTERRUPT_CONSECUTIVE:
                    logger.info(f"User interrupt detected! RMS={rms:.4f}, consecutive={interrupt_counter}")
                    return True
            else:
                interrupt_counter = 0
            return False
        except Exception:
            return False

    try:
        while True:
            data = await websocket.receive()

            if "bytes" in data:
                audio_chunk = data["bytes"]
                
                if is_speaking:
                    if check_interrupt(audio_chunk):
                        interrupted = True
                        is_speaking = False
                        interrupt_counter = 0
                        transcriber.clear_buffer()
                        logger.info("Interrupt: stopping AI, switching to listen")
                        await websocket.send_json({"type": "interrupt"})
                        await websocket.send_json({"type": "speaking_end"})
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
                        transcriber.clear_buffer()
                        await websocket.send_json({"type": "speaking_start"})

                        full_response = ""
                        sentence_index = 0

                        async for sentence in llm_client.chat_stream(result["text"], emotion=emotion, history=session.get_history()):
                            if interrupted:
                                logger.info(f"LLM interrupted at sentence {sentence_index}")
                                break
                            full_response += sentence
                            sentence_index += 1
                            await websocket.send_json({"type": "response_chunk", "text": sentence, "index": sentence_index})
                            await websocket.send_json({"type": "tts_start"})
                            async for tts_chunk in tts_engine.synthesize_stream(sentence):
                                if interrupted:
                                    logger.info("TTS interrupted mid-stream")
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
                    break
                elif msg.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})
                elif msg.get("type") == "user_interrupt":
                    if is_speaking:
                        interrupted = True
                        is_speaking = False
                        interrupt_counter = 0
                        transcriber.clear_buffer()
                        logger.info("Frontend-triggered interrupt")
                        await websocket.send_json({"type": "interrupt"})
                        await websocket.send_json({"type": "speaking_end"})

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