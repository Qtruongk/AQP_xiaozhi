import io
import os
import re
import sys
import json
import wave
import shutil
import struct
import base64
import time
import asyncio
from pathlib import Path
from contextlib import asynccontextmanager, AsyncExitStack
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
from google import genai
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import edge_tts
import opuslib

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
TTS_VOICE = os.getenv("TTS_VOICE", "vi-VN-HoaiMyNeural")
MCP_SCRIPT = os.path.join(os.path.dirname(__file__), "my_mcp.py")
YTDLP_BIN = os.path.join(os.path.dirname(sys.executable), "yt-dlp")

OUT_SAMPLE_RATE = 24000
FRAME_DURATION_MS = 60
OUT_SAMPLES_PER_FRAME = OUT_SAMPLE_RATE * FRAME_DURATION_MS // 1000  # 1440 samples
OUT_BYTES_PER_FRAME = OUT_SAMPLES_PER_FRAME * 2                      # 2880 bytes

IN_SAMPLE_RATE = 16000
IN_SAMPLES_PER_FRAME = IN_SAMPLE_RATE * FRAME_DURATION_MS // 1000    # 960 samples

OTA_DIR = Path(__file__).parent / "ota_files"
OTA_DIR.mkdir(exist_ok=True)
OTA_META_FILE = OTA_DIR / "ota_meta.json"
LOCAL_BUILD_BIN = Path.home() / "xiaozhi-esp32" / "build" / "xiaozhi.bin"

state = {
    "session": None,
    "tools_meta": [],
    "gemini_tools": None,
    "lock": asyncio.Lock(),
    "gemini": None,
    "esp32_ws": None,
    "esp32_proto_ver": 1,
    "esp32_session_id": "local-aqp-01",
    "esp32_lock": asyncio.Lock(),
    "oled_face": "😐",
    "current_emotion": "happy",
    "oled_text": "Sẵn sàng nhận câu hỏi...",
    "events": [],
    "music_task": None,
    "music_proc": None,
    "music_title": "",
    "pending_music": None,
}

def log_event(role: str, text: str, trace: list | None = None):
    state["events"].append({
        "id": int(time.time() * 1000),
        "role": role,
        "text": text,
        "trace": trace or [],
    })
    if len(state["events"]) > 30:
        state["events"] = state["events"][-30:]

def clean_text_for_tts(text: str) -> str:
    text = re.sub(r"[*_`#>-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

async def synthesize_tts_mp3(text: str) -> bytes:
    clean = clean_text_for_tts(text)
    if not clean:
        return b""
    try:
        comm = edge_tts.Communicate(clean, voice=TTS_VOICE)
        chunks = []
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                chunks.append(chunk["data"])
        data = b"".join(chunks)
        if data:
            return data
    except Exception as e:
        print(f"[TTS] Edge-TTS lỗi ({e}), chuyển sang gTTS...", file=sys.stderr)

    try:
        from gtts import gTTS
        def _gen_gtts() -> bytes:
            buf = io.BytesIO()
            gTTS(text=clean, lang="vi").write_to_fp(buf)
            return buf.getvalue()
        return await asyncio.to_thread(_gen_gtts)
    except Exception as e2:
        print(f"[TTS] gTTS lỗi: {e2}", file=sys.stderr)
        return b""

async def mp3_to_opus_frames(mp3_bytes: bytes) -> list[bytes]:
    if not mp3_bytes:
        return []
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-y", "-i", "pipe:0",
        "-f", "s16le", "-acodec", "pcm_s16le",
        "-ar", str(OUT_SAMPLE_RATE), "-ac", "1", "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    pcm_data, _ = await proc.communicate(input=mp3_bytes)
    if not pcm_data:
        return []

    encoder = opuslib.Encoder(OUT_SAMPLE_RATE, 1, opuslib.APPLICATION_VOIP)
    frames = []
    for i in range(0, len(pcm_data), OUT_BYTES_PER_FRAME):
        chunk = pcm_data[i:i + OUT_BYTES_PER_FRAME]
        if len(chunk) < OUT_BYTES_PER_FRAME:
            chunk = chunk + b"\x00" * (OUT_BYTES_PER_FRAME - len(chunk))
        frames.append(encoder.encode(chunk, OUT_SAMPLES_PER_FRAME))
    return frames

def opus_frames_to_wav(opus_frames: list[bytes], proto_ver: int) -> bytes:
    decoder = opuslib.Decoder(IN_SAMPLE_RATE, 1)
    pcm_chunks = []
    for raw in opus_frames:
        payload = raw
        if proto_ver == 2 and len(raw) > 16:
            payload = raw[16:]
        elif proto_ver == 3 and len(raw) > 4:
            payload = raw[4:]
        if not payload:
            continue
        try:
            pcm = decoder.decode(payload, IN_SAMPLES_PER_FRAME)
            pcm_chunks.append(pcm)
        except Exception:
            continue

    pcm_bytes = b"".join(pcm_chunks)
    if not pcm_bytes:
        return b""

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(IN_SAMPLE_RATE)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()

def pack_audio_frame(opus_payload: bytes, version: int) -> bytes:
    if version == 2:
        return struct.pack("!HHIII", 2, 0, 0, 0, len(opus_payload)) + opus_payload
    if version == 3:
        return struct.pack("!BBH", 0, 0, len(opus_payload)) + opus_payload
    return opus_payload

async def stop_music_stream():
    task = state.get("music_task")
    proc = state.get("music_proc")
    state["music_task"] = None
    state["music_proc"] = None
    state["music_title"] = ""

    if proc is not None and proc.returncode is None:
        try:
            proc.kill()
        except Exception:
            pass

    if task is not None and not task.done():
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

async def _music_stream_worker(title: str, stream_url: str):
    ws: WebSocket | None = state["esp32_ws"]
    if ws is None:
        return

    sid = state["esp32_session_id"]
    ver = state["esp32_proto_ver"]
    state["music_title"] = title
    state["oled_face"] = "🎵"
    state["oled_text"] = f"Đang phát: {title}"

    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5",
        "-i", stream_url,
        "-vn", "-f", "s16le", "-acodec", "pcm_s16le",
        "-ar", str(OUT_SAMPLE_RATE), "-ac", "1", "pipe:1",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    state["music_proc"] = proc
    encoder = opuslib.Encoder(OUT_SAMPLE_RATE, 1, opuslib.APPLICATION_AUDIO)

    try:
        async with state["esp32_lock"]:
            await ws.send_json({"type": "tts", "state": "start", "session_id": sid})
            await ws.send_json({"type": "llm", "emotion": "happy", "text": "🎵", "session_id": sid})
            await ws.send_json({
                "type": "tts",
                "state": "sentence_start",
                "text": f"🎵 {title}",
                "session_id": sid,
            })

            loop = asyncio.get_running_loop()
            start_t = loop.time()
            frame_idx = 0

            while True:
                if state["esp32_ws"] is not ws:
                    break
                pcm_chunk = await proc.stdout.read(OUT_BYTES_PER_FRAME)
                if not pcm_chunk:
                    break
                if len(pcm_chunk) < OUT_BYTES_PER_FRAME:
                    pcm_chunk = pcm_chunk + b"\x00" * (OUT_BYTES_PER_FRAME - len(pcm_chunk))

                opus_frame = encoder.encode(pcm_chunk, OUT_SAMPLES_PER_FRAME)
                await ws.send_bytes(pack_audio_frame(opus_frame, ver))

                frame_idx += 1
                if frame_idx > 5:
                    target_t = start_t + (frame_idx - 5) * (FRAME_DURATION_MS / 1000.0)
                    delay = target_t - loop.time()
                    if delay > 0:
                        await asyncio.sleep(delay)

            if state["esp32_ws"] is ws:
                await ws.send_json({"type": "tts", "state": "stop", "session_id": sid})
    except asyncio.CancelledError:
        if state["esp32_ws"] is ws:
            try:
                await ws.send_json({"type": "tts", "state": "stop", "session_id": sid})
            except Exception:
                pass
        raise
    except Exception as e:
        print(f"[YOUTUBE] Lỗi khi stream nhạc: {e}", file=sys.stderr)
    finally:
        if proc.returncode is None:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
        if state["music_title"] == title:
            state["music_title"] = ""
            state["oled_face"] = "😐"
            state["oled_text"] = "Đã phát xong nhạc."

async def resolve_youtube_audio(query: str) -> tuple[str, str]:
    yt_bin = YTDLP_BIN if os.path.isfile(YTDLP_BIN) else "yt-dlp"
    search_target = query if query.startswith("http") else f"ytsearch1:{query}"
    proc = await asyncio.create_subprocess_exec(
        yt_bin, "--no-playlist", "-f", "bestaudio/best",
        "--get-title", "--get-url", search_target,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        err = stderr.decode("utf-8", errors="ignore").strip().splitlines()
        raise RuntimeError(err[-1] if err else "Không tìm thấy video YouTube.")

    lines = [ln.strip() for ln in stdout.decode("utf-8", errors="ignore").splitlines() if ln.strip()]
    if len(lines) < 2:
        raise RuntimeError("Không trích xuất được đường dẫn âm thanh từ YouTube.")
    return lines[0], lines[-1]

async def push_answer_to_esp32(text: str, mp3_bytes: bytes) -> bool:
    ws: WebSocket | None = state["esp32_ws"]
    if ws is None:
        return False

    sid = state["esp32_session_id"]
    ver = state["esp32_proto_ver"]
    opus_frames = await mp3_to_opus_frames(mp3_bytes)
    clean_reply = clean_text_for_tts(text)

    if not state.get("oled_face"):
        state["oled_face"] = "😊"
    state["oled_text"] = clean_reply

    async with state["esp32_lock"]:
        try:
            await ws.send_json({"type": "tts", "state": "start", "session_id": sid})
            await ws.send_json({"type": "llm", "emotion": state.get("current_emotion", "happy"), "text": state.get("oled_face", "😊"), "session_id": sid})
            await ws.send_json({
                "type": "tts",
                "state": "sentence_start",
                "text": clean_reply,
                "session_id": sid,
            })

            for idx, frame in enumerate(opus_frames):
                await ws.send_bytes(pack_audio_frame(frame, ver))
                if idx >= 3:
                    await asyncio.sleep(0.058)

            await ws.send_json({"type": "tts", "state": "stop", "session_id": sid})
            return True
        except Exception as e:
            print(f"[ESP32] Lỗi khi đẩy âm thanh/màn hình: {e}", file=sys.stderr)
            state["esp32_ws"] = None
            return False

async def _generate_with_retry(client, primary_model: str, contents: list, config):
    env_fallbacks = [m.strip() for m in os.getenv("FALLBACK_MODELS", "").split(",") if m.strip()]
    candidates = list(dict.fromkeys([primary_model] + env_fallbacks))
    discovered = False
    last_err = None

    idx = 0
    while idx < len(candidates):
        current_model = candidates[idx]
        for attempt in range(3):
            try:
                return await client.aio.models.generate_content(
                    model=current_model, contents=contents, config=config
                )
            except Exception as e:
                last_err = e
                err_str = str(e)
                is_transient = any(k in err_str for k in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "overloaded"))
                is_not_found = ("404" in err_str or "NOT_FOUND" in err_str)
                if is_transient and attempt < 2:
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue
                if is_transient or is_not_found:
                    break
                raise
        idx += 1
        if idx >= len(candidates) and not discovered:
            discovered = True
            try:
                for m in client.models.list():
                    m_name = m.name.replace("models/", "")
                    if "gemini" in m_name and not any(x in m_name for x in ("embedding", "imagen", "veo", "tts", "aqa", "robotics")):
                        if m_name not in candidates:
                            candidates.append(m_name)
            except Exception:
                pass
    raise last_err

async def run_gemini_pipeline(parts: list[types.Part], model: str = DEFAULT_MODEL) -> tuple[str, list]:
    contents = [types.Content(role="user", parts=parts)]
    config = types.GenerateContentConfig(
        system_instruction=(
            "Bạn là trợ lý giọng nói tiếng Việt chạy trên mạch ESP32-S3. "
            "Khi người dùng hỏi thông tin thời sự, thời tiết, kiến thức trên mạng, hãy gọi tool search_internet. "
            "Khi người dùng muốn nghe nhạc hoặc mở bài hát trên YouTube, hãy gọi tool play_youtube_music. "
            "Khi người dùng muốn tắt nhạc, hãy gọi tool stop_music. "
            "Trả lời thật ngắn gọn trong 1-3 câu tiếng Việt tự nhiên (không dùng ký tự markdown) để loa đọc dễ nghe."
        ),
        temperature=0.2,
        tools=state["gemini_tools"],
    )

    trace = []
    client = state["gemini"]
    response = await _generate_with_retry(client, model, contents, config)

    turns = 0
    while response.function_calls and turns < 5:
        turns += 1
        contents.append(response.candidates[0].content)
        tool_parts = []

        for fc in response.function_calls:
            t_name = fc.name
            t_args = dict(fc.args) if fc.args else {}
            async with state["lock"]:
                mcp_res = await state["session"].call_tool(t_name, t_args)

            raw_text = "\n".join(c.text for c in mcp_res.content if hasattr(c, "text"))
            try:
                parsed = json.loads(raw_text)
                payload = parsed if isinstance(parsed, dict) else {"result": parsed}
            except Exception:
                payload = {"result": raw_text}

            trace.append({"tool": t_name, "args": t_args, "result": payload, "isError": mcp_res.isError})
            tool_parts.append(types.Part.from_function_response(name=t_name, response=payload))

        contents.append(types.Content(role="user", parts=tool_parts))
        response = await _generate_with_retry(client, model, contents, config)

    reply_text = response.text or "Tôi đã xử lý xong yêu cầu của bạn."
    return reply_text, trace

async def start_pending_music_if_any():
    pending = state.get("pending_music")
    if pending:
        state["pending_music"] = None
        await stop_music_stream()
        state["music_task"] = asyncio.create_task(
            _music_stream_worker(pending["title"], pending["url"])
        )

async def process_esp32_voice_turn(opus_frames: list[bytes], proto_ver: int):
    ws: WebSocket | None = state["esp32_ws"]
    sid = state["esp32_session_id"]

    wav_bytes = opus_frames_to_wav(opus_frames, proto_ver)
    if len(wav_bytes) < 4000:
        return

    duration_sec = round((len(wav_bytes) - 44) / (IN_SAMPLE_RATE * 2), 2)
    print(f"[ESP32 MIC] Đang gửi {duration_sec}s giọng nói tới Gemini...", file=sys.stderr)

    state["oled_face"] = "🤔"
    state["oled_text"] = "Đang xử lý giọng nói..."
    if ws is not None:
        try:
            await ws.send_json({"type": "stt", "text": "Đang xử lý giọng nói...", "session_id": sid})
        except Exception:
            pass

    try:
        audio_part = types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav")
        prompt_part = types.Part.from_text(text="Nghe lệnh thoại tiếng Việt trong file âm thanh này và phản hồi.")
        reply_text, trace = await run_gemini_pipeline([audio_part, prompt_part], DEFAULT_MODEL)

        log_event("user", f"🎤 [Giọng nói từ ESP32-S3 - {duration_sec}s]")
        log_event("bot", reply_text, trace)

        mp3_bytes = await synthesize_tts_mp3(reply_text)
        await push_answer_to_esp32(reply_text, mp3_bytes)
        await start_pending_music_if_any()
    except Exception as e:
        err_msg = f"Lỗi xử lý giọng nói: {e}"
        print(f"[ESP32 MIC] {err_msg}", file=sys.stderr)
        state["oled_face"] = "😵"
        state["oled_text"] = err_msg
        log_event("bot", err_msg)

@asynccontextmanager
async def lifespan(app: FastAPI):
    state["gemini"] = genai.Client(api_key=GEMINI_API_KEY)
    stack = AsyncExitStack()
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[MCP_SCRIPT],
        env=os.environ.copy(),
    )
    read_stream, write_stream = await stack.enter_async_context(stdio_client(server_params))
    session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
    await session.initialize()

    mcp_tools = await session.list_tools()
    declarations, tools_meta = [], []
    for t in mcp_tools.tools:
        tools_meta.append({
            "name": t.name,
            "description": t.description or "",
            "inputSchema": t.inputSchema,
        })
        declarations.append(
            types.FunctionDeclaration(
                name=t.name,
                description=t.description or "",
                parameters_json_schema=t.inputSchema,
            )
        )

    state["session"] = session
    state["tools_meta"] = tools_meta
    state["gemini_tools"] = [types.Tool(function_declarations=declarations)] if declarations else None
    print(f"[READY] Đã nạp {len(tools_meta)} MCP tools | Model: {DEFAULT_MODEL}", file=sys.stderr)
    try:
        yield
    finally:
        await stop_music_stream()
        await stack.aclose()

app = FastAPI(title="Gemini + Internet + YouTube + ESP32-S3", lifespan=lifespan)

def load_ota_meta() -> dict:
    if OTA_META_FILE.exists():
        try:
            return json.loads(OTA_META_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"version": "2.6.0", "filename": "", "enabled": False, "updated_at": ""}

def save_ota_meta(meta: dict):
    OTA_META_FILE.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

@app.api_route("/xiaozhi/ota/", methods=["GET", "POST"])
@app.api_route("/xiaozhi/ota", methods=["GET", "POST"])
async def xiaozhi_ota(request: Request):
    host = request.headers.get("host", "192.168.1.186:8000")
    meta = load_ota_meta()
    fw_file = OTA_DIR / meta.get("filename", "")
    has_fw = bool(meta.get("enabled") and meta.get("filename") and fw_file.is_file())
    return {
        "websocket": {
            "url": f"ws://{host}/ws/xiaozhi",
            "token": "local-aqp-token",
        },
        "server_time": {
            "timestamp": int(time.time() * 1000),
            "timezone_offset": 420,
        },
        "firmware": {
            "version": meta["version"] if has_fw else "1.0.0",
            "url": f"http://{host}/firmware/{meta['filename']}" if has_fw else "",
        },
    }

@app.get("/firmware/{filename}")
async def serve_firmware_bin(filename: str):
    safe_name = os.path.basename(filename)
    file_path = OTA_DIR / safe_name
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy file firmware .bin")
    return FileResponse(path=str(file_path), media_type="application/octet-stream", filename=safe_name)

@app.get("/api/ota/info")
async def get_ota_info():
    meta = load_ota_meta()
    fw_file = OTA_DIR / meta.get("filename", "")
    size_kb = round(fw_file.stat().st_size / 1024, 1) if (meta.get("filename") and fw_file.is_file()) else 0
    local_exists = LOCAL_BUILD_BIN.is_file()
    local_size_kb = round(LOCAL_BUILD_BIN.stat().st_size / 1024, 1) if local_exists else 0
    return {
        **meta,
        "size_kb": size_kb,
        "local_build_exists": local_exists,
        "local_build_size_kb": local_size_kb,
        "esp32_connected": state["esp32_ws"] is not None,
    }

@app.post("/api/ota/upload")
async def upload_ota_firmware(version: str = Form(...), file: UploadFile = File(...)):
    ver = version.strip()
    if not ver or not file.filename.endswith(".bin"):
        raise HTTPException(status_code=400, detail="Cần nhập phiên bản và chọn đúng file .bin")
    safe_name = f"xiaozhi_{ver.replace('.', '_')}.bin"
    dest = OTA_DIR / safe_name
    content = await file.read()
    dest.write_bytes(content)
    meta = {"version": ver, "filename": safe_name, "enabled": True, "updated_at": time.strftime("%H:%M:%S %d/%m/%Y")}
    save_ota_meta(meta)
    return {"ok": True, "meta": meta, "size_kb": round(len(content) / 1024, 1)}

@app.post("/api/ota/pull_local")
async def pull_local_build(version: str = Form(...)):
    ver = version.strip()
    if not ver or not LOCAL_BUILD_BIN.is_file():
        raise HTTPException(status_code=400, detail="Chưa có build/xiaozhi.bin hoặc thiếu phiên bản.")
    safe_name = f"xiaozhi_{ver.replace('.', '_')}.bin"
    dest = OTA_DIR / safe_name
    shutil.copy2(LOCAL_BUILD_BIN, dest)
    meta = {"version": ver, "filename": safe_name, "enabled": True, "updated_at": time.strftime("%H:%M:%S %d/%m/%Y")}
    save_ota_meta(meta)
    return {"ok": True, "meta": meta, "size_kb": round(dest.stat().st_size / 1024, 1)}

@app.post("/api/ota/trigger")
async def trigger_esp32_ota(request: Request):
    ws: WebSocket | None = state["esp32_ws"]
    if ws is None:
        raise HTTPException(status_code=400, detail="ESP32-S3 chưa kết nối WebSocket.")
    meta = load_ota_meta()
    if not meta.get("enabled") or not meta.get("filename"):
        raise HTTPException(status_code=400, detail="Chưa nạp file .bin lên server.")
    host = request.headers.get("host", "192.168.1.186:8000")
    fw_url = f"http://{host}/firmware/{meta['filename']}"
    await ws.send_json({
        "type": "mcp",
        "session_id": state["esp32_session_id"],
        "payload": {
            "jsonrpc": "2.0",
            "id": int(time.time()),
            "method": "tools/call",
            "params": {"name": "self.upgrade_firmware", "arguments": {"url": fw_url}},
        },
    })
    return {"ok": True, "url": fw_url}

EMOTION_ICONS = {
    "neutral": "😐", "happy": "😊", "laughing": "😆", "funny": "😂",
    "sad": "😢", "angry": "😠", "crying": "😭", "loving": "😍",
    "embarrassed": "😳", "surprised": "😲", "shocked": "😱", "thinking": "🤔",
    "winking": "😉", "cool": "😎", "relaxed": "😌", "delicious": "🤤",
    "kissy": "😘", "confident": "😏", "sleepy": "😴", "silly": "😜", "confused": "🙄",
}

class FaceRequest(BaseModel):
    emotion: str = "cool"
    text: str = ""

@app.post("/api/esp32/face")
async def set_esp32_face(req: FaceRequest):
    emo = req.emotion.strip().lower()
    if emo not in EMOTION_ICONS:
        emo = "neutral"
    icon = EMOTION_ICONS[emo]
    state["current_emotion"] = emo
    state["oled_face"] = icon
    if req.text:
        state["oled_text"] = req.text

    ws: WebSocket | None = state["esp32_ws"]
    if ws is not None:
        await ws.send_json({
            "type": "llm",
            "emotion": emo,
            "text": icon,
            "session_id": state["esp32_session_id"],
        })
        if req.text:
            await ws.send_json({
                "type": "tts",
                "state": "sentence_start",
                "text": req.text,
                "session_id": state["esp32_session_id"],
            })
    return {"ok": True, "emotion": emo, "icon": icon}

class MusicRequest(BaseModel):
    query: str = ""

@app.post("/api/music/play")
async def api_music_play(req: MusicRequest):
    if state["esp32_ws"] is None:
        return {"ok": False, "detail": "Mạch ESP32-S3 chưa kết nối WebSocket."}
    try:
        title, stream_url = await resolve_youtube_audio(req.query)
        state["pending_music"] = {"title": title, "url": stream_url}
        print(f"[YOUTUBE] Sẵn sàng phát: {title}", file=sys.stderr)
        return {"ok": True, "title": title}
    except Exception as e:
        return {"ok": False, "detail": str(e)}

@app.post("/api/music/stop")
async def api_music_stop():
    state["pending_music"] = None
    await stop_music_stream()
    state["oled_face"] = "😐"
    state["oled_text"] = "Đã dừng phát nhạc."
    return {"ok": True}

@app.websocket("/ws/xiaozhi")
async def xiaozhi_websocket(ws: WebSocket):
    await ws.accept()
    state["esp32_ws"] = ws
    mic_buffer: list[bytes] = []
    is_listening = False
    print("[ESP32] Mạch ESP32-S3 đã kết nối WebSocket!", file=sys.stderr)

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if "bytes" in msg and msg["bytes"]:
                if is_listening:
                    mic_buffer.append(msg["bytes"])
                    if len(mic_buffer) >= 200:
                        frames_copy = list(mic_buffer)
                        mic_buffer.clear()
                        is_listening = False
                        asyncio.create_task(process_esp32_voice_turn(frames_copy, state["esp32_proto_ver"]))
                continue

            if "text" in msg and msg["text"]:
                try:
                    data = json.loads(msg["text"])
                except Exception:
                    continue

                msg_type = data.get("type")
                if msg_type == "hello":
                    ver = int(data.get("version", 1))
                    state["esp32_proto_ver"] = ver
                    await ws.send_json({
                        "type": "hello",
                        "transport": "websocket",
                        "version": ver,
                        "session_id": state["esp32_session_id"],
                        "audio_params": {
                            "format": "opus",
                            "sample_rate": OUT_SAMPLE_RATE,
                            "channels": 1,
                            "frame_duration": FRAME_DURATION_MS,
                        },
                    })
                elif msg_type == "listen":
                    l_state = data.get("state")
                    if l_state == "start":
                        await stop_music_stream()
                        mic_buffer.clear()
                        is_listening = True
                        state["oled_face"] = "👂"
                        state["oled_text"] = "Đang lắng nghe từ ESP32..."
                    elif l_state == "stop":
                        is_listening = False
                        frames_copy = list(mic_buffer)
                        mic_buffer.clear()
                        if frames_copy:
                            asyncio.create_task(process_esp32_voice_turn(frames_copy, state["esp32_proto_ver"]))
                elif msg_type == "abort":
                    is_listening = False
                    mic_buffer.clear()
                    await stop_music_stream()
    except WebSocketDisconnect:
        pass
    finally:
        await stop_music_stream()
        if state["esp32_ws"] is ws:
            state["esp32_ws"] = None

class ChatRequest(BaseModel):
    message: str
    model: str = DEFAULT_MODEL

@app.get("/api/tools")
async def get_tools():
    return {
        "tools": state["tools_meta"],
        "default_model": DEFAULT_MODEL,
        "esp32_connected": state["esp32_ws"] is not None,
    }

@app.get("/api/status")
async def get_hw_status():
    return {
        "esp32_connected": state["esp32_ws"] is not None,
        "oled_face": state["oled_face"],
        "oled_text": state["oled_text"],
        "music_title": state["music_title"],
        "events": state["events"],
    }

@app.post("/api/chat")
async def chat_with_gemini(req: ChatRequest):
    if not GEMINI_API_KEY or "PASTE_" in GEMINI_API_KEY:
        raise HTTPException(status_code=400, detail="Thiếu GEMINI_API_KEY trong file .env")

    await stop_music_stream()
    state["oled_face"] = "🤔"
    state["oled_text"] = "Đang suy nghĩ..."
    log_event("user", req.message)

    try:
        reply_text, trace = await run_gemini_pipeline([types.Part.from_text(text=req.message)], req.model)
        mp3_bytes = await synthesize_tts_mp3(reply_text)

        sent_to_esp32 = False
        if state["esp32_ws"] is not None:
            sent_to_esp32 = await push_answer_to_esp32(reply_text, mp3_bytes)
            await start_pending_music_if_any()
        else:
            if not state.get("oled_face"):
                state["oled_face"] = "😊"
            state["oled_text"] = reply_text

        log_event("bot", reply_text, trace)
        audio_b64 = base64.b64encode(mp3_bytes).decode("ascii") if mp3_bytes else ""
        return {
            "reply": reply_text,
            "trace": trace,
            "audio_b64": audio_b64,
            "sent_to_esp32": sent_to_esp32,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

HTML_UI = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<title>Gemini + Internet + YouTube + ESP32-S3</title>
<style>
  * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: #0f172a; color: #e2e8f0; display: flex; height: 100vh; }
  .sidebar { width: 320px; background: #1e293b; border-right: 1px solid #334155; padding: 16px; overflow-y: auto; }
  .main { flex: 1; display: flex; flex-direction: column; }
  h3 { margin-top: 0; color: #38bdf8; }
  .oled-box { background: #000; border: 3px solid #334155; border-radius: 10px; padding: 14px; margin-bottom: 14px; min-height: 120px; color: #38bdf8; font-family: monospace; display: flex; flex-direction: column; justify-content: space-between; }
  .oled-face { font-size: 28px; text-align: center; }
  .oled-text { font-size: 13px; color: #e0f2fe; text-align: center; margin-top: 8px; }
  .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }
  .badge.on { background: #065f46; color: #6ee7b7; }
  .badge.off { background: #475569; color: #cbd5e1; }
  .topbar { padding: 12px 20px; background: #1e293b; border-bottom: 1px solid #334155; display: flex; align-items: center; gap: 10px; }
  select, input[type=text] { background: #0f172a; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px; padding: 8px 12px; }
  .chat-box { flex: 1; padding: 20px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; }
  .msg { max-width: 80%; padding: 12px 16px; border-radius: 10px; line-height: 1.5; white-space: pre-wrap; }
  .user { align-self: flex-end; background: #2563eb; color: #fff; }
  .bot { align-self: flex-start; background: #1e293b; border: 1px solid #334155; }
  .trace { margin-top: 8px; background: #020617; border-left: 3px solid #f59e0b; padding: 8px 10px; font-family: monospace; font-size: 12px; border-radius: 4px; color: #fde68a; }
  .input-bar { padding: 14px 20px; background: #1e293b; border-top: 1px solid #334155; display: flex; gap: 10px; }
  .input-bar input { flex: 1; font-size: 15px; }
  .btn { background: #10b981; color: #022c22; font-weight: 700; border: none; border-radius: 8px; padding: 10px 18px; cursor: pointer; }
  .btn-stop { background: #ef4444; color: #fff; font-weight: 700; border: none; border-radius: 6px; padding: 6px 12px; cursor: pointer; font-size: 13px; }
</style>
</head>
<body>
  <div class="sidebar">
    <h3>Màn hình hiển thị (OLED Preview)</h3>
    <div class="oled-box">
      <div class="oled-face" id="oled-face">😐</div>
      <div class="oled-text" id="oled-text">Sẵn sàng nhận câu hỏi...</div>
    </div>
    <div style="display:flex; flex-wrap:wrap; gap:6px; margin-bottom:14px;">
      <button onclick="setFace('cool')" style="background:#334155;color:#fff;border:none;border-radius:6px;padding:6px 8px;cursor:pointer;">😎 Ngầu</button>
      <button onclick="setFace('winking')" style="background:#334155;color:#fff;border:none;border-radius:6px;padding:6px 8px;cursor:pointer;">😉 Nháy mắt</button>
      <button onclick="setFace('loving')" style="background:#334155;color:#fff;border:none;border-radius:6px;padding:6px 8px;cursor:pointer;">😍 Yêu thích</button>
      <button onclick="setFace('sleepy')" style="background:#334155;color:#fff;border:none;border-radius:6px;padding:6px 8px;cursor:pointer;">😴 Buồn ngủ</button>
      <button onclick="setFace('surprised')" style="background:#334155;color:#fff;border:none;border-radius:6px;padding:6px 8px;cursor:pointer;">😲 Ngạc nhiên</button>
      <button onclick="setFace('angry')" style="background:#334155;color:#fff;border:none;border-radius:6px;padding:6px 8px;cursor:pointer;">😠 Giận</button>
      <button onclick="setFace('crying')" style="background:#334155;color:#fff;border:none;border-radius:6px;padding:6px 8px;cursor:pointer;">😭 Khóc</button>
      <button onclick="setFace('silly')" style="background:#334155;color:#fff;border:none;border-radius:6px;padding:6px 8px;cursor:pointer;">😜 Lêu lêu</button>
    </div>
    <div style="display:flex; flex-direction:column; gap:10px;">
      <div>ESP32-S3: <span id="esp-badge" class="badge off">Chưa kết nối</span></div>
      <label style="font-size:13px; cursor:pointer;">
        <input type="checkbox" id="pc-speaker"> Phát thêm giọng nói ra loa PC
      </label>
      <button class="btn-stop" id="stop-music-btn" style="display:none;" onclick="stopMusic()">⏹ Dừng phát nhạc YouTube</button>
    </div>
  </div>
  <div class="main">
    <div class="topbar">
      <strong>ESP32-S3 Assistant (Internet + YouTube)</strong>
      <a href="/ota" style="margin-left:auto; background:#2563eb; color:#fff; text-decoration:none; padding:6px 12px; border-radius:6px; font-size:13px; font-weight:600;">Nạp OTA</a>
      <label style="font-size:13px;">Model:
        <select id="model-select">
          <option value="gemini-3.5-flash-lite">gemini-3.5-flash-lite</option>
        </select>
      </label>
    </div>
    <div class="chat-box" id="chat-box"></div>
    <div class="input-bar">
      <input type="text" id="msg-input" placeholder="Ví dụ: Thời tiết Thủ Đức hôm nay? hoặc Mở nhạc Sơn Tùng trên YouTube..." onkeydown="if(event.key==='Enter') sendMsg()">
      <button class="btn" onclick="sendMsg()">Gửi</button>
    </div>
  </div>
  <audio id="tts-audio" style="display:none"></audio>
<script>
let renderedCount = 0;

function updateEspBadge(connected) {
  const b = document.getElementById('esp-badge');
  b.className = 'badge ' + (connected ? 'on' : 'off');
  b.textContent = connected ? 'Đã kết nối (/ws/xiaozhi)' : 'Chưa kết nối';
}

function renderEvents(events) {
  if (!events || events.length === renderedCount) return;
  const box = document.getElementById('chat-box');
  box.innerHTML = '';
  events.forEach(ev => {
    const div = document.createElement('div');
    div.className = 'msg ' + ev.role;
    div.textContent = ev.text;
    if (ev.trace && ev.trace.length) {
      ev.trace.forEach(tr => {
        const tDiv = document.createElement('div');
        tDiv.className = 'trace';
        tDiv.textContent = `[TOOL] ${tr.tool}(${JSON.stringify(tr.args)})`;
        div.appendChild(tDiv);
      });
    }
    box.appendChild(div);
  });
  renderedCount = events.length;
  box.scrollTop = box.scrollHeight;
}

setInterval(async () => {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    updateEspBadge(d.esp32_connected);
    document.getElementById('oled-face').textContent = d.oled_face;
    document.getElementById('oled-text').textContent = d.oled_text;
    document.getElementById('stop-music-btn').style.display = d.music_title ? 'block' : 'none';
    renderEvents(d.events);
  } catch {}
}, 1000);

async function setFace(emotion) {
  await fetch('/api/esp32/face', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({emotion}) });
}

async function stopMusic() {
  await fetch('/api/music/stop', { method: 'POST' });
}

async function sendMsg() {
  const inp = document.getElementById('msg-input');
  const text = inp.value.trim();
  if (!text) return;
  inp.value = '';
  const model = document.getElementById('model-select').value;
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message: text, model})
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Lỗi server');
    if (data.audio_b64 && document.getElementById('pc-speaker').checked) {
      const audio = document.getElementById('tts-audio');
      audio.src = 'data:audio/mp3;base64,' + data.audio_b64;
      audio.play().catch(() => {});
    }
  } catch (err) {
    alert('Lỗi: ' + err.message);
  }
}
</script>
</body>
</html>
"""

OTA_HTML = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<title>ESP32-S3 Local OTA</title>
<style>
  * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: #0f172a; color: #e2e8f0; display: flex; justify-content: center; padding: 32px 16px; }
  .card { width: 100%; max-width: 640px; background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 24px; }
  h2 { margin-top: 0; color: #38bdf8; display: flex; justify-content: space-between; align-items: center; }
  a.back { font-size: 13px; color: #94a3b8; text-decoration: none; border: 1px solid #475569; padding: 5px 10px; border-radius: 6px; }
  .box { background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 16px; margin-bottom: 16px; }
  label { display: block; font-size: 13px; color: #cbd5e1; margin-bottom: 6px; font-weight: 600; }
  input[type=text], input[type=file] { width: 100%; background: #1e293b; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px; padding: 10px; margin-bottom: 12px; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; }
  button { border: none; border-radius: 8px; padding: 10px 16px; font-weight: 700; cursor: pointer; font-size: 14px; }
  .btn-primary { background: #10b981; color: #022c22; }
  .btn-blue { background: #2563eb; color: #fff; }
  .btn-warn { background: #f59e0b; color: #1c1917; }
  .status { font-family: monospace; font-size: 13px; color: #a7f3d0; white-space: pre-wrap; margin-top: 10px; }
</style>
</head>
<body>
<div class="card">
  <h2>Quản lý nạp OTA ESP32-S3 <a class="back" href="/">← Trang chính</a></h2>
  <div class="box">
    <div style="font-size:13px; color:#94a3b8;" id="cur-fw">Đang tải...</div>
  </div>
  <div class="box">
    <label>1. Số phiên bản mới (vd: 2.6.2):</label>
    <input type="text" id="fw-ver" value="2.6.2">
    <label>2. Chọn file .bin hoặc lấy từ WSL:</label>
    <input type="file" id="fw-file" accept=".bin">
    <div class="row">
      <button class="btn-primary" onclick="uploadBin()">Tải .bin lên</button>
      <button class="btn-blue" id="btn-local" onclick="pullLocal()">Lấy build/xiaozhi.bin từ WSL</button>
    </div>
  </div>
  <div class="box">
    <button class="btn-warn" onclick="triggerOta()">Kích hoạt nạp OTA ngay</button>
    <div class="status" id="log-out"></div>
  </div>
</div>
<script>
async function refreshInfo() {
  const r = await fetch("/api/ota/info");
  const d = await r.json();
  document.getElementById("cur-fw").innerHTML = d.enabled
    ? `Bản đang phát: <b>v${d.version}</b> (${d.filename} - ${d.size_kb} KB)`
    : "Chưa phát hành bản OTA nào.";
  document.getElementById("btn-local").disabled = !d.local_build_exists;
}
async function uploadBin() {
  const f = document.getElementById("fw-file").files[0];
  if (!f) return alert("Chọn file .bin trước.");
  const fd = new FormData();
  fd.append("version", document.getElementById("fw-ver").value.trim());
  fd.append("file", f);
  const r = await fetch("/api/ota/upload", { method: "POST", body: fd });
  const d = await r.json();
  document.getElementById("log-out").textContent = r.ok ? `Đã nạp v${d.meta.version}` : d.detail;
  refreshInfo();
}
async function pullLocal() {
  const fd = new FormData();
  fd.append("version", document.getElementById("fw-ver").value.trim());
  const r = await fetch("/api/ota/pull_local", { method: "POST", body: fd });
  const d = await r.json();
  document.getElementById("log-out").textContent = r.ok ? `Đã lấy build/xiaozhi.bin v${d.meta.version}` : d.detail;
  refreshInfo();
}
async function triggerOta() {
  const r = await fetch("/api/ota/trigger", { method: "POST" });
  const d = await r.json();
  document.getElementById("log-out").textContent = r.ok ? `Đã gửi lệnh OTA (${d.url})` : d.detail;
}
refreshInfo();
</script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_UI

@app.get("/ota", response_class=HTMLResponse)
async def ota_page():
    return OTA_HTML

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("gemini_mcp_ui:app", host="0.0.0.0", port=8000, reload=False)
