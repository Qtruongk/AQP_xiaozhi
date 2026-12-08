import json
import logging
import urllib.request
from mcp.server.fastmcp import FastMCP

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("AQP_MCP_Server")

mcp = FastMCP("AQP_Internet_YouTube_Server")
LOCAL_API = "http://127.0.0.1:8000"

def _post_local(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{LOCAL_API}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))

@mcp.tool()
def search_internet(query: str) -> str:
    """Tìm kiếm thông tin thời gian thực trên Internet (thời tiết, tin tức, giá cả, kiến thức mới).
    - query: từ khóa tìm kiếm bằng tiếng Việt hoặc tiếng Anh.
    """
    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, region="vn-vi", max_results=4))
        if not results:
            return "Không tìm thấy kết quả phù hợp trên Internet."
        lines = []
        for r in results:
            title = r.get("title", "")
            body = r.get("body", "")
            lines.append(f"- {title}: {body}")
        return "\n".join(lines)
    except Exception as e:
        return f"Lỗi khi tìm kiếm Internet: {e}"

@mcp.tool()
def play_youtube_music(query: str) -> str:
    """Tìm và phát nhạc từ YouTube trực tiếp ra loa của mạch ESP32-S3.
    - query: tên bài hát, tên ca sĩ hoặc thể loại nhạc cần mở.
    """
    try:
        res = _post_local("/api/music/play", {"query": query})
        if res.get("ok"):
            return f"Đã tìm thấy bài '{res.get('title')}' trên YouTube và chuẩn bị phát ra loa."
        return f"Không phát được nhạc: {res.get('detail', 'Lỗi không xác định')}"
    except Exception as e:
        return f"Lỗi gọi trình phát YouTube: {e}"

@mcp.tool()
def stop_music() -> str:
    """Dừng phát nhạc YouTube đang chạy trên loa ESP32-S3."""
    try:
        _post_local("/api/music/stop", {})
        return "Đã dừng phát nhạc."
    except Exception as e:
        return f"Lỗi khi dừng nhạc: {e}"

@mcp.tool()
def set_oled_emotion(emotion: str, text: str = "") -> str:
    """Đổi biểu cảm khuôn mặt hiển thị trên màn hình OLED của mạch ESP32-S3.
    - emotion: chọn 1 trong các giá trị: neutral, happy, laughing, funny, sad, angry, crying, loving, embarrassed, surprised, shocked, thinking, winking, cool, relaxed, delicious, kissy, confident, sleepy, silly, confused.
    - text: dòng chữ ngắn hiển thị kèm trên màn hình (tùy chọn).
    """
    try:
        res = _post_local("/api/esp32/face", {"emotion": emotion.strip().lower(), "text": text})
        if res.get("ok"):
            return f"Đã đổi khuôn mặt trên màn hình sang trạng thái {emotion}."
        return f"Không đổi được khuôn mặt: {res.get('detail', 'Lỗi kết nối')}"
    except Exception as e:
        return f"Lỗi gọi màn hình OLED: {e}"

if __name__ == "__main__":
    mcp.run(transport="stdio")
