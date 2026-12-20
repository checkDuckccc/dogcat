import base64
import io
import json
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

from src.predict import load_artifacts, predict_image


def _get_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / "outputs").is_dir():
            return exe_dir
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass and (Path(meipass) / "outputs").is_dir():
            return Path(meipass)
        return exe_dir
    return Path(__file__).resolve().parent


def _get_web_dir() -> Path:
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass and (Path(meipass) / "web" / "index.html").is_file():
        return Path(meipass) / "web"
    return _get_base_dir() / "web"


BASE_DIR = _get_base_dir()
WEB_DIR = _get_web_dir()
WEIGHTS_PATH = BASE_DIR / "outputs" / "best_model.keras"
LABELS_PATH = BASE_DIR / "outputs" / "labels.json"

_LOCK = threading.Lock()
_CACHE = {"model": None, "classes": None, "img_size": 224, "arch": "mobilenet_v2"}


def _load_meta() -> dict:
    if LABELS_PATH.is_file():
        with LABELS_PATH.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {"classes": ["cats", "dogs"], "img_size": 224, "arch": "mobilenet_v2"}


def _get_model():
    with _LOCK:
        if _CACHE["model"] is None:
            if not WEIGHTS_PATH.is_file():
                raise FileNotFoundError(
                    f"未找到模型文件 {WEIGHTS_PATH}，请确认 outputs 文件夹与程序在同一目录。"
                )
            meta = _load_meta()
            model, classes, img_size = load_artifacts(str(WEIGHTS_PATH), str(LABELS_PATH))
            _CACHE["model"] = model
            _CACHE["classes"] = classes
            _CACHE["img_size"] = img_size
            _CACHE["arch"] = meta.get("arch", "mobilenet_v2")
    return _CACHE["model"], _CACHE["classes"], _CACHE["img_size"], _CACHE["arch"]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, status: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/meta":
            meta = _load_meta()
            self._send_json(
                HTTPStatus.OK,
                {
                    "arch": meta.get("arch", "mobilenet_v2"),
                    "img_size": meta.get("img_size", 224),
                    "classes": meta.get("classes", ["cats", "dogs"]),
                    "ready": WEIGHTS_PATH.is_file(),
                },
            )
            return

        if self.path in ("/", "/index.html"):
            index_file = WEB_DIR / "index.html"
            if not index_file.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"未找到前端页面: {index_file}"})
                return
            data = index_file.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/api/predict":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            image_data = payload.get("image", "")
            if "," in image_data:
                image_data = image_data.split(",", 1)[1]
            img_bytes = base64.b64decode(image_data)
            with Image.open(io.BytesIO(img_bytes)) as img:
                t0 = time.perf_counter()
                model, classes, img_size, arch = _get_model()
                scores = predict_image(img, model, classes, img_size)
                elapsed_ms = int((time.perf_counter() - t0) * 1000)

            self._send_json(
                HTTPStatus.OK,
                {
                    "scores": scores,
                    "elapsed_ms": elapsed_ms,
                    "arch": arch,
                    "img_size": img_size,
                },
            )
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def main():
    host = "127.0.0.1"
    port = 7860
    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}"
    print("=" * 48)
    print("  CatDog Flow · AI 猫狗识别已启动")
    print(f"  浏览器访问: {url}")
    print("  关闭此窗口即可退出程序")
    print("=" * 48)
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在退出...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
