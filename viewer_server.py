"""Godot 3D 뷰어용 로컬 웹 서버 (Streamlit에 의존하지 않음)

Streamlit의 정적 파일 기능은 .wasm 등을 text/plain으로 보내 Godot 웹 빌드가 실행되지 않으므로,
올바른 MIME 타입으로 파일을 보내는 작은 서버를 따로 띄운다.
  /            → godot_web/      (Godot 웹 내보내기 결과: index.html, .wasm, .pck, .js)
  /data/...    → viewer_data/    (맵 에디터가 쓰는 terrain.json, meta.json)
"""
import mimetypes
import threading
from functools import partial
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "godot_web"
DATA_DIR = BASE_DIR / "viewer_data"
HOST, PORT = "127.0.0.1", 8765
HEALTH_PATH = "/__viewer_health"   # 이미 떠 있는 서버가 우리 뷰어 서버인지 확인하는 주소

for ext, mime in {".wasm": "application/wasm", ".pck": "application/octet-stream",
                  ".js": "application/javascript", ".json": "application/json"}.items():
    mimetypes.add_type(mime, ext)

NO_EXPORT_PAGE = """<!doctype html><meta charset="utf-8">
<body style="font-family:sans-serif;background:#1e2430;color:#dde;display:flex;align-items:center;justify-content:center;height:95vh">
<div style="max-width:520px;line-height:1.6"><h3>Godot 웹 빌드가 아직 없습니다</h3>
<p>godot_viewer 프로젝트를 Godot 4에서 열고 <b>프로젝트 → 내보내기 → Web</b>으로
<code>godot_web/index.html</code>에 내보내세요. 자세한 방법은 godot_viewer/README.md에 있습니다.</p>
<p>내보내기 전에도 Godot 에디터에서 F5로 실행하면 이 앱의 지형을 바로 볼 수 있습니다.</p></div>"""

class ViewerHandler(SimpleHTTPRequestHandler):
    def translate_path(self, path):
        rel = path.split("?", 1)[0].split("#", 1)[0].lstrip("/")
        if rel.startswith("data/"):
            root, rel = DATA_DIR, rel[len("data/"):]
        else:
            root = WEB_DIR
        target = (root / rel).resolve()
        # 폴더 밖으로 나가는 경로(../)는 막음
        if root.resolve() not in target.parents and target != root.resolve():
            return str(root / "__forbidden__")
        return str(target)

    def do_GET(self):
        if self.path.split("?")[0] == HEALTH_PATH:
            body = b"map-editor-viewer"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.split("?")[0] in ("/", "/index.html") and not (WEB_DIR / "index.html").exists():
            body = NO_EXPORT_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")          # 지형 데이터가 캐시에 묶이지 않게
        self.send_header("Access-Control-Allow-Origin", "*")    # 데스크톱 Godot 에디터에서 읽을 때 대비
        super().end_headers()

    def log_message(self, *args):
        pass  # 1초 간격 폴링 로그로 터미널이 넘치지 않게

def _already_running(host, port):
    """그 포트에서 이미 우리 뷰어 서버가 돌고 있는지 (코드 저장 후 Streamlit이 캐시를 비워 다시 시작할 때 등)"""
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://{host}:{port}{HEALTH_PATH}", timeout=1) as r:
            return r.read() == b"map-editor-viewer"
    except OSError:
        return False

def start(host=HOST, port=PORT):
    """백그라운드 스레드에서 서버 시작 → (서버, 오류 메시지).
    이미 우리 서버가 떠 있으면 (None, None), 다른 프로그램이 포트를 쓰고 있으면 오류 메시지."""
    DATA_DIR.mkdir(exist_ok=True)
    try:
        server = ThreadingHTTPServer((host, port), partial(ViewerHandler, directory=str(WEB_DIR)))
    except OSError as e:
        if _already_running(host, port):
            return None, None
        return None, f"뷰어 서버를 {host}:{port}에서 시작하지 못했습니다: {e}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, None

def write_terrain(data_bytes, version):
    """지형 파일을 먼저 쓰고, 마지막에 meta.json(버전)을 바꿔 Godot이 완성된 파일만 읽게 함"""
    DATA_DIR.mkdir(exist_ok=True)
    tmp = DATA_DIR / "terrain.json.tmp"
    tmp.write_bytes(data_bytes)
    tmp.replace(DATA_DIR / "terrain.json")
    meta_tmp = DATA_DIR / "meta.json.tmp"
    meta_tmp.write_text('{"version": "%s"}' % version, encoding="utf-8")
    meta_tmp.replace(DATA_DIR / "meta.json")
