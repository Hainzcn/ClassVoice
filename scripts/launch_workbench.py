"""单端口启动预构建工作台；工作目录、模型缓存不依赖电脑盘符。"""
from __future__ import annotations
import argparse
import os
import socket
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    if sys.version_info < (3, 10):
        raise SystemExit("需要 Python >= 3.10。请先激活正确的 conda 环境。")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1",
                    help="监听地址；容器内使用 0.0.0.0，本机默认仅环回")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)
    os.environ["CSR_PROJECT_ROOT"] = str(ROOT)
    os.environ["MODELSCOPE_CACHE"] = str(ROOT / "models" / "modelscope")
    sys.path.insert(0, str(ROOT))
    if not (ROOT / "frontend/dist/index.html").exists():
        raise SystemExit("缺少预构建前端，请在 frontend 执行 npm ci 和 npm run build。")
    port = args.port
    for candidate in range(args.port, args.port + 20):
        with socket.socket() as sock:
            try: sock.bind(("127.0.0.1", candidate)); port = candidate; break
            except OSError: continue
    else: raise SystemExit("本地端口均被占用，请使用 --port 指定其他端口。")
    address = f"http://127.0.0.1:{port}"
    print(f"正在启动课声工作台，请等待服务就绪。\n地址 {address}\n监听 {args.host}:{port}\n项目目录 {ROOT}", flush=True)
    import uvicorn
    server = uvicorn.Server(uvicorn.Config("src.app.api:app", host=args.host, port=port))
    stopped = threading.Event()

    def open_when_ready():
        # 首次导入依赖可能较慢；端口真正开始监听后才打开页面。
        while not server.started:
            if stopped.wait(0.2):
                return
        webbrowser.open(address)

    if not args.no_browser:
        threading.Thread(target=open_when_ready, daemon=True).start()
    try:
        server.run()
    finally:
        stopped.set()


if __name__ == "__main__": main()
