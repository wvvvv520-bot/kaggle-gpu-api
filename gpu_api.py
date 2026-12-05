#!/usr/bin/env python3
"""Kaggle GPU T4 x2 HTTP API service (stdlib only).

Endpoints (all under http://localhost:8000):
  GET  /            -> {"ok": true, ...} (no auth, liveness)
  GET  /gpu?token=TOKEN
                   -> nvidia-smi output + torch cuda info (token required)
  POST /run?token=TOKEN  JSON {"code": "<python>"} -> runs the code in a
                   subprocess with torch available, returns stdout/stderr.

Start with:  GPU_API_TOKEN=<secret> python3 gpu_api.py
The token is printed on startup. Bind 0.0.0.0 so cloudflared can reach it.
"""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

PORT = int(os.environ.get("GPU_API_PORT", "8000"))
TOKEN = os.environ.get("GPU_API_TOKEN", "")
HOST = "0.0.0.0"


def gpu_info():
    out = {}
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30)
        out["nvidia_smi"] = r.stdout.strip()
        out["nvidia_smi_rc"] = r.returncode
    except Exception as e:  # noqa: BLE001
        out["nvidia_smi_error"] = str(e)
    try:
        import torch
        out["torch"] = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
            "devices": [torch.cuda.get_device_name(i)
                        for i in range(torch.cuda.device_count())],
        }
    except Exception as e:  # noqa: BLE001
        out["torch_error"] = str(e)
    return out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep stdout clean
        pass

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authed(self, qs):
        if not TOKEN:
            return True
        return qs.get("token", [""])[0] == TOKEN

    def do_GET(self):  # noqa: N802
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        if u.path == "/":
            info = gpu_info()
            self._send(200, {"ok": True, "service": "kaggle-gpu-api",
                             "gpu": info})
            return
        if u.path == "/gpu":
            if not self._authed(qs):
                self._send(401, {"ok": False, "error": "bad token"})
                return
            self._send(200, {"ok": True, "gpu": gpu_info()})
            return
        self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):  # noqa: N802
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        if u.path != "/run":
            self._send(404, {"ok": False, "error": "not found"})
            return
        if not self._authed(qs):
            self._send(401, {"ok": False, "error": "bad token"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            code = payload.get("code", "")
        except Exception as e:  # noqa: BLE001
            self._send(400, {"ok": False, "error": f"bad request: {e}"})
            return
        try:
            r = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True, text=True, timeout=600)
            self._send(200, {"ok": r.returncode == 0,
                             "returncode": r.returncode,
                             "stdout": r.stdout, "stderr": r.stderr})
        except subprocess.TimeoutExpired:
            self._send(408, {"ok": False, "error": "code timed out (600s)"})
        except Exception as e:  # noqa: BLE001
            self._send(500, {"ok": False, "error": str(e)})


if __name__ == "__main__":
    if not TOKEN:
        import secrets
        TOKEN = secrets.token_urlsafe(24)
        os.environ["GPU_API_TOKEN"] = TOKEN
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"GPU API listening on {HOST}:{PORT}", flush=True)
    print(f"GPU_API_TOKEN={TOKEN}", flush=True)
    print("GPU:", json.dumps(gpu_info(), ensure_ascii=False), flush=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        while True:
            threading.Event().wait(3600)
    except KeyboardInterrupt:
        pass
