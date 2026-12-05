#!/usr/bin/env python3
"""One-cell setup for the Kaggle GPU API service.

Run this file in a Kaggle notebook cell (GPU T4 x2 + Internet on):
    !curl -sL https://raw.githubusercontent.com/wvvvv520-bot/kaggle-gpu-api/main/setup_gpu_service.py -o setup_gpu_service.py
    !curl -sL https://raw.githubusercontent.com/wvvvv520-bot/kaggle-gpu-api/main/gpu_api.py -o gpu_api.py
    !python3 setup_gpu_service.py

What it does:
  1. Generates a random API token (saved to /kaggle/working/gpu_token.txt).
  2. Starts gpu_api.py on port 8000 in the background.
  3. Downloads cloudflared (if missing) and opens a tunnel to port 8000.
  4. Prints GPU_API_TOKEN=... and TUNNEL_URL=https://....trycloudflare.com
  5. Keeps the cell alive (heartbeat) so the session does not idle out.

The token + tunnel URL are the two things the caller needs. Both change
every session; the daily job re-runs this file and reports the new pair.
The service and tunnel are started detached (start_new_session=True), so
interrupting this cell does NOT kill them; they keep running until the
session ends. (Lesson from the 2026-12-06 manual test: without detaching,
the service died the moment the setup cell was interrupted.)
"""
import os
import re
import secrets
import subprocess
import sys
import time
import urllib.request

WORK = "/kaggle/working"
os.chdir(WORK)

TOKEN_FILE = os.path.join(WORK, "gpu_token.txt")
CLOUDFLARED = os.path.join(WORK, "cloudflared")
SERVICE_LOG = os.path.join(WORK, "service.log")
TUNNEL_LOG = os.path.join(WORK, "tunnel.log")

token = secrets.token_urlsafe(24)
with open(TOKEN_FILE, "w") as f:
    f.write(token)
print("GPU_API_TOKEN=" + token, flush=True)

# 1. Start the API service (detached: survives if this cell is interrupted).
env = dict(os.environ, GPU_API_TOKEN=token, GPU_API_PORT="8000")
svc_log = open(SERVICE_LOG, "wb")
subprocess.Popen([sys.executable, "gpu_api.py"], env=env,
                 stdout=svc_log, stderr=subprocess.STDOUT,
                 start_new_session=True)
for _ in range(30):
    time.sleep(1)
    try:
        with urllib.request.urlopen("http://localhost:8000/", timeout=5) as r:
            print("SERVICE_UP:", r.read().decode()[:300], flush=True)
            break
    except Exception:
        continue
else:
    print("SERVICE_FAILED_TO_START", flush=True)
    print(open(SERVICE_LOG).read()[-2000], flush=True)
    sys.exit(1)

# 2. cloudflared tunnel.
if not os.path.exists(CLOUDFLARED):
    print("Downloading cloudflared...", flush=True)
    url = ("https://github.com/cloudflare/cloudflared/releases/latest/"
           "download/cloudflared-linux-amd64")
    urllib.request.urlretrieve(url, CLOUDFLARED)
    os.chmod(CLOUDFLARED, 0o755)
tun_log = open(TUNNEL_LOG, "wb")
subprocess.Popen([CLOUDFLARED, "tunnel", "--url", "http://localhost:8000"],
                 stdout=tun_log, stderr=subprocess.STDOUT,
                 start_new_session=True)
tunnel_url = None
for _ in range(120):
    time.sleep(1)
    try:
        txt = open(TUNNEL_LOG).read()
    except Exception:
        txt = ""
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", txt)
    if m:
        tunnel_url = m.group(0)
        break
if tunnel_url:
    print("TUNNEL_URL=" + tunnel_url, flush=True)
else:
    print("TUNNEL_FAILED", flush=True)
    print(open(TUNNEL_LOG).read()[-2000], flush=True)
    sys.exit(1)

print("READY. Service is up. Cell will now idle-keepalive.", flush=True)
while True:
    time.sleep(600)
    print("heartbeat: service still up", flush=True)
