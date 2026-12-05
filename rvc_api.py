#!/usr/bin/env python3
"""RVC convert API for xiaoyu — Silver Wolf (Hanser) CN voice on Kaggle GPU.

POST /convert (multipart: audio file, pitch=0, index_rate=0.75, vocals_only=0)
  -> full mix wav (converted vocals + original accompaniment).
GET  /health -> {"ok": true, ...}
Auth: X-API-Key header must equal RVC_API_TOKEN env (auto-generated and
printed at startup when unset).

Pipeline: ffmpeg normalize input -> demucs separate vocals -> RVC convert
vocals via local Applio Gradio API (/enforce_terms) -> ffmpeg mix with
accompaniment -> wav out. One conversion at a time (global lock).
"""
import json
import os
import secrets
import shutil
import subprocess
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = int(os.environ.get("RVC_API_PORT", "8001"))
TOKEN = os.environ.get("RVC_API_TOKEN") or secrets.token_urlsafe(24)
APPLIO_DIR = Path(os.environ.get("APPLIO_DIR", "/kaggle/working/Applio"))
GRADIO_URL = os.environ.get("GRADIO_URL", "http://127.0.0.1:7865")
MODEL = "logs/silverwolf/silverwolf.pth"
INDEX = os.environ.get("RVC_INDEX", "logs/silverwolf/model.index")
SLOT = "assets/audios/fanfangxiangdezhong-vocals.wav"  # enum entry, fallback slot
WORK = Path(os.environ.get("RVC_WORK", "/tmp/rvc_api"))
LOCK = threading.Lock()

print(f"RVC_API_TOKEN={TOKEN}", flush=True)
print(f"listening on 0.0.0.0:{PORT} gradio={GRADIO_URL} model={MODEL} index={INDEX}", flush=True)


def run(cmd, **kw):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(str(c) for c in cmd)}\n{r.stdout}\n{r.stderr}")
    return r


def parse_multipart(body, content_type):
    """Parse multipart/form-data with stdlib email (cgi is gone in Py3.13).
    Returns {name: ("file", filename, bytes) | ("text", str)}."""
    from email.parser import BytesParser
    from email.policy import default

    head = (b"Content-Type: " + content_type.encode("utf-8", "ignore")
            + b"\r\nMIME-Version: 1.0\r\n\r\n")
    msg = BytesParser(policy=default).parsebytes(head + body)
    fields = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True)
        filename = part.get_filename()
        if filename:
            fields[name] = ("file", filename, payload or b"")
        else:
            fields[name] = ("text", (payload or b"").decode("utf-8", "replace"))
    return fields


def gradio_convert(audio_rel_path, out_rel_path, pitch, index_rate, index_value):
    from gradio_client import Client

    client = Client(GRADIO_URL)
    result = client.predict(
        terms_accepted=True,
        param_1=float(pitch),
        param_2=float(index_rate),
        param_3=1,
        param_4=0.5,
        param_5="rmvpe",
        param_6=audio_rel_path,
        param_7=out_rel_path,
        param_8=MODEL,
        param_9=index_value,
        param_10=False,
        param_11=1,
        param_12=False,
        param_13=155.0,
        param_14="WAV",
        param_15="contentvec",
        param_16=None,
        param_17=False,
        param_18=1.0,
        param_19=1.0,
        param_20=0,  # Speaker ID: enum is int [0], NOT the string "0"
        param_21="off",
        param_22=12,
        api_name="/enforce_terms",
    )
    text, audio_path = result[0], result[1]
    print(f"gradio result text: {text}", flush=True)
    print(f"gradio audio path: {audio_path}", flush=True)
    if "inferred successfully" not in str(text):
        raise RuntimeError(f"gradio conversion did not succeed: {text}")
    return Path(audio_path)


def convert_vocals(vocals_wav, uid, pitch, index_rate):
    """Convert dry vocals via Applio. Returns path to converted vocals wav."""
    fresh_rel = f"assets/audios/api_{uid}_vocals.wav"
    shutil.copyfile(vocals_wav, APPLIO_DIR / fresh_rel)
    out_rel = f"assets/audios/api_{uid}_out.wav"
    last_err = None
    for index_value in [INDEX, "model"]:
        # 1) fresh path (cleanest)
        try:
            return gradio_convert(fresh_rel, out_rel, pitch, index_rate, index_value)
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"fresh-path attempt failed (index={index_value}): {e}", flush=True)
            if "index" in str(e).lower() and index_value != "model":
                continue
        # 2) slot fallback: overwrite an existing enum entry, retry
        try:
            shutil.copyfile(vocals_wav, APPLIO_DIR / SLOT)
            return gradio_convert(SLOT, out_rel, pitch, index_rate, index_value)
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"slot attempt failed (index={index_value}): {e}", flush=True)
            if "index" in str(e).lower() and index_value != "model":
                continue
            raise
    raise last_err


def pipeline(in_path, pitch, index_rate, vocals_only):
    uid = uuid.uuid4().hex[:12]
    d = WORK / uid
    d.mkdir(parents=True, exist_ok=True)
    try:
        # 1) normalize input to wav
        norm = d / "input.wav"
        run(["ffmpeg", "-y", "-v", "error", "-i", str(in_path), str(norm)])
        # 2) demucs separate
        sep = d / "sep"
        run(["demucs", "--two-stems=vocals", "-o", str(sep), str(norm)])
        stems = list((sep / "htdemucs").glob("*/vocals.wav"))
        if not stems:
            raise RuntimeError(f"demucs produced no vocals.wav under {sep}")
        vocals = stems[0]
        acc = vocals.with_name("no_vocals.wav")
        if not acc.exists():
            raise RuntimeError(f"demucs produced no no_vocals.wav under {sep}")
        # 3) RVC convert vocals
        converted = convert_vocals(vocals, uid, pitch, index_rate)
        if vocals_only:
            out = d / "vocals.wav"
            shutil.copyfile(converted, out)
            return out
        # 4) mix converted vocals + accompaniment (stereo 44.1k like the manual mix)
        out = d / "mix.wav"
        run([
            "ffmpeg", "-y", "-v", "error", "-i", str(converted), "-i", str(acc),
            "-filter_complex",
            "[0:a]aformat=sample_rates=44100:channel_layouts=stereo[v];"
            "[v][1:a]amix=inputs=2:duration=longest:normalize=0[out]",
            "-map", "[out]", str(out),
        ])
        return out
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # noqa: A003
        sys.stderr.write(f"{self.address_string()} {fmt % args}\n")

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "X-API-Key, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):  # noqa: N802
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            self._json(200, {"ok": True, "model": "silverwolf", "index": True,
                             "pitch_default": 0, "index_rate_default": 0.75})
        else:
            self._json(404, {"ok": False, "error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path != "/convert":
            return self._json(404, {"ok": False, "error": "not found"})
        if self.headers.get("X-API-Key") != TOKEN:
            return self._json(401, {"ok": False, "error": "bad or missing X-API-Key"})
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        try:
            fields = parse_multipart(body, self.headers.get("Content-Type", ""))
        except Exception as e:  # noqa: BLE001
            return self._json(400, {"ok": False, "error": f"bad multipart: {e}"})
        audio = fields.get("audio")
        if not audio or audio[0] != "file":
            return self._json(400, {"ok": False, "error": "missing audio file field"})

        def _text(name, default):
            v = fields.get(name)
            return v[1] if v and v[0] == "text" else default

        try:
            pitch = float(_text("pitch", "0"))
            index_rate = float(_text("index_rate", "0.75"))
            vocals_only = _text("vocals_only", "0") == "1"
        except ValueError:
            return self._json(400, {"ok": False, "error": "bad pitch/index_rate"})
        if not -24 <= pitch <= 24:
            return self._json(400, {"ok": False, "error": "pitch must be -24..24"})
        _, filename, audio_bytes = audio
        ext = Path(filename or "input.mp3").suffix.lower() or ".mp3"
        if ext not in (".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"):
            return self._json(400, {"ok": False, "error": f"unsupported audio type {ext}"})
        tmp = WORK / f"upload_{uuid.uuid4().hex[:8]}{ext}"
        WORK.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(audio_bytes)
        try:
            with LOCK:
                out = pipeline(tmp, pitch, index_rate, vocals_only)
            data = out.read_bytes()
            shutil.rmtree(out.parent, ignore_errors=True)
        except Exception as e:  # noqa: BLE001
            print(f"convert failed: {e}", flush=True)
            return self._json(500, {"ok": False, "error": str(e)[:500]})
        finally:
            tmp.unlink(missing_ok=True)
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition", 'attachment; filename="silverwolf-cover.wav"')
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
