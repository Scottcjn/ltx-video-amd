#!/usr/bin/env python3
"""t5_server.py - T5-XXL encode server on the MI50 (gfx906) for the split-GPU lane.

Runs in ~/bottube-lane/venv-mi50 (old-generation torch wheel that still ships
gfx906 Tensile kernels). Loads ComfyUI's OWN text-encoder code (comfy.sd.load_clip,
CLIPType.LTXV) so conditioning is bit-identical in structure to the in-process
CLIPLoader path. Serves torch.save()-serialized CONDITIONING over localhost HTTP.

Launch: HIP_VISIBLE_DEVICES=0 nohup venv-mi50/bin/python t5_server.py > t5_server.log 2>&1 &
"""
import io, json, os, sys, time
sys.path.insert(0, os.path.expanduser("~/bottube-lane/ComfyUI-legacy"))
import torch
from http.server import HTTPServer, BaseHTTPRequestHandler

import comfy.sd

CLIP_PATH = os.path.expanduser("~/bottube-lane/ComfyUI/models/clip/t5xxl_fp8_e4m3fn.safetensors")
print("device:", torch.cuda.get_device_properties(0).name,
      torch.cuda.get_device_properties(0).gcnArchName, flush=True)
t0 = time.time()
clip = comfy.sd.load_clip(ckpt_paths=[CLIP_PATH], clip_type=comfy.sd.CLIPType.LTXV)
print(f"T5 loaded in {time.time()-t0:.1f}s", flush=True)

_cache = {}

def encode(text):
    if text in _cache:
        return _cache[text]
    tokens = clip.tokenize(text)
    cond = clip.encode_from_tokens_scheduled(tokens)
    out = []
    for c, d in cond:
        d2 = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in d.items()}
        out.append([c.cpu(), d2])
    buf = io.BytesIO()
    torch.save(out, buf)
    _cache[text] = buf.getvalue()
    return _cache[text]

class H(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/encode":
            self.send_error(404); return
        n = int(self.headers.get("Content-Length", 0))
        text = json.loads(self.rfile.read(n))["text"]
        t1 = time.time()
        try:
            data = encode(text)
        except Exception as e:
            import traceback; traceback.print_exc()
            self.send_error(500, str(e)[:180]); return
        print(f"encoded {len(text)} chars in {time.time()-t1:.2f}s -> {len(data)}B", flush=True)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            b = b'{"ok":true}'
            self.send_response(200); self.send_header("Content-Length", str(len(b)))
            self.end_headers(); self.wfile.write(b)
        else:
            self.send_error(404)

    def log_message(self, *a):
        pass

print("t5_server listening on 127.0.0.1:8195", flush=True)
HTTPServer(("127.0.0.1", 8195), H).serve_forever()
