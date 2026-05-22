"""
Ag Vision Pipeline — serves Gemma 4 E2B + Falcon Perception via HTTP.
One process, one memory allocation, both models always hot.

Endpoints:
  POST /v1/gemma/chat      — text generation
  POST /v1/falcon/detect    — open-vocabulary object detection (returns masks+boxes)

Start: ./run.sh  or  python server.py --port 8765
"""

import os
import io
import json
import time
import base64
import logging
import argparse
from contextlib import asynccontextmanager
from typing import Optional

os.environ.setdefault("HF_TOKEN", os.environ.get("HF_TOKEN", ""))

import mlx.core as mx
from mlx_lm import load as load_llm, generate
from mlx_vlm import load as load_vlm
from PIL import Image
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("pipeline")

# ── State ────────────────────────────────────────────────────────────────
_models: dict = {}

# ── Request / Response Models ────────────────────────────────────────────

class ChatRequest(BaseModel):
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.7
    image_b64: Optional[str] = None  # base64-encoded JPEG/PNG (for vision queries)

class DetectRequest(BaseModel):
    query: str                       # natural language: "find all weeds between crop rows"
    image_b64: str                   # base64-encoded image
    conf_threshold: float = 0.3

class DetectObject(BaseModel):
    center_x: float
    center_y: float
    height: float   # normalized 0-1
    width: float    # normalized 0-1
    mask_b64: Optional[str] = None   # base64-encoded binary mask PNG

class DetectResponse(BaseModel):
    objects: list[DetectObject]
    count: int
    time_ms: float

# ── Helpers ───────────────────────────────────────────────────────────────

def b64_to_image(b64: str) -> Image.Image:
    """Decode base64 image string."""
    data = base64.b64decode(b64)
    return Image.open(io.BytesIO(data)).convert("RGB")

def mask_to_b64(mask: mx.array) -> str:
    """Convert MLX mask array to base64 PNG."""
    import numpy as np
    arr = np.array(mask)
    arr = (arr * 255).astype(np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

# ── Lifecycle ─────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Loading models...")
    t0 = time.time()

    # Gemma 4 E2B
    log.info("  → Gemma 4 E2B (4-bit)")
    gemma_model, gemma_tokenizer = load_llm("mlx-community/Gemma-4-E2b-it-4bit")
    _models["gemma"] = (gemma_model, gemma_tokenizer)
    log.info(f"    done ({time.time()-t0:.1f}s)")

    # Falcon Perception
    t1 = time.time()
    log.info("  → Falcon Perception")
    falcon_model, falcon_processor = load_vlm("tiiuae/Falcon-Perception")
    _models["falcon"] = (falcon_model, falcon_processor)
    log.info(f"    done ({time.time()-t1:.1f}s)")

    log.info(f"All models loaded ({time.time()-t0:.1f}s). Ready.")
    yield
    log.info("Shutting down.")

# ── App ───────────────────────────────────────────────────────────────────

app = FastAPI(title="Ag Vision Pipeline", lifespan=lifespan)

@app.get("/health")
async def health():
    return {"status": "ok", "models": list(_models.keys())}

@app.post("/v1/gemma/chat")
async def gemma_chat(req: ChatRequest):
    if "gemma" not in _models:
        raise HTTPException(503, "Gemma model not loaded")

    model, tokenizer = _models["gemma"]
    
    # Format for Gemma instruct
    if req.image_b64:
        # Vision path — TODO: wire up proper multimodal input
        # For now, return text-only with note
        prompt = f"<bos><start_of_turn>user\n[Image attached]\n{req.prompt}\n<end_of_turn>\n<start_of_turn>model\n"
    else:
        prompt = f"<bos><start_of_turn>user\n{req.prompt}\n<end_of_turn>\n<start_of_turn>model\n"

    t0 = time.time()
    output = generate(model, tokenizer, prompt=prompt, max_tokens=req.max_tokens)
    elapsed = (time.time() - t0) * 1000

    return {
        "response": output.strip(),
        "model": "gemma-4-e2b-4bit",
        "time_ms": round(elapsed, 1),
    }

@app.post("/v1/falcon/detect", response_model=DetectResponse)
async def falcon_detect(req: DetectRequest):
    if "falcon" not in _models:
        raise HTTPException(503, "Falcon Perception not loaded")

    model, processor = _models["falcon"]
    image = b64_to_image(req.image_b64)

    t0 = time.time()
    detections = model.generate_perception(processor, image=image, query=req.query)
    elapsed = (time.time() - t0) * 1000

    objects = []
    for det in detections:
        xy = det["xy"]
        hw = det["hw"]
        mask = det.get("mask")
        objects.append(DetectObject(
            center_x=round(xy["x"], 4),
            center_y=round(xy["y"], 4),
            height=round(hw["h"], 4),
            width=round(hw["w"], 4),
            mask_b64=mask_to_b64(mask) if mask is not None else None,
        ))

    return DetectResponse(objects=objects, count=len(objects), time_ms=round(elapsed, 1))

# ── Entry ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
