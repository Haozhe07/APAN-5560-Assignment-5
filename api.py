import json
from pathlib import Path
from contextlib import asynccontextmanager
from threading import Lock

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict
from safetensors.torch import load_file
from transformers import AutoTokenizer, AutoModelForCausalLM
from policy import OpeningPolicy, decode

root = Path("checkpoint")
lock = Lock()


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    app.state.model = AutoModelForCausalLM.from_pretrained(root, local_files_only=True).eval()
    app.state.tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    weights = load_file(str(root / "policy.safetensors"))
    policy = OpeningPolicy(weights["bias"].size(0), app.state.model.config.vocab_size)
    policy.load_state_dict(weights)
    app.state.policy = policy.eval()
    yield


app = FastAPI(title="Assignment 5 | GPT-2 QA", lifespan=lifespan)


class TextGenerationRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    start_word: str = Field(min_length=1, max_length=1000)
    length: int = Field(default=40, ge=3, le=128)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return json.loads((root / "metrics.json").read_text())


def generate(request, policy):
    with lock:
        text = decode(app.state.model, app.state.tok, request.start_word, request.length, policy)
    return {"generated_text": text}


@app.post("/generate_with_llm")
def baseline(request: TextGenerationRequest):
    return generate(request, None)


@app.post("/generate_with_rl")
def post_trained(request: TextGenerationRequest):
    return generate(request, app.state.policy)
