# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import List

import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, pipeline

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("catalogue_embed")

CHECKPOINT_PATH = os.environ.get(
    "CATALOGUE_CHECKPOINT",
    "/srv/libsearch/checkpoints/mistral-7b-catalogue-202602")
MAX_SEQ_LEN = int(os.environ.get("EMBED_MAX_SEQ_LEN", "512"))
BATCH_SIZE = int(os.environ.get("EMBED_BATCH_SIZE", "16"))
QUERY_PREFIX = (
    "Instruct: Given a university library catalogue query, "
    "retrieve matching books, journals, and archival records\nQuery: ")

_embed_pipe = None


class EmbedRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=128)
    is_query: bool = True
    normalize: bool = True


class EmbedResponse(BaseModel):
    embeddings: List[List[float]]
    model: str
    dim: int
    latency_ms: float


def _load_pipeline():
    use_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_PATH, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Left padding keeps the final real token at index -1 for last-token pooling.
    tokenizer.padding_side = "left"
    return pipeline(
        task="feature-extraction",
        model=CHECKPOINT_PATH,
        tokenizer=tokenizer,
        torch_dtype=dtype,
        device=0 if use_cuda else -1,
        batch_size=BATCH_SIZE,
        model_kwargs={"attn_implementation": "eager"},
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _embed_pipe
    logger.info("Loading Mistral 7B checkpoint from %s", CHECKPOINT_PATH)
    _embed_pipe = _load_pipeline()
    yield


app = FastAPI(title="University Library Catalogue Search", lifespan=lifespan)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "loaded": _embed_pipe is not None}


@app.post("/embed", response_model=EmbedResponse)
def embed_batch(req: EmbedRequest) -> EmbedResponse:
    if _embed_pipe is None:
        raise HTTPException(status_code=503,
                            detail="Embedding pipeline not ready")
    t0 = time.perf_counter()
    formatted = [
        f"{QUERY_PREFIX}{t.strip()}" if req.is_query else t.strip()
        for t in req.texts
    ]
    with torch.inference_mode():
        outputs = _embed_pipe(
            formatted,
            batch_size=BATCH_SIZE,
            return_tensors=True,
            tokenize_kwargs={
                "padding": True,
                "truncation": True,
                "max_length": MAX_SEQ_LEN
            },
        )
        # Each item is (1, seq_len, hidden_size); take the final token embedding.
        pooled = torch.stack([item[0, -1, :].float() for item in outputs],
                             dim=0)
        if req.normalize:
            pooled = F.normalize(pooled, p=2, dim=-1)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info("batch=%d is_query=%s elapsed_ms=%.2f", len(req.texts),
                req.is_query, elapsed_ms)
    vectors = pooled.cpu().tolist()
    return EmbedResponse(
        embeddings=vectors,
        model=os.path.basename(CHECKPOINT_PATH),
        dim=len(vectors[0]),
        latency_ms=round(elapsed_ms, 2),
    )


if __name__ == "__main__":
    uvicorn.run(app,
                host=os.environ.get("HOST", "0.0.0.0"),
                port=int(os.environ.get("PORT", "8080")))
