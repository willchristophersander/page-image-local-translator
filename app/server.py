"""Local translator for the Page image translator extension.

The process answers only a program on this machine. It receives the words of
a line, not a picture, and it writes no access log.
"""

from __future__ import annotations

import logging
import os
import threading

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response

from app.lines import lines_ready, translate_lines
from app.privacy import client_is_local, host_is_local

logging.getLogger("uvicorn.access").disabled = True
logging.getLogger("uvicorn.access").propagate = False

WORKERS = int(os.environ.get("IMGTR_WORKERS", "1"))
app = FastAPI(title="Page image local translator", docs_url=None, redoc_url=None, openapi_url=None)
_slots = threading.Semaphore(WORKERS)


@app.middleware("http")
async def local_only(request: Request, call_next):
    peer = request.client.host if request.client else None
    if not (client_is_local(peer) and host_is_local(request.headers.get("host"))):
        return Response(status_code=403)
    return await call_next(request)


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "ready": True, "lines": lines_ready()}


@app.post("/api/lines")
async def lines(request: Request) -> dict:
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Send the lines as JSON.") from None
    raw = body.get("lines") if isinstance(body, dict) else None
    if not isinstance(raw, list) or len(raw) > 80:
        raise HTTPException(status_code=400, detail="Send up to 80 lines.")
    batch = []
    for item in raw:
        if not isinstance(item, dict):
            raise HTTPException(status_code=400, detail="Each line needs a language and the words.")
        source = str(item.get("source") or "")
        if len(source) > 2000:
            raise HTTPException(status_code=400, detail="A line is too long.")
        batch.append({"code": str(item.get("code") or ""), "source": source})
    try:
        with _slots:
            english = translate_lines(batch)
    except Exception:
        raise HTTPException(status_code=422, detail="Those lines could not be translated.") from None
    return {"english": english}
