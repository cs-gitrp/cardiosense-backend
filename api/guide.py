"""The guide (CardioBot) endpoints. Nothing is stored: the browser sends the reading (or a demo reading's id) and the
conversation with every message.

  GET  /v1/guide/status       whether a model is set up (never which keys)
  POST /v1/guide/chat         one checked answer: about a reading, or in general when none is sent
  POST /v1/guide/appointment  3-5 questions for the doctor
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Callable, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.responses import StreamingResponse

from cardiosense_ml.guide import chat, questions, talk
from cardiosense_ml.guide.pipeline import STAGES  # noqa: F401  (the vocabulary the stream promises)
from cardiosense_ml.guide.providers import Router, from_env

log = logging.getLogger("cardiosense.api")
MAX_BODY = 3_000_000  # a full reading with its display signal is about 0.5 MB


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=2000)


class Tapped(BaseModel):
    lead: str = Field(..., max_length=4)
    t_ms: float | None = Field(None, ge=0, le=600_000)
    wave: str = Field(..., max_length=20)


class ChatRequest(BaseModel):
    reading_id: str | None = Field(None, max_length=64)
    reading: dict | None = None
    messages: list[Message] = Field(default_factory=list, max_length=30)
    lens: Literal["me", "learner", "clinician"] = "me"
    language: Literal["auto", "en", "hinglish"] = "auto"
    tapped: Tapped | None = None
    page: str | None = Field(None, max_length=80)  # the site path the person is on; an unknown one is ignored


class AppointmentRequest(BaseModel):
    reading_id: str | None = Field(None, max_length=64)
    reading: dict | None = None
    lens: Literal["me", "learner", "clinician"] = "me"
    language: Literal["en", "hinglish"] = "en"


@lru_cache(maxsize=1)
def guide_router() -> Router:
    """Built once from the environment (GROQ_API_KEY / GEMINI_API_KEY, or the .env file)."""
    return from_env()


def create_router(resolve_sample: Callable[[str], dict]) -> APIRouter:
    r = APIRouter(prefix="/v1/guide", tags=["guide"])

    def _reading(req: Request, reading_id: str | None, reading: dict | None) -> dict:
        if int(req.headers.get("content-length") or 0) > MAX_BODY:
            raise HTTPException(413, "The reading is too large to send to the guide.")
        if reading is not None:
            if not isinstance(reading.get("diagnosis"), dict) and not isinstance(reading.get("measurements"), dict):
                raise HTTPException(422, "The reading needs its diagnosis or measurements (as /v1/ecg/analyze returns them).")
            return reading
        if reading_id:
            if not reading_id.replace("_", "").isalnum():
                raise HTTPException(404, "No such sample.")
            try:
                return resolve_sample(reading_id)
            except KeyError:
                raise HTTPException(404, "No such sample.") from None
        raise HTTPException(422, "Send the reading, or the id of a demo reading (reading_id).")

    @r.get("/status")
    def status(router: Router = Depends(guide_router)):
        return {"configured": router.configured, "models": router.describe()}

    @r.post("/chat")
    async def guide_chat(body: ChatRequest, request: Request, router: Router = Depends(guide_router)):
        said = dict(messages=[m.model_dump() for m in body.messages], lens=body.lens, language=body.language,
                    page=body.page, router=router)
        if body.reading is None and body.reading_id is None:
            return (await run_in_threadpool(talk, **said)).to_dict()
        reading = await run_in_threadpool(_reading, request, body.reading_id, body.reading)
        ans = await run_in_threadpool(chat, reading, tapped=body.tapped.model_dump() if body.tapped else None, **said)
        return ans.to_dict()

    @r.post("/chat/stream")
    async def guide_chat_stream(body: ChatRequest, request: Request, router: Router = Depends(guide_router)):
        """The same answer as /chat, with "stage" events while it works, because a free model can take several
        seconds and a frozen spinner tells a person nothing.

        What is NEVER streamed is the model's text. The guide checks every number, finding name and call before an
        answer is allowed out, and a sentence that failed those checks is replaced; streaming the draft would show a
        person words that are about to be withdrawn - on a page about their heart. So the stages say what is being
        done, and the answer arrives once, whole and checked.

        events: stage {"stage": one of pipeline.STAGES} ... then answer {the same body as /chat} then done.
        A failure arrives as an error event, so the stream always ends properly.
        """
        import asyncio
        import json
        import queue

        said = dict(messages=[m.model_dump() for m in body.messages], lens=body.lens, language=body.language,
                    page=body.page, router=router)
        reading = None
        if body.reading is not None or body.reading_id is not None:
            reading = await run_in_threadpool(_reading, request, body.reading_id, body.reading)
        tapped = body.tapped.model_dump() if body.tapped else None

        stages: queue.SimpleQueue = queue.SimpleQueue()

        def work():
            if reading is None:
                return talk(**said)
            return chat(reading, tapped=tapped, on_stage=stages.put, **said)

        async def events():
            task = asyncio.create_task(asyncio.to_thread(work))
            try:
                while True:
                    while True:                       # drain whatever the worker has reached
                        try:
                            yield f"event: stage\ndata: {json.dumps({'stage': stages.get_nowait()})}\n\n"
                        except queue.Empty:
                            break
                    if task.done():
                        break
                    await asyncio.sleep(0.05)
                answer = await task
                yield f"event: answer\ndata: {json.dumps(answer.to_dict())}\n\n"
            except Exception:  # noqa: BLE001 - the stream must end with something the browser can act on
                log.exception("the guide failed while streaming")
                yield ("event: error\ndata: " + json.dumps(
                    {"error": "The guide could not finish that answer. Your reading is unchanged; try asking again."})
                    + "\n\n")
            finally:
                yield "event: done\ndata: {}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @r.post("/appointment")
    async def appointment(body: AppointmentRequest, request: Request):
        reading = await run_in_threadpool(_reading, request, body.reading_id, body.reading)
        return await run_in_threadpool(questions, reading, body.language, body.lens)

    return r
