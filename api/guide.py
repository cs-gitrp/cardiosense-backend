"""The guide (CardioBot) endpoints. Nothing is stored: the browser sends the reading (or a demo reading's id) and the
conversation with every message.

  GET  /v1/guide/status       whether a model is set up (never which keys)
  POST /v1/guide/chat         one checked answer: about a reading, or in general when none is sent
  POST /v1/guide/appointment  3-5 questions for the doctor
"""
from __future__ import annotations

from functools import lru_cache
from typing import Callable, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from cardiosense_ml.guide import chat, questions, talk
from cardiosense_ml.guide.providers import Router, from_env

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

    @r.post("/appointment")
    async def appointment(body: AppointmentRequest, request: Request):
        reading = await run_in_threadpool(_reading, request, body.reading_id, body.reading)
        return await run_in_threadpool(questions, reading, body.language, body.lens)

    return r
