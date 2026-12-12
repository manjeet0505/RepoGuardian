import os
import json
import asyncio
from typing import AsyncGenerator
from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from pydantic import ValidationError

from schemas import IncidentRequest, IncidentAnalysis

load_dotenv()

app = FastAPI(title="RepoGuardian - Phase 1 Engine")
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.post("/analyze", response_model=IncidentAnalysis)
async def analyze_incident(payload: IncidentRequest):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a Staff Site Reliability Engineer. Analyze production error logs "
                "and return a structured incident diagnosis."
            ),
        },
        {
            "role": "user",
            "content": f"Service: {payload.service_name}\nError Log:\n{payload.error_log}",
        },
    ]

    max_retries = 2
    for attempt in range(max_retries + 1):
        try:
            completion = await client.beta.chat.completions.parse(
                model="gpt-4o-mini",
                messages=messages,
                response_format=IncidentAnalysis,
                temperature=0.1,
            )
            parsed_result = completion.choices[0].message.parsed
            if parsed_result is None:
                raise ValueError("Model refused or returned empty structured output.")
            return parsed_result

        except (ValidationError, ValueError) as err:
            if attempt == max_retries:
                raise HTTPException(status_code=422, detail=f"Validation failed after retries: {err}")
            messages.append({
                "role": "user",
                "content": f"Your previous response failed validation with error: {err}. Please fix it."
            })
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


def format_sse(event: str, data: dict | str) -> str:
    payload = json.dumps(data) if isinstance(data, dict) else data
    return f"event: {event}\ndata: {payload}\n\n"


async def incident_event_generator(
    request: Request, payload: IncidentRequest
) -> AsyncGenerator[str, None]:
    yield format_sse("status", {"step": "parsing_logs", "message": f"Inspecting logs for {payload.service_name}..."})
    await asyncio.sleep(0.4)

    if await request.is_disconnected():
        return

    yield format_sse("status", {"step": "querying_llm", "message": "Generating root-cause analysis..."})

    stream = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a senior SRE. Give a concise root-cause and fix."},
            {"role": "user", "content": f"Service: {payload.service_name}\nLog: {payload.error_log}"},
        ],
        stream=True,
        temperature=0.2,
    )

    async for chunk in stream:
        if await request.is_disconnected():
            print("Client disconnected mid-stream. Aborting LLM stream.")
            break

        delta = chunk.choices[0].delta.content
        if delta:
            yield format_sse("token", {"text": delta})

    yield format_sse("done", {"status": "completed"})


@app.post("/stream-analyze")
async def stream_analyze_incident(request: Request, payload: IncidentRequest):
    return StreamingResponse(
        incident_event_generator(request, payload),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
