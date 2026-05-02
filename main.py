"""
Day 3 – First AI-powered API
Runs with: uvicorn main:app --reload
Docs at:   http://127.0.0.1:8000/docs
"""

# ── STEP 2: Load env vars & initialise the OpenAI client ─────────────────────
#
# WHY load_dotenv()?  The .env file is just a text file on disk.
# load_dotenv() reads it and injects its values into os.environ so the
# OpenAI client (and anything else) can find OPENAI_API_KEY automatically.
# Without this call the variable would only exist in the file, not in memory.

import os
from typing import Optional
from dotenv import load_dotenv

load_dotenv()  # must come BEFORE anything that reads env vars

from openai import OpenAI,AuthenticationError,RateLimitError    
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# WHY initialise the client once at module level?
# Creating a client is cheap but it reads the key from the environment.
# Doing it once here (not inside every request handler) is the standard pattern.
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))  # automatically reads OPENAI_API_KEY from os.environ

app = FastAPI(
    title="My First AI API",
    description="Send a message → get an AI reply",
    version="1.0.0",
)


# ── STEP 3: Pydantic models ───────────────────────────────────────────────────
#
# WHY Pydantic?  FastAPI uses these classes to:
#   1. Parse and validate the incoming JSON body automatically.
#   2. Return a clear 422 error if the caller sends bad data (wrong types,
#      out-of-range values, etc.) – you never have to write that validation code.
#   3. Generate the interactive /docs page so you can test without curl.

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Your message to the AI")
    temperature:Optional[float] = Field(
        default=0.7,
        ge=0.0,   # ge = greater-than-or-equal (>= 0)
        le=2.0,   # le = less-than-or-equal   (<= 2)
        description="Controls randomness: 0 = deterministic, 2 = very creative",
    )


class ChatResponse(BaseModel):
    reply: str
    tokens_used: int
    model_used: str


# ── STEP 4: The POST /chat route ──────────────────────────────────────────────
#
# WHY POST and not GET?  GET requests carry data in the URL (visible, logged,
# bookmarkable).  User messages can be long or sensitive, so POST with a JSON
# body is the right choice.

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Send a message and get an AI-generated reply."""

    # ── STEP 5: Error handling ────────────────────────────────────────────────
    #
    # WHY try/except here?  Network calls can fail for many reasons.  Without
    # error handling, an OpenAI error would bubble up as a raw 500 with a messy
    # traceback.  We catch specific errors and return clear HTTP status codes so
    # the caller knows exactly what went wrong.

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",           # cheapest model that's still very capable
            temperature=request.temperature,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Keep replies under 100 words.",
                },
                {
                    "role": "user",
                    "content": request.message,
                },
            ],
        )

        # .content and .usage are Optional in the openai v2 type system.
        # We fall back to safe defaults so the types satisfy str and int.
        reply_text = response.choices[0].message.content or ""
        tokens = response.usage.total_tokens if response.usage else 0

        return ChatResponse(
            reply=reply_text,
            tokens_used=tokens,
            model_used=response.model,
        )

    except AuthenticationError:
        raise HTTPException(
            status_code=401,
            detail="Invalid OpenAI API key. Check the OPENAI_API_KEY value in your .env file.",
        )

    except RateLimitError:
        raise HTTPException(
            status_code=429,
            detail="OpenAI rate limit reached. Wait a moment and try again, or check your usage limits at platform.openai.com.",
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected error: {str(e)}",
        )


# ── Health check (bonus) ──────────────────────────────────────────────────────
@app.get("/")
async def root():
    return {"status": "ok", "message": "AI API is running. Visit /docs to test it."}
