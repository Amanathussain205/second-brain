"""Create the chat models, and deal with their usage limits."""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache

import groq
import httpx
from langchain_core.prompt_values import PromptValue
from langchain_groq import ChatGroq

from src.config import settings

logger = logging.getLogger(__name__)

LONGEST_WAIT = 90  # seconds; a longer wait means the daily limit, not the per-minute one


def can_calculate(model: str) -> bool:
    """Only the gpt-oss models can run Python on Groq's servers."""
    return model.startswith("openai/gpt-oss")


def adapt_options(model: str, max_tokens: int, reasoning_effort: str | None) -> dict:
    """Models accept different options, and Groq refuses a request with a wrong one."""
    if model.startswith("qwen/"):  # free plan: 1,000 output tokens a minute, so none for hidden reasoning
        return {"max_tokens": min(max_tokens, 900), "reasoning_effort": "none"}
    if reasoning_effort == "none" and can_calculate(model):
        reasoning_effort = "low"
    return {"max_tokens": max_tokens, "reasoning_effort": reasoning_effort}


def create_llm(
    model: str, max_retries: int = 2, reasoning_effort: str | None = None, max_tokens: int | None = None
) -> ChatGroq:
    if settings.groq_api_key is None:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to the .env file in the project root.")
    return _connect(
        model=model,
        api_key=settings.groq_api_key,
        temperature=settings.llm_temperature,
        max_retries=max_retries,
        **adapt_options(model, max_tokens or settings.llm_max_tokens, reasoning_effort),
    )


@lru_cache(maxsize=16)
def _connect(**options) -> ChatGroq:
    """Creating a client takes about a second, so each one is kept."""
    return ChatGroq(**options)


def estimate_tokens(text: str) -> int:
    """Rough count: about 4 English characters per token, but about 1 in other scripts."""
    ascii_count = sum(c.isascii() for c in text)
    return ascii_count // 4 + (len(text) - ascii_count) + 1


def get_answer_models() -> list[str]:
    """The models that may answer a question, the best first."""
    models = (settings.llm_model, settings.llm_fallback_model, settings.llm_spare_model)
    return list(dict.fromkeys(m for m in models if m))


@dataclass
class Reply:
    text: str = ""
    complete: bool = False
    calculations: list[dict] = field(default_factory=list)  # {"code", "output"} of the Python that ran
    quotes: dict[int, list[str]] = field(default_factory=dict)  # source number -> words that prove the answer
    model: str = ""  # the one that answered


def stream_reply(
    prompt: PromptValue, on_text: Callable[[str], None], reasoning_effort: str | None = None, calculator: bool = False
) -> Reply:
    """Get an answer piece by piece, calling on_text with everything written so far.

    With the calculator, the model may write Python, which Groq runs in a sandbox
    without internet access. A model predicts digits, but code computes them.
    """
    models = get_answer_models()
    for model in models:
        try:
            return _stream(model, prompt, on_text, reasoning_effort, calculator and can_calculate(model))
        except (groq.RateLimitError, groq.InternalServerError):
            if model == models[-1]:
                raise
            logger.warning("%s is at its limit or not available, so the next model answers", model)


def _stream(
    model: str, prompt: PromptValue, on_text: Callable[[str], None], reasoning_effort: str | None, calculator: bool
) -> Reply:
    options = {"tools": [{"type": "code_interpreter"}], "tool_choice": "auto"} if calculator else {}
    reply = Reply(model=model)
    tools: dict[int, dict] = {}
    # Retry once: Groq says how long to wait, and the client waits if that is at most a minute.
    # The daily limit is longer, so that goes to the next model.
    llm = create_llm(model, max_retries=1, reasoning_effort=reasoning_effort)
    try:
        for chunk in llm.stream(prompt, **options):
            for tool in chunk.additional_kwargs.get("executed_tools", []):
                # A tool arrives twice: when it starts, and again with its output.
                known = tools.setdefault(tool.get("index", len(tools)), {})
                known.update({key: value for key, value in tool.items() if value})
            if reason := chunk.response_metadata.get("finish_reason"):
                reply.complete = reason == "stop"
            if chunk.content:
                reply.text += chunk.content
                on_text(reply.text)
    except (groq.APIError, httpx.HTTPError):
        if not reply.text:
            raise
        logger.warning("The connection broke during the answer", exc_info=True)
        reply.complete = False

    for tool in tools.values():
        results = tool.get("code_results") or []
        output = tool.get("output") or "\n".join(r["text"] for r in results if r.get("text"))
        if tool.get("arguments") and output:
            reply.calculations.append({"code": tool["arguments"].strip(), "output": output.strip()})
    return reply


def ask_patiently(
    prompt: PromptValue, models: list[str], reasoning_effort: str | None = None, max_tokens: int | None = None
) -> tuple[str, bool]:
    """Ask the first model that is free. If all are at their per-minute limit, wait and retry.

    For work that needs many requests, such as reading a long document. Returns the
    reply and whether it is complete. It is incomplete if every model hit the length limit.
    """
    cut_off = ""
    for attempt in range(6):
        waits = []
        for model in models:
            try:
                effort = reasoning_effort or settings.summary_reasoning_effort
                llm = create_llm(model, max_retries=0, reasoning_effort=effort, max_tokens=max_tokens)
                reply = llm.invoke(prompt)
                if reply.content.strip() and reply.response_metadata.get("finish_reason") != "length":
                    return reply.content, True
                logger.warning("%s returned an empty or cut-off reply", model)
                cut_off = max(cut_off, reply.content.strip(), key=len)
            except groq.RateLimitError as error:
                last_error = error
                waits.append(_seconds_to_wait(error))
        if not waits:  # every model answered, but none finished
            break
        wait = min(waits)
        if wait > LONGEST_WAIT:
            break
        logger.info("Usage limit reached, waiting %.0f seconds", wait)
        time.sleep(wait)
    if cut_off:
        return cut_off, False
    if waits:
        raise last_error
    raise RuntimeError("The model returned an empty answer. Ask again.")


def _seconds_to_wait(error: groq.RateLimitError) -> float:
    try:
        return float(error.response.headers["retry-after"]) + 1
    except (KeyError, ValueError):
        return 20.0
