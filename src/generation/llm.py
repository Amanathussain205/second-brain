"""Create the chat models, and deal with their usage limits."""

import logging
import time

import groq
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq

from src.config import settings

logger = logging.getLogger(__name__)

LONGEST_WAIT = 90  # seconds; a longer wait means the daily limit, not the per-minute one


def create_llm(model: str, max_retries: int = 2, reasoning_effort: str | None = None) -> ChatGroq:
    if settings.groq_api_key is None:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to the .env file in the project root.")
    return ChatGroq(
        model=model,
        api_key=settings.groq_api_key,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        max_retries=max_retries,
        reasoning_effort=reasoning_effort,
    )


def get_llm(reasoning_effort: str | None = None) -> Runnable:
    """Return the chat model configured in settings, with a backup for usage limits."""
    if not settings.llm_fallback_model:
        return create_llm(settings.llm_model, reasoning_effort=reasoning_effort)
    # The backup is worse at calculations. So first retry once: Groq says how long to wait, and the
    # client waits if that is at most a minute. The daily limit is longer, so that goes to the backup.
    return create_llm(settings.llm_model, max_retries=1, reasoning_effort=reasoning_effort).with_fallbacks(
        [create_llm(settings.llm_fallback_model, reasoning_effort=reasoning_effort)],
        exceptions_to_handle=(groq.RateLimitError, groq.InternalServerError),
    )


def ask_patiently(prompt: PromptValue, models: list[str]) -> tuple[str, bool]:
    """Ask the first model that is free. If all are at their per-minute limit, wait and retry.

    For work that needs many requests, such as reading a long document. Returns the
    reply and whether it is complete. It is incomplete if every model hit the length limit.
    """
    cut_off = ""
    for attempt in range(6):
        waits = []
        for model in models:
            try:
                llm = create_llm(model, max_retries=0, reasoning_effort=settings.summary_reasoning_effort)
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
