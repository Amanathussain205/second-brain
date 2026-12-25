import unittest
from unittest.mock import patch

import groq
import httpx
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.prompt_values import StringPromptValue
from langchain_groq import ChatGroq
from pydantic import SecretStr

from src.config import settings
from src.generation.llm import adapt_options, stream_reply


def limit_error():
    response = httpx.Response(429, request=httpx.Request("POST", "https://example.test"))
    return groq.RateLimitError("limit", response=response, body=None)


class FallbackTest(unittest.TestCase):
    MODELS = {"llm_model": "openai/gpt-oss-120b", "llm_fallback_model": "openai/gpt-oss-20b", "llm_spare_model": "qwen/qwen3.8-27b"}

    def ask(self, limited):
        self.used = []

        def fake_stream(model, *args, **kwargs):
            self.used.append((model.model_name, "tools" in kwargs))
            if model.model_name in limited:
                raise limit_error()
            yield ChatGenerationChunk(message=AIMessageChunk("Hi"))

        with patch.object(ChatGroq, "_stream", fake_stream), \
             patch.dict(settings.__dict__, groq_api_key=SecretStr("test"), **self.MODELS):
            return stream_reply(StringPromptValue(text="hi"), lambda text: None, calculator=True)

    def test_the_next_model_answers_when_one_is_at_its_limit(self):
        self.assertEqual(self.ask([]).model, "openai/gpt-oss-120b")
        self.assertEqual(self.ask(["openai/gpt-oss-120b"]).model, "openai/gpt-oss-20b")
        self.assertEqual(self.ask(["openai/gpt-oss-120b", "openai/gpt-oss-20b"]).model, "qwen/qwen3.8-27b")
        self.assertEqual(self.used[-1], ("qwen/qwen3.8-27b", False))
        with self.assertRaises(groq.RateLimitError):
            self.ask(self.MODELS.values())

    def test_each_model_gets_options_that_it_accepts(self):
        self.assertEqual(adapt_options("qwen/qwen3.8-27b", 3000, "medium"), {"max_tokens": 900, "reasoning_effort": "none"})
        self.assertEqual(adapt_options("openai/gpt-oss-20b", 3000, "none"), {"max_tokens": 3000, "reasoning_effort": "low"})
        self.assertEqual(adapt_options("openai/gpt-oss-20b", 3000, None)["reasoning_effort"], None)


if __name__ == "__main__":
    unittest.main()
