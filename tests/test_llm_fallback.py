import unittest
from unittest.mock import patch

import groq
import httpx
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_groq import ChatGroq
from pydantic import SecretStr

from src.config import settings
from src.generation.rag import get_llm


def limit_error():
    response = httpx.Response(429, request=httpx.Request("POST", "https://example.test"))
    return groq.RateLimitError("limit", response=response, body=None)


class FallbackTest(unittest.TestCase):
    def test_backup_model_answers_when_the_main_model_is_at_its_limit(self):
        used = []

        def fake_generate(self, *args, **kwargs):
            used.append(self.model_name)
            if self.model_name == settings.llm_model:
                raise limit_error()
            return ChatResult(generations=[ChatGeneration(message=AIMessage("from backup"))])

        with patch.object(ChatGroq, "_generate", fake_generate), \
             patch.dict(settings.__dict__, groq_api_key=SecretStr("test")):
            self.assertEqual(get_llm().invoke("hi").content, "from backup")
        self.assertEqual(used, [settings.llm_model, settings.llm_fallback_model])


if __name__ == "__main__":
    unittest.main()
