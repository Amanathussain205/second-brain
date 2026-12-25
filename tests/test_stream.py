import unittest
from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessageChunk

from src.generation import llm


def chunk(text="", reason=None, tools=None):
    return AIMessageChunk(
        content=text,
        additional_kwargs={"executed_tools": tools} if tools else {},
        response_metadata={"finish_reason": reason} if reason else {},
    )


class StreamReplyTest(unittest.TestCase):
    def run_stream(self, chunks, calculator=True, model="openai/gpt-oss-120b"):
        self.options, self.seen = [], []

        class FakeLLM:
            def stream(_, prompt, **options):
                self.options.append(options)
                for item in chunks:
                    if isinstance(item, Exception):
                        raise item
                    yield item

        with patch.object(llm, "get_answer_models", lambda: [model]), patch.object(llm, "create_llm", lambda *args, **kwargs: FakeLLM()):
            return llm.stream_reply("prompt", self.seen.append, calculator=calculator)

    def test_text_grows_and_calculation_is_joined(self):
        reply = self.run_stream([
            chunk(tools=[{"index": 0, "name": "python", "arguments": "print(1+1)"}]),
            chunk(tools=[{"index": 0, "output": "2\n"}]),
            chunk("It is"), chunk(" 2."), chunk(reason="stop"),
        ])
        self.assertEqual(self.seen, ["It is", "It is 2."])
        self.assertEqual((reply.text, reply.complete), ("It is 2.", True))
        self.assertEqual(reply.calculations, [{"code": "print(1+1)", "output": "2"}])

    def test_length_limit_is_not_complete(self):
        self.assertFalse(self.run_stream([chunk("Half"), chunk(reason="length")]).complete)

    def test_broken_connection_keeps_the_text(self):
        reply = self.run_stream([chunk("Half"), httpx.ReadError("gone")])
        self.assertEqual((reply.text, reply.complete), ("Half", False))
        with self.assertRaises(httpx.ReadError):
            self.run_stream([httpx.ReadError("gone")])

    def test_calculator_is_only_sent_when_asked_for(self):
        self.run_stream([chunk("Hi", "stop")], calculator=False)
        self.assertEqual(self.options, [{}])
        self.run_stream([chunk("Hi", "stop")], model="qwen/qwen3.8-27b")  # can't run Python
        self.assertEqual(self.options, [{}])


if __name__ == "__main__":
    unittest.main()
