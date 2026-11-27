from __future__ import annotations

import importlib.util
import unittest
from typing import Any

from drone_agent.models import Detection, Frame
from drone_agent.storage import SQLiteIndex


HAS_LANGCHAIN = all(
    importlib.util.find_spec(module) is not None
    for module in ("langchain", "langchain_core", "langchain_ollama", "langgraph")
)


@unittest.skipUnless(HAS_LANGCHAIN, "Install requirements-agent.txt for LangChain tests")
class LangChainAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.index = SQLiteIndex(":memory:")
        self.index.add_frame(
            Frame(
                frame_id="person-frame",
                observed_at="2025-03-09T00:01:00+05:30",
                zone="main gate",
                description="A person is standing near the main gate.",
            ),
            [Detection(category="person")],
        )

    def tearDown(self) -> None:
        self.index.close()

    def test_agent_tools_query_the_index_and_keep_thread_history(self) -> None:
        fake_chat_models = importlib.import_module(
            "langchain_core.language_models.fake_chat_models"
        )
        messages = importlib.import_module("langchain_core.messages")
        fake_model_type = getattr(fake_chat_models, "FakeMessagesListChatModel")
        ai_message_type = getattr(messages, "AIMessage")

        from drone_agent.langchain_agent import (
            ask_security_agent,
            create_security_agent,
        )

        class ToolCallingFakeModel(fake_model_type):
            def bind_tools(self, _tools: Any, **_kwargs: Any) -> ToolCallingFakeModel:
                del _tools, _kwargs
                return self

        fake_model = ToolCallingFakeModel(
            responses=[
                ai_message_type(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_events",
                            "args": {"category": "person"},
                            "id": "call-search",
                            "type": "tool_call",
                        }
                    ],
                ),
                ai_message_type(content="A person was indexed at the main gate."),
                ai_message_type(content="The prior search found a person at the main gate."),
            ]
        )
        agent = create_security_agent(self.index, chat_model=fake_model)
        config = {"configurable": {"thread_id": "test-thread"}}

        answer = ask_security_agent(agent, "What person was seen?", "test-thread")
        first = agent.get_state(config).values
        second = agent.invoke(
            {"messages": [{"role": "user", "content": "What did the prior search find?"}]},
            config,
        )

        tool_messages = [message for message in first["messages"] if message.type == "tool"]
        self.assertEqual(len(tool_messages), 1)
        self.assertIn("person-frame:0", tool_messages[0].content)
        self.assertGreater(len(second["messages"]), len(first["messages"]))
        self.assertIn("A person was indexed", answer)
        self.assertIn("prior search", second["messages"][-1].content)


if __name__ == "__main__":
    unittest.main()
