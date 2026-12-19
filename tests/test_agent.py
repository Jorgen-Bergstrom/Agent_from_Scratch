"""Offline tests for the agent loop, tool payload, and tools.

Run with:
    python -m unittest discover -s tests -v
"""

import unittest

from agent import Agent
from tools import TOOLS, execute_tool, get_tool_definitions

TEST_SYSTEM_PROMPT = "You are a helpful test assistant."


class FakeFunction:
    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments


class FakeToolCall:
    def __init__(self, call_id: str, name: str, arguments: str):
        self.id = call_id
        self.type = "function"
        self.function = FakeFunction(name, arguments)


class FakeMessage:
    def __init__(self, content: str = "", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []


class FakeChoice:
    def __init__(self, message: FakeMessage):
        self.message = message


class FakeResponse:
    def __init__(self, message: FakeMessage):
        self.choices = [FakeChoice(message)]


class FakeCompletions:
    def __init__(self, messages: list[FakeMessage]):
        self.messages = list(messages)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append({
            "messages": [dict(m) for m in kwargs["messages"]],
            "tools": kwargs.get("tools"),
            "temperature": kwargs.get("temperature"),
        })
        return FakeResponse(self.messages.pop(0))


class FakeClient:
    def __init__(self, messages: list[FakeMessage]):
        self.chat = type("Chat", (), {})()
        self.chat.completions = FakeCompletions(messages)


class ToolTests(unittest.TestCase):
    def test_tool_definitions_omit_callable(self):
        definitions = get_tool_definitions(TOOLS)
        self.assertTrue(definitions)
        for definition in definitions:
            self.assertNotIn("func", definition)
            self.assertIn("name", definition)
            self.assertIn("parameters", definition)

    def test_agent_wraps_tools_for_api(self):
        payload = Agent._tool_payload(TOOLS)
        self.assertEqual(payload[0]["type"], "function")
        self.assertIn("name", payload[0]["function"])
        self.assertNotIn("func", payload[0]["function"])

    def test_calculator_basic(self):
        self.assertEqual(execute_tool("calculator", {"expression": "2**10"}), "1024")

    def test_calculator_math_functions(self):
        result = float(execute_tool("calculator", {"expression": "sqrt(144) + sin(0)"}))
        self.assertEqual(result, 12.0)

    def test_calculator_rejects_code_execution(self):
        result = execute_tool(
            "calculator", {"expression": "__import__('os').system('echo pwned')"}
        )
        self.assertTrue(result.startswith("Error:"))
        self.assertIn("__import__", result)

    def test_calculator_rejects_attribute_escape(self):
        result = execute_tool(
            "calculator", {"expression": "().__class__.__bases__[0].__subclasses__()"}
        )
        self.assertTrue(result.startswith("Error:"))

    def test_unknown_tool(self):
        result = execute_tool("nope", {})
        self.assertEqual(result, "Error: unknown tool 'nope'")

    def test_bad_arguments(self):
        result = execute_tool("calculator", {"expression": "1+1", "extra": 1})
        self.assertTrue(result.startswith("Error: invalid arguments"))


class AgentLoopTests(unittest.TestCase):
    def test_executes_tool_then_answers(self):
        call = FakeToolCall("call_1", "calculator", '{"expression": "6 * 7"}')
        client = FakeClient([
            FakeMessage(tool_calls=[call]),
            FakeMessage(content="The answer is 42."),
        ])
        agent = Agent(
            client=client,
            model="fake",
            max_iterations=5,
            system_prompt=TEST_SYSTEM_PROMPT,
        )
        result = agent.run("What is 6*7?", TOOLS, verbose=False)

        self.assertEqual(result, "The answer is 42.")
        self.assertEqual(len(client.chat.completions.calls), 2)

        first_call = client.chat.completions.calls[0]
        self.assertTrue(first_call["tools"])
        self.assertEqual(first_call["temperature"], 0.0)

        # Second LLM call must include:
        # system, user, assistant(tool_calls), tool(result).
        messages = client.chat.completions.calls[1]["messages"]
        self.assertEqual(
            [m["role"] for m in messages],
            ["system", "user", "assistant", "tool"],
        )
        self.assertEqual(messages[2]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(messages[3]["tool_call_id"], "call_1")
        self.assertEqual(messages[3]["content"], "42")

    def test_multiple_tool_calls_get_matching_results(self):
        calls = [
            FakeToolCall("call_a", "calculator", '{"expression": "1+1"}'),
            FakeToolCall("call_b", "calculator", '{"expression": "2+2"}'),
        ]
        client = FakeClient([
            FakeMessage(tool_calls=calls),
            FakeMessage(content="Two and four."),
        ])
        agent = Agent(
            client=client,
            model="fake",
            max_iterations=5,
            system_prompt=TEST_SYSTEM_PROMPT,
        )
        result = agent.run("Add pairs", TOOLS, verbose=False)

        self.assertEqual(result, "Two and four.")
        messages = client.chat.completions.calls[1]["messages"]
        self.assertEqual(
            [m["role"] for m in messages],
            ["system", "user", "assistant", "tool", "tool"],
        )
        self.assertEqual(messages[3]["tool_call_id"], "call_a")
        self.assertEqual(messages[3]["content"], "2")
        self.assertEqual(messages[4]["tool_call_id"], "call_b")
        self.assertEqual(messages[4]["content"], "4")

    def test_invalid_json_arguments_are_reported_to_model(self):
        call = FakeToolCall("call_1", "calculator", "{not valid json")
        client = FakeClient([
            FakeMessage(tool_calls=[call]),
            FakeMessage(content="I could not run that tool."),
        ])
        agent = Agent(
            client=client,
            model="fake",
            max_iterations=5,
            system_prompt=TEST_SYSTEM_PROMPT,
        )
        result = agent.run("Calculate", TOOLS, verbose=False)

        self.assertEqual(result, "I could not run that tool.")
        messages = client.chat.completions.calls[1]["messages"]
        self.assertTrue(messages[3]["content"].startswith("Error: invalid JSON arguments"))

    def test_max_iterations(self):
        call = FakeToolCall("call_1", "get_current_time", "{}")
        client = FakeClient([
            FakeMessage(tool_calls=[call]),
            FakeMessage(tool_calls=[call]),
        ])
        agent = Agent(
            client=client,
            model="fake",
            max_iterations=2,
            system_prompt=TEST_SYSTEM_PROMPT,
        )
        result = agent.run("What time is it?", TOOLS, verbose=False)
        self.assertIn("Stopped after 2 iterations", result)


if __name__ == "__main__":
    unittest.main()
