import json
from tools import execute_tool, get_tool_definitions


class Agent:
    """A simple tool-calling agent backed by an OpenAI-compatible API."""

    def __init__(
        self,
        client,
        model: str,
        max_iterations: int,
        system_prompt: str,
    ):
        """Initialize the agent.

        Args:
            client: An OpenAI-compatible HTTP client (any base_url works).
            model: The model name to use for completions.
            max_iterations: Maximum number of LLM calls before giving up.
            system_prompt: Instructions given to the LLM at the start.
        """
        self.client = client
        self.model = model
        self.max_iterations = max_iterations
        self.system_prompt = system_prompt

    def _build_messages(self, user_input: str) -> list[dict]:
        """Build the initial message list for a new conversation."""
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_input},
        ]

    @staticmethod
    def _tool_payload(tools: list[dict]) -> list[dict]:
        """Convert the local tool registry into the API's `tools` format.

        Each entry becomes:
            {"type": "function", "function": {name, description, parameters}}
        The Python callable (`func`) is never sent to the model.
        """
        return [
            {"type": "function", "function": tool}
            for tool in get_tool_definitions(tools)
        ]

    def run(self, user_input: str, tools: list[dict], verbose: bool = True) -> str:
        """Run the agent loop for a single user query.

        The loop alternates between calling the LLM and executing tool results
        until the LLM decides to give a final text answer (no more tool calls).

        Args:
            user_input: The user's question or instruction.
            tools: Tool definitions the LLM can call.
            verbose: Print iteration progress and tool calls to stdout.

        Returns:
            The agent's final text response.
        """
        messages = self._build_messages(user_input)
        tool_payload = self._tool_payload(tools)

        for iteration in range(1, self.max_iterations + 1):
            if verbose:
                print(f"\n--- Iteration {iteration} ---")

            # --- Step 1: Call the LLM ---
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tool_payload,
                temperature=0.0,  # Deterministic tool selection
            )
            assistant_msg = response.choices[0].message
            assistant_text = (assistant_msg.content or "").strip()
            tool_calls = assistant_msg.tool_calls or []

            if verbose:
                if tool_calls:
                    print(f"[LLM] requested {len(tool_calls)} tool call(s)")
                else:
                    print(f"[LLM] {assistant_text or '(empty response)'}")

            # --- Step 2: No tool calls → final answer ---
            if not tool_calls:
                if verbose:
                    print("\n[Agent] Final response:")
                    print(assistant_text)
                return assistant_text

            # --- Step 3: Execute the tool calls ---
            # The assistant message must be recorded before the tool results,
            # and each tool result must reference the matching tool_call_id.
            messages.append({
                "role": "assistant",
                "content": assistant_msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            })

            for tc in tool_calls:
                tool_name = tc.function.name
                raw_arguments = tc.function.arguments or "{}"

                if verbose:
                    print(f"  -> {tool_name}({raw_arguments})")

                try:
                    arguments = json.loads(raw_arguments)
                except json.JSONDecodeError as exc:
                    result = f"Error: invalid JSON arguments: {exc}"
                else:
                    if not isinstance(arguments, dict):
                        result = "Error: arguments must be a JSON object"
                    else:
                        result = execute_tool(tool_name, arguments)

                if verbose:
                    print(f"  <- {result}")

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

        # If we hit max iterations without a final answer
        return (
            f"[Agent] Stopped after {self.max_iterations} iterations. "
            "Could not produce a final response."
        )
