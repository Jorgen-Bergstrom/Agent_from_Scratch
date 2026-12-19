import os
import sys
from openai import OpenAI
from agent import Agent
from tools import TOOLS

def main():
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python main.py "<question>"')

    base_url = os.environ.get("OPENAI_BASE_URL", "http://localhost:8080/v1")
    model = "qwen4-35b-a3b"
    max_iterations = 10
    system_prompt = (
        "You are a helpful assistant with access to tools. "
        "Use the available tools when you need to calculate something "
        "or look up the current time. When you have enough information "
        "to answer the user's question, respond concisely and directly."
    )

    client = OpenAI(base_url=base_url, api_key="sk-not-needed")
    agent = Agent(
        client=client,
        model=model,
        max_iterations=max_iterations,
        system_prompt=system_prompt,
    )

    query = " ".join(sys.argv[1:])
    print(f"[You] {query}")
    agent.run(user_input=query, tools=TOOLS)


if __name__ == "__main__":
    main()
