# Agent_from_Scratch

A tiny tool-calling AI agent built without an agent framework. It talks to any
OpenAI-compatible chat completions endpoint (shown here with a local
`llama.cpp` server running Qwen4), sends tool definitions in the standard
`tools` field, executes requested tools in Python, and loops until the model
gives a final text answer.

## How it works

```
User query
   │
   ▼
Build messages (system prompt + user query)
   │
   ▼
Call the LLM with tool schemas ──► text answer? ──► return it
   │
   └─► tool_calls?
           │
           ▼
       Execute tools locally, append results with matching tool_call_ids
           │
           ▼
       Loop with the updated message history
```

## Files

| File | Description |
|---|---|
| `agent.py` | Core loop: message building, native tool calls, execution, history |
| `tools.py` | Tool registry: `calculator` and `get_current_time` |
| `main.py` | Tiny entry point: configures the client/agent and runs one query |
| `tests/test_agent.py` | Offline unit tests for the loop, tool payload, and tools |
| `requirements.txt` | Python dependencies (`openai`, `simpleeval`) |

## Setup

The project has a `uv`-managed virtual environment in `.venv`. To recreate or
install dependencies elsewhere:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run it locally

Start an OpenAI-compatible server, for example `llama.cpp` with the local
Qwen4 model:

```bash
~/llama.cpp/build/bin/llama-server \
  -m ~/models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --alias qwen4-35b-a3b \
  --host 127.0.0.1 --port 8080 \
  -ngl 99 --cpu-moe -c 4096 --no-webui --reasoning off --no-mmproj
```

`llama-server` automatically loads the second GGUF shard from the same
directory. `--cpu-moe` keeps the MoE expert weights in system RAM so the model
fits on a 16 GB GPU; omit it if the full model fits in VRAM.

Then ask a question:

```bash
.venv/bin/python main.py "What is the current UTC time, and what is sqrt(144) + 2**3?"
```

Example output:

```
[You] What is the current UTC time, and what is sqrt(144) + 2**3?

--- Iteration 1 ---
[LLM] requested 2 tool call(s)
  -> get_current_time({})
  <- 2026-12-17 01:23:59 UTC
  -> calculator({"expression":"sqrt(144) + 2**3"})
  <- 20.0

--- Iteration 2 ---
[LLM] The current UTC time is **2026-12-17 01:23:59 UTC**, and **sqrt(144) + 2³ = 20** (since √144 = 12 and 2³ = 8).

[Agent] Final response:
The current UTC time is **2026-12-17 01:23:59 UTC**, and **sqrt(144) + 2³ = 20** (since √144 = 12 and 2³ = 8).
```

### Configuration

`base_url` and `model` live at the top of `main()` in `main.py`.
`OPENAI_BASE_URL` overrides the default base URL if set. Pass the question as a
command-line argument:

```bash
.venv/bin/python main.py "What is 2**10 + sin(pi/4)?"
```

## Tests

The tests use a fake OpenAI client, so they need no server or network access:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Design notes and limitations

- **Native tool calling, no framework.** Tools are sent as an OpenAI-compatible
  `tools` array, and the loop handles the returned `tool_calls`, `tool_call_id`
  values, and `role: "tool"` messages itself. `llama.cpp` translates Qwen4's
  tool-call syntax into this format with its Jinja chat template enabled.
- **Safe-ish calculator.** `tools.py` uses `simpleeval` with only a small
  whitelist of math names and functions exposed; it does not call Python's
  `eval()`. The evaluator stays out of the way of the agent-loop lesson.
- **Two local tools.** The registry is deliberately small: one tool with an
  argument (`calculator`) and one without (`get_current_time`). A real external
  tool follows the same pattern with an HTTP call inside `func`.
- **No memory across queries.** Each `Agent.run()` starts a fresh message list.
- **No streaming, retries, or token accounting.** Those are good next steps.
