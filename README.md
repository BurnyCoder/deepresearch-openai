# Deep Research OpenAI Tool

A small Python tool an agent can call to run OpenAI Deep Research on any user
question. It uses only the OpenAI Responses API with OpenAI-hosted tools:

- `web_search_preview`
- optional `file_search` with your OpenAI vector store IDs
- `code_interpreter` with an auto container

The live API call follows the OpenAI deep research guide pattern:

```python
from openai import OpenAI

client = OpenAI(timeout=3600)
response = client.responses.create(
    model="o3-deep-research",
    input=input_text,
    background=True,
    tools=[
        {"type": "web_search_preview"},
        {
            "type": "file_search",
            "vector_store_ids": ["vs_your_vector_store_id"],
        },
        {
            "type": "code_interpreter",
            "container": {"type": "auto"},
        },
    ],
)
```

## Install

```bash
python -m pip install -r requirements.txt
```

Set your API key in the shell, not in source code:

```bash
export OPENAI_API_KEY="sk-..."
```

For local development, the CLI also reads `OPENAI_API_KEY=...` from a `.env`
file in this directory. `.env` is ignored by git.

## Use As A CLI

Start a background deep research job:

```bash
python deep_research_tool.py "Research the economic impact of semaglutide on global healthcare systems."
```

Retrieve an existing background job:

```bash
python deep_research_tool.py --response-id resp_123 --wait
```

Poll for the final answer:

```bash
python deep_research_tool.py --wait "Why do cats purr?"
```

Include private OpenAI vector stores through file search:

```bash
python deep_research_tool.py \
  --vector-store-id vs_your_store_1 \
  --vector-store-id vs_your_store_2 \
  --wait \
  "Compare the internal product notes with current market data."
```

Limit tool calls to control latency and cost:

```bash
python deep_research_tool.py --max-tool-calls 8 --wait "What are the main open questions in room-temperature superconductivity?"
```

Print structured JSON for an agent host:

```bash
python deep_research_tool.py --json --wait "What changed in global solar deployment over the last 5 years?"
```

## Use As An Agent Tool

```python
from deep_research_tool import TOOL_SCHEMA, deep_research


def call_tool(name: str, arguments: dict):
    if name == "deep_research":
        return deep_research(**arguments, wait=True)
    raise ValueError(f"unknown tool: {name}")
```

`TOOL_SCHEMA` describes the callable shape for agent frameworks. The returned
dictionary contains:

- `id`: OpenAI response ID
- `status`: response status
- `model`: model name
- `output_text`: final answer text when available
- `sources`: citation metadata extracted from response annotations

## Notes

Deep research jobs can take several minutes. Background mode is enabled by
default, so the first response may only contain an ID and status. Use `--wait`
when you want this script to poll until the response is complete.
