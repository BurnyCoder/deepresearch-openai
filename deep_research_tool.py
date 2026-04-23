"""OpenAI Deep Research tool for agent workflows.

The public entrypoint is ``deep_research``. It is intentionally small: the
tool delegates browsing, retrieval, and analysis to the OpenAI Responses API
using the deep research model and OpenAI-hosted tools.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
import sys
import time
from collections.abc import Sequence
from typing import Any


DEFAULT_MODEL = "o3-deep-research"
DEFAULT_TIMEOUT_SECONDS = 3600
BACKGROUND_STATUSES = {"queued", "in_progress"}


TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "name": "deep_research",
    "description": (
        "Run a deep research task for any user question using OpenAI's "
        "Responses API, web search, optional vector-store file search, and "
        "code interpreter."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The user's research question. Any topic is allowed.",
            },
            "vector_store_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional OpenAI vector store IDs for file_search.",
            },
            "max_tool_calls": {
                "type": "integer",
                "minimum": 1,
                "description": "Optional cap on web/file/code tool calls.",
            },
        },
        "required": ["question"],
        "additionalProperties": False,
    },
}


def make_research_prompt(question: str) -> str:
    """Turn a user question into a fully formed deep-research prompt."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("question must not be empty")

    return f"""
Research this user question:
{cleaned_question}

Do:
- Answer the user's exact question, regardless of domain.
- Include specific figures, trends, statistics, dates, and measurable outcomes
  whenever they are available and relevant.
- Prioritize reliable, up-to-date sources: primary sources, peer-reviewed
  research, official organizations, regulators, standards bodies, company
  filings, or reputable reporting when primary sources are unavailable.
- Include inline citations for factual claims that rely on sources.
- Return source metadata for every cited source, including title, URL, publisher
  or organization, publication date or accessed date when available, and why the
  source matters.
- Separate established facts from uncertainty, estimates, or disagreement in
  the source base.

Be analytical, avoid generalities, and make the answer useful for decision
making.
""".strip()


def build_tools(
    vector_store_ids: Sequence[str] | None = None,
    *,
    include_code_interpreter: bool = True,
) -> list[dict[str, Any]]:
    """Build the OpenAI-hosted tool list for deep research."""
    tools: list[dict[str, Any]] = [{"type": "web_search_preview"}]

    cleaned_vector_store_ids = [
        vector_store_id.strip()
        for vector_store_id in vector_store_ids or []
        if vector_store_id.strip()
    ]
    if cleaned_vector_store_ids:
        tools.append(
            {
                "type": "file_search",
                "vector_store_ids": cleaned_vector_store_ids,
            }
        )

    if include_code_interpreter:
        tools.append(
            {
                "type": "code_interpreter",
                "container": {"type": "auto"},
            }
        )

    return tools


def create_openai_client():
    """Create the OpenAI client exactly where the live API is needed."""
    from openai import OpenAI

    load_dotenv()
    return OpenAI(timeout=DEFAULT_TIMEOUT_SECONDS)


def load_dotenv(path: str | Path = ".env") -> None:
    """Load OPENAI_API_KEY from a simple local .env file when not already set."""
    if os.environ.get("OPENAI_API_KEY"):
        return

    env_path = Path(path)
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        if key.strip() != "OPENAI_API_KEY":
            continue
        os.environ["OPENAI_API_KEY"] = value.strip().strip("'\"")
        return


def deep_research(
    question: str,
    *,
    vector_store_ids: Sequence[str] | None = None,
    max_tool_calls: int | None = None,
    model: str = DEFAULT_MODEL,
    client: Any | None = None,
    include_code_interpreter: bool = True,
    wait: bool = False,
    poll_interval_seconds: int = 10,
    max_wait_seconds: int | None = None,
) -> dict[str, Any]:
    """Run an OpenAI deep research task and return an agent-friendly result.

    ``client`` exists for tests and agent hosts that already manage a configured
    OpenAI client. When omitted, this function creates ``OpenAI(timeout=3600)``.
    """
    if max_tool_calls is not None and max_tool_calls < 1:
        raise ValueError("max_tool_calls must be at least 1")
    if poll_interval_seconds < 1:
        raise ValueError("poll_interval_seconds must be at least 1")

    input_text = make_research_prompt(question)
    tools = build_tools(
        vector_store_ids,
        include_code_interpreter=include_code_interpreter,
    )
    openai_client = client or create_openai_client()

    create_kwargs: dict[str, Any] = {
        "model": model,
        "input": input_text,
        "background": True,
        "tools": tools,
    }
    if max_tool_calls is not None:
        create_kwargs["max_tool_calls"] = max_tool_calls

    response = openai_client.responses.create(**create_kwargs)

    if wait:
        response = wait_for_response(
            openai_client,
            response,
            poll_interval_seconds=poll_interval_seconds,
            max_wait_seconds=max_wait_seconds,
        )

    return serialize_response(response)


def retrieve_deep_research_response(
    response_id: str,
    *,
    client: Any | None = None,
    wait: bool = False,
    poll_interval_seconds: int = 10,
    max_wait_seconds: int | None = None,
) -> dict[str, Any]:
    """Retrieve, and optionally poll, an existing background response."""
    cleaned_response_id = response_id.strip()
    if not cleaned_response_id:
        raise ValueError("response_id must not be empty")
    if poll_interval_seconds < 1:
        raise ValueError("poll_interval_seconds must be at least 1")

    openai_client = client or create_openai_client()
    response = openai_client.responses.retrieve(cleaned_response_id)

    if wait:
        response = wait_for_response(
            openai_client,
            response,
            poll_interval_seconds=poll_interval_seconds,
            max_wait_seconds=max_wait_seconds,
        )

    return serialize_response(response)


def wait_for_response(
    client: Any,
    response: Any,
    *,
    poll_interval_seconds: int = 10,
    max_wait_seconds: int | None = None,
) -> Any:
    """Poll a background response until it reaches a terminal status."""
    started_at = time.monotonic()
    current = response

    while get_value(current, "status") in BACKGROUND_STATUSES:
        elapsed_seconds = time.monotonic() - started_at
        if max_wait_seconds is not None and elapsed_seconds >= max_wait_seconds:
            return current
        time.sleep(poll_interval_seconds)
        current = client.responses.retrieve(get_value(current, "id"))

    return current


def serialize_response(response: Any) -> dict[str, Any]:
    """Convert an OpenAI response object into stable data for an agent."""
    output_text = get_value(response, "output_text", "") or ""
    sources = extract_source_metadata(response)
    if not sources:
        sources = extract_source_metadata_from_text(output_text)

    return {
        "id": get_value(response, "id"),
        "status": get_value(response, "status"),
        "model": get_value(response, "model"),
        "output_text": output_text,
        "sources": sources,
    }


def extract_source_metadata(response: Any) -> list[dict[str, Any]]:
    """Extract citation annotations from Responses API message output."""
    sources: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any, Any]] = set()

    for item in ensure_list(get_value(response, "output", [])):
        if get_value(item, "type") != "message":
            continue
        for content in ensure_list(get_value(item, "content", [])):
            for annotation in ensure_list(get_value(content, "annotations", [])):
                source = {
                    "title": get_value(annotation, "title"),
                    "url": get_value(annotation, "url"),
                    "file_id": get_value(annotation, "file_id"),
                    "filename": get_value(annotation, "filename"),
                    "start_index": get_value(annotation, "start_index"),
                    "end_index": get_value(annotation, "end_index"),
                }
                key = (source["url"], source["file_id"], source["title"])
                if key in seen:
                    continue
                seen.add(key)
                sources.append({k: v for k, v in source.items() if v is not None})

    return sources


def extract_source_metadata_from_text(output_text: str) -> list[dict[str, Any]]:
    """Fallback parser for model-written source lists."""
    sources_heading = re.search(r"(?im)^\s*\**sources:\**\s*$", output_text)
    if not sources_heading:
        return []

    sources_text = output_text[sources_heading.end() :].strip()
    if not sources_text:
        return []

    parts = re.split(r"(?m)^\s*(\d+)\.\s+", sources_text)
    sources: list[dict[str, Any]] = []

    for index in range(1, len(parts), 2):
        source_number = int(parts[index])
        raw_text = parts[index + 1].strip()
        if not raw_text:
            continue

        source: dict[str, Any] = {
            "source_number": source_number,
            "metadata_text": raw_text,
        }

        title_match = re.search(r"\*\*(.+?)\*\*", raw_text, flags=re.DOTALL)
        if title_match:
            source["title"] = " ".join(title_match.group(1).split())

        url_match = re.search(r"https?://[^\s)*]+", raw_text)
        if not url_match:
            url_match = re.search(r"\bURL:\s*\*?([^)*\s]+)", raw_text, flags=re.IGNORECASE)
        if url_match:
            source["url"] = url_match.group(0 if url_match.lastindex is None else 1).rstrip(".")

        doi_match = re.search(r"\bDOI:\s*([^\s)]+)", raw_text, flags=re.IGNORECASE)
        if doi_match:
            source["doi"] = doi_match.group(1).rstrip(".")

        sources.append(source)

    return sources


def get_value(value: Any, name: str, default: Any = None) -> Any:
    """Read from dict-like or SDK object-like values."""
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def ensure_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return list(value) if isinstance(value, tuple) else []


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run OpenAI deep research for any user question.",
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="Research question. If omitted, stdin is used unless --response-id is set.",
    )
    parser.add_argument(
        "--response-id",
        help="Retrieve an existing background response instead of starting a new one.",
    )
    parser.add_argument(
        "--vector-store-id",
        action="append",
        default=[],
        help="OpenAI vector store ID to include via file_search. Repeat as needed.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Deep research model. Default: {DEFAULT_MODEL}.",
    )
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        help="Optional cap on web/file/code tool calls to limit cost and latency.",
    )
    parser.add_argument(
        "--no-code-interpreter",
        action="store_true",
        help="Disable the code_interpreter tool.",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Poll until the background response reaches a terminal status.",
    )
    parser.add_argument(
        "--poll-interval-seconds",
        type=int,
        default=10,
        help="Polling interval when --wait is used. Default: 10.",
    )
    parser.add_argument(
        "--max-wait-seconds",
        type=int,
        help="Stop polling after this many seconds and print the current status.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full JSON result instead of only answer text/status.",
    )
    return parser.parse_args(argv)


def read_question(args: argparse.Namespace) -> str:
    if args.response_id:
        return ""
    if args.question:
        return " ".join(args.question).strip()
    if not sys.stdin.isatty():
        return sys.stdin.read().strip()
    return input("Research question: ").strip()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    if args.response_id:
        result = retrieve_deep_research_response(
            args.response_id,
            wait=args.wait,
            poll_interval_seconds=args.poll_interval_seconds,
            max_wait_seconds=args.max_wait_seconds,
        )
    else:
        result = deep_research(
            read_question(args),
            vector_store_ids=args.vector_store_id,
            max_tool_calls=args.max_tool_calls,
            model=args.model,
            include_code_interpreter=not args.no_code_interpreter,
            wait=args.wait,
            poll_interval_seconds=args.poll_interval_seconds,
            max_wait_seconds=args.max_wait_seconds,
        )

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if result["output_text"]:
        print(result["output_text"])
        return 0

    print(
        "Deep research request started in the background.\n"
        f"response_id: {result['id']}\n"
        f"status: {result['status']}\n"
        "Use --response-id with --wait to poll this response for the final answer."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
