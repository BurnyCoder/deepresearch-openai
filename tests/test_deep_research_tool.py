from __future__ import annotations

from types import SimpleNamespace

import pytest

from deep_research_tool import (
    DEFAULT_MODEL,
    build_tools,
    deep_research,
    extract_source_metadata,
    extract_source_metadata_from_text,
    load_dotenv,
    make_research_prompt,
    retrieve_deep_research_response,
)


class FakeResponses:
    def __init__(self) -> None:
        self.create_calls = []
        self.retrieve_calls = []

    def create(self, **kwargs):
        self.create_calls.append(kwargs)
        return SimpleNamespace(
            id="resp_123",
            status="completed",
            model=kwargs["model"],
            output_text="Cats sleep 12-16 hours per day. [1]",
            output=[
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Cats sleep 12-16 hours per day. [1]",
                            "annotations": [
                                {
                                    "title": "Cat Behavior",
                                    "url": "https://example.test/cats",
                                    "start_index": 35,
                                    "end_index": 38,
                                }
                            ],
                        }
                    ],
                }
            ],
        )

    def retrieve(self, response_id):
        self.retrieve_calls.append(response_id)
        return SimpleNamespace(
            id=response_id,
            status="completed",
            model=DEFAULT_MODEL,
            output_text="Retrieved answer",
            output=[],
        )


class FakeClient:
    def __init__(self) -> None:
        self.responses = FakeResponses()


def test_build_tools_includes_web_search_file_search_and_code_interpreter():
    tools = build_tools([" vs_abc ", "", "vs_def"])

    assert tools == [
        {"type": "web_search_preview"},
        {"type": "file_search", "vector_store_ids": ["vs_abc", "vs_def"]},
        {"type": "code_interpreter", "container": {"type": "auto"}},
    ]


def test_build_tools_can_disable_code_interpreter():
    assert build_tools(include_code_interpreter=False) == [
        {"type": "web_search_preview"}
    ]


def test_deep_research_uses_responses_create_payload():
    client = FakeClient()

    result = deep_research(
        "Why do cats purr?",
        vector_store_ids=["vs_123"],
        max_tool_calls=4,
        client=client,
    )

    assert result["id"] == "resp_123"
    assert result["status"] == "completed"
    assert result["output_text"].startswith("Cats sleep")
    assert result["sources"] == [
        {
            "title": "Cat Behavior",
            "url": "https://example.test/cats",
            "start_index": 35,
            "end_index": 38,
        }
    ]

    assert client.responses.create_calls == [
        {
            "model": DEFAULT_MODEL,
            "input": make_research_prompt("Why do cats purr?"),
            "background": True,
            "tools": [
                {"type": "web_search_preview"},
                {"type": "file_search", "vector_store_ids": ["vs_123"]},
                {"type": "code_interpreter", "container": {"type": "auto"}},
            ],
            "max_tool_calls": 4,
        }
    ]


def test_deep_research_rejects_empty_question():
    with pytest.raises(ValueError, match="question"):
        deep_research("   ", client=FakeClient())


def test_load_dotenv_sets_openai_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY='sk-test'\n", encoding="utf-8")

    load_dotenv(env_file)

    assert __import__("os").environ["OPENAI_API_KEY"] == "sk-test"


def test_retrieve_deep_research_response_fetches_existing_response():
    client = FakeClient()

    result = retrieve_deep_research_response(" resp_456 ", client=client)

    assert result["id"] == "resp_456"
    assert result["status"] == "completed"
    assert result["output_text"] == "Retrieved answer"
    assert client.responses.retrieve_calls == ["resp_456"]


def test_extract_source_metadata_deduplicates_annotations():
    response = {
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "annotations": [
                            {"title": "A", "url": "https://example.test/a"},
                            {"title": "A", "url": "https://example.test/a"},
                            {"filename": "paper.pdf", "file_id": "file_123"},
                        ]
                    }
                ],
            }
        ]
    }

    assert extract_source_metadata(response) == [
        {"title": "A", "url": "https://example.test/a"},
        {"file_id": "file_123", "filename": "paper.pdf"},
    ]


def test_extract_source_metadata_from_text_parses_sources_section():
    output_text = """Answer text.

**Sources:**

1. **"Cat Body Temperature Guide."** Supertails (Sep. 4, 2025). (URL: *supertails.com/cats*)

2. **Levy et al. "Reference interval."** Journal of Feline Medicine. (DOI: 10.1177/1098612X15582081)
"""

    assert extract_source_metadata_from_text(output_text) == [
        {
            "source_number": 1,
            "metadata_text": '**"Cat Body Temperature Guide."** Supertails (Sep. 4, 2025). (URL: *supertails.com/cats*)',
            "title": '"Cat Body Temperature Guide."',
            "url": "supertails.com/cats",
        },
        {
            "source_number": 2,
            "metadata_text": '**Levy et al. "Reference interval."** Journal of Feline Medicine. (DOI: 10.1177/1098612X15582081)',
            "title": 'Levy et al. "Reference interval."',
            "doi": "10.1177/1098612X15582081",
        },
    ]
