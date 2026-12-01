from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from src.generator import Generator
from src.utils import OPENROUTER_BASE_URL, get_llm_config

@pytest.fixture
def generator():
    return Generator(api_key="fake_key")

def test_get_prompt_without_context(generator):
    prompt = generator._get_prompt("What is RAG?", context=None)

    print(f"Prompt: {prompt}")
    assert "<question>What is RAG?</question>" in prompt
    assert "<documents>" not in prompt

def test_get_prompt_with_context(generator):
    context = [
        {"chunk_id": "doc1:chunk0", "chunk_text": "RAG is retrieval-augmented generation.", "metadata": {"title": "RAG", "authors": ["John Doe"], "year": 2025}},
        {"chunk_id": "doc2:chunk1", "chunk_text": "It combines search with LLMs.", "metadata": {"title": "LLMs", "authors": ["Jane Doe"], "year": 2025}},
    ]

    prompt = generator._get_prompt("What is RAG?", context=context)

    print(f"Prompt: {prompt}")
    assert "<question>What is RAG?</question>" in prompt
    assert "<documents>" in prompt
    assert '<document id="doc1:chunk0">' in prompt
    assert '<title>RAG</title>' in prompt
    assert '<authors>John Doe</authors>' in prompt
    assert '<year>2025</year>' in prompt
    assert '<content>RAG is retrieval-augmented generation.</content>' in prompt
    assert '<document id="doc2:chunk1">' in prompt
    assert '<title>LLMs</title>' in prompt
    assert '<authors>Jane Doe</authors>' in prompt
    assert '<year>2025</year>' in prompt
    assert '<content>It combines search with LLMs.</content>' in prompt


def test_openrouter_key_auto_sets_base_url():
    gen = Generator(api_key="sk-or-v1-test-key")
    assert gen.is_openrouter is True
    assert gen.base_url == OPENROUTER_BASE_URL


def test_openrouter_generate_uses_chat_completions():
    gen = Generator(api_key="sk-or-v1-test-key")
    mock_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="RAG combines search and generation."))]
    )
    gen.client = MagicMock()
    gen.client.chat.completions.create.return_value = mock_response

    answer = gen.generate("What is RAG?", context=None, model="openrouter/free")
    assert answer == "RAG combines search and generation."
    call_kwargs = gen.client.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "openrouter/free"

    gen.generate("What is RAG?", context=None, model="gpt-4o-mini")
    normalized_kwargs = gen.client.chat.completions.create.call_args.kwargs
    assert normalized_kwargs["model"] == "openai/gpt-4o-mini"


def test_get_llm_config_prefers_openrouter(monkeypatch):
    monkeypatch.setattr("src.utils.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-abc")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-xyz")

    api_key, base_url = get_llm_config()
    assert api_key == "sk-or-v1-abc"
    assert base_url == OPENROUTER_BASE_URL
