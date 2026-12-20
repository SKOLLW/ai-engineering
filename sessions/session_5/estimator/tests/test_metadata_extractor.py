"""MetadataExtractor: network-free, with a fake LLM wrapper."""

from __future__ import annotations

from app.services.metadata_extractor import MetadataExtractor
from app.sessions import ProjectMetadata


class FakeWrapper:
    def __init__(self, returns: ProjectMetadata) -> None:
        self.returns = returns
        self.kwargs: dict = {}

    def complete_structured(self, **kwargs):
        self.kwargs = kwargs
        return self.returns, {"latency_ms": 5}


def test_extract_calls_wrapper_with_the_cheap_model_and_returns_instance():
    expected = ProjectMetadata(project_name="BookFlow")
    wrapper = FakeWrapper(expected)
    extractor = MetadataExtractor(wrapper, "gpt-4o-mini")

    result = extractor.extract(ProjectMetadata(), "We build BookFlow", "Estimate: 1 EUR")

    assert result is expected
    assert wrapper.kwargs["response_model"] is ProjectMetadata
    assert wrapper.kwargs["model_override"] == "gpt-4o-mini"
    assert wrapper.kwargs["max_tokens"] == 800
    assert wrapper.kwargs["max_retries"] == 2
    assert "We build BookFlow" in wrapper.kwargs["user_message"]
    assert "do not estimate" in wrapper.kwargs["system_prompt"].lower()
