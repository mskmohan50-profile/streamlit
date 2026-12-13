"""Structured output retries, fallback model and typed failures."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

from talent_scout.providers.structured import StructuredInvoker, StructuredOutputError


class Answer(BaseModel):
    value: str


class FakeStructured:
    def __init__(self, outputs: list[Any]) -> None:
        self.outputs = list(outputs)
        self.calls: list[list[Any]] = []

    def invoke(self, messages: list[Any]) -> Any:
        self.calls.append(list(messages))
        item = self.outputs.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeModel:
    def __init__(self, outputs: list[Any]) -> None:
        self.structured = FakeStructured(outputs)
        self.with_structured_calls = 0

    def with_structured_output(self, schema: type[BaseModel], include_raw: bool = False):
        assert include_raw is True
        self.with_structured_calls += 1
        return self.structured


def _raw_result(parsed: Any, *, error: str | None = None) -> dict[str, Any]:
    return {"parsed": parsed, "raw": None, "parsing_error": error}


def test_success_on_first_attempt() -> None:
    model = FakeModel([_raw_result(Answer(value="ok"))])
    invoker = StructuredInvoker(model)
    result = invoker.invoke(Answer, system="s", user="u")
    assert result.value == "ok"
    assert invoker.last_calls == 1


def test_retry_after_parsing_error() -> None:
    model = FakeModel([_raw_result(None, error="bad json"), _raw_result(Answer(value="fixed"))])
    invoker = StructuredInvoker(model, attempts_per_model=2)
    result = invoker.invoke(Answer, system="s", user="u")
    assert result.value == "fixed"
    assert invoker.last_calls == 2
    # The retry prompt should include the validation error.
    second_messages = model.structured.calls[1]
    assert any("failed schema validation" in str(message.content) for message in second_messages)


def test_retry_after_exception() -> None:
    model = FakeModel([RuntimeError("boom"), _raw_result(Answer(value="ok"))])
    invoker = StructuredInvoker(model, attempts_per_model=2)
    assert invoker.invoke(Answer, system="s", user="u").value == "ok"
    assert invoker.last_calls == 2


def test_falls_back_to_second_model() -> None:
    primary = FakeModel([_raw_result(None, error="bad"), _raw_result(None, error="bad")])
    fallback = FakeModel([_raw_result(Answer(value="fallback"))])
    invoker = StructuredInvoker(primary, fallback, attempts_per_model=2)
    result = invoker.invoke(Answer, system="s", user="u")
    assert result.value == "fallback"
    assert primary.with_structured_calls == 1
    assert fallback.with_structured_calls == 1


def test_raises_typed_error_when_everything_fails() -> None:
    model = FakeModel([_raw_result(None, error="bad"), _raw_result(None, error="still bad")])
    invoker = StructuredInvoker(model, attempts_per_model=2)
    with pytest.raises(StructuredOutputError) as excinfo:
        invoker.invoke(Answer, system="s", user="u")
    assert excinfo.value.schema == "Answer"
    assert "still bad" in str(excinfo.value)
    assert invoker.last_calls == 2


def test_accepts_a_direct_model_instance() -> None:
    model = FakeModel([Answer(value="direct")])
    invoker = StructuredInvoker(model)
    assert invoker.invoke(Answer, system="s", user="u").value == "direct"


def test_structured_wrapper_is_cached_per_schema() -> None:
    model = FakeModel([_raw_result(Answer(value="a")), _raw_result(Answer(value="b"))])
    invoker = StructuredInvoker(model)
    invoker.invoke(Answer, system="s", user="u")
    invoker.invoke(Answer, system="s", user="u")
    assert model.with_structured_calls == 1
