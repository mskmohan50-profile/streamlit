"""Provider-agnostic structured output with retries and a fallback model.

`with_structured_output` still occasionally returns None or invalid JSON when a
provider has a bad day. This wrapper retries with the validation error, then
optionally tries a second model, and raises a typed error so callers can fall
back to deterministic behaviour instead of crashing the graph.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    def __init__(self, schema: str, message: str) -> None:
        super().__init__(f"{schema}: {message}")
        self.schema = schema


class StructuredInvoker:
    def __init__(self, primary, fallback=None, *, attempts_per_model: int = 2) -> None:
        self.primary = primary
        self.fallback = fallback
        self.attempts_per_model = max(1, attempts_per_model)
        self._local = threading.local()
        self._cache: dict[tuple[int, type], Any] = {}
        self._lock = threading.Lock()

    def _structured(self, model, schema: type[T]):
        key = (id(model), schema)
        with self._lock:
            if key not in self._cache:
                self._cache[key] = model.with_structured_output(schema, include_raw=True)
            return self._cache[key]

    def invoke(self, schema: type[T], *, system: str, user: str) -> T:
        self._local.calls = 0
        errors: list[str] = []
        models = [m for m in (self.primary, self.fallback) if m is not None]
        for model in models:
            messages: list[Any] = [SystemMessage(content=system), HumanMessage(content=user)]
            for attempt in range(self.attempts_per_model):
                self._local.calls = getattr(self._local, "calls", 0) + 1
                try:
                    runnable = self._structured(model, schema)
                    result = runnable.invoke(messages)
                    parsed: T | None = None
                    error: str | None = None
                    raw: Any = None
                    if isinstance(result, dict):
                        parsed = result.get("parsed")
                        error = (
                            str(result.get("parsing_error"))
                            if result.get("parsing_error")
                            else None
                        )
                        raw = result.get("raw")
                    elif isinstance(result, schema):
                        parsed = result
                    else:
                        parsed = result  # some providers return the model directly

                    if isinstance(parsed, schema):
                        return parsed
                    detail = error or f"empty/invalid structured response ({type(parsed).__name__})"
                    errors.append(detail)
                    logger.warning(
                        "Structured output %s failed on attempt %s: %s",
                        schema.__name__,
                        attempt + 1,
                        detail,
                    )
                    if attempt + 1 < self.attempts_per_model:
                        raw_text = getattr(raw, "content", raw)
                        messages.append(
                            HumanMessage(
                                content=(
                                    "Your previous response failed schema validation. "
                                    f"Error: {detail}. "
                                    f"Previous response: {str(raw_text)[:1500]}. "
                                    "Return a corrected response that matches the schema exactly."
                                )
                            )
                        )
                except Exception as exc:
                    errors.append(f"{type(exc).__name__}: {exc}")
                    logger.warning("Structured output %s raised: %s", schema.__name__, exc)
                    if attempt + 1 < self.attempts_per_model:
                        messages.append(
                            HumanMessage(
                                content=(
                                    "The previous call failed before producing valid output. "
                                    f"Error: {type(exc).__name__}: {exc}. Return the schema exactly."
                                )
                            )
                        )
        raise StructuredOutputError(schema.__name__, errors[-1] if errors else "no response")

    @property
    def last_calls(self) -> int:
        return int(getattr(self._local, "calls", 0))
