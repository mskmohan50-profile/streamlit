"""Lexicon-based skill extraction.

Why a lexicon *and* an LLM? The lexicon is reproducible, cheap, and makes
"Postgres"/"PostgreSQL" merge correctly. The LLM is allowed to add skills the
lexicon missed, but every LLM suggestion is validated against the posting text
before it can influence a count. Counts are once per posting.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

from talent_scout.models import BatchSkillMention, JobPosting


@dataclass(frozen=True)
class SkillDef:
    canonical: str
    category: str
    aliases: tuple[str, ...]


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = text.replace("–", "-").replace("—", "-").replace("’", "'")
    return re.sub(r"\s+", " ", text)


@lru_cache(maxsize=1)
def load_taxonomy() -> tuple[SkillDef, ...]:
    raw = json.loads((files("talent_scout.data") / "skills.json").read_text(encoding="utf-8"))
    definitions: list[SkillDef] = []
    for item in raw["skills"]:
        aliases = tuple(dict.fromkeys([item["canonical"].lower(), *item.get("aliases", [])]))
        definitions.append(
            SkillDef(
                canonical=item["canonical"],
                category=item.get("category", "Other"),
                aliases=aliases,
            )
        )
    return tuple(definitions)


@lru_cache(maxsize=2048)
def _alias_pattern(alias: str) -> re.Pattern[str]:
    escaped = re.escape(alias)
    # Boundaries that work for C++, C#, .NET, Node.js and normal words.
    return re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", re.IGNORECASE)


@lru_cache(maxsize=1)
def alias_lookup() -> dict[str, SkillDef]:
    lookup: dict[str, SkillDef] = {}
    for definition in load_taxonomy():
        for alias in definition.aliases:
            lookup[alias.lower()] = definition
    return lookup


def skill_catalog() -> list[dict[str, object]]:
    return [
        {"canonical": d.canonical, "category": d.category, "aliases": list(d.aliases)}
        for d in load_taxonomy()
    ]


def _find_aliases(text: str) -> dict[str, set[str]]:
    """Return canonical -> matched aliases for one piece of text."""
    normalised = _normalise(text)
    found: dict[str, set[str]] = {}
    for alias, definition in alias_lookup().items():
        if _alias_pattern(alias).search(normalised):
            found.setdefault(definition.canonical, set()).add(alias)
    return found


def extract_skills(text: str, *, title: str = "") -> dict[str, set[str]]:
    """Extract canonical skills from a posting's title + description.

    The title is included because some postings put the stack in the title
    ("Power BI Analyst") and truncate the description.
    """
    combined = f"{title}\n{text}" if title else text
    return _find_aliases(combined)


def extract_posting_skills(posting: JobPosting) -> dict[str, set[str]]:
    return extract_skills(posting.description, title=posting.title)


def canonicalise_llm_skill(
    mention: BatchSkillMention,
    posting_text_by_index: dict[int, str],
) -> tuple[str, list[str], list[int]] | None:
    """Validate an LLM skill suggestion before accepting it.

    A suggestion survives only when at least one of its canonical name/aliases
    literally appears in a posting the LLM cited. This prevents invented skills
    like "Kubernetes" for a data-analyst batch.
    """
    validated_indices: list[int] = []
    matched_aliases: set[str] = set()
    candidate_names = [mention.canonical, *mention.aliases]
    for index in mention.posting_indices:
        text = _normalise(posting_text_by_index.get(index, ""))
        if not text:
            continue
        for name in candidate_names:
            name_norm = _normalise(name)
            if not name_norm:
                continue
            if _alias_pattern(name_norm).search(text):
                validated_indices.append(index)
                matched_aliases.add(name_norm)
                break
    if not validated_indices:
        return None

    # Prefer an existing canonical spelling (so Postgres -> PostgreSQL).
    lookup = alias_lookup()
    canonical = mention.canonical.strip()
    for name in [mention.canonical, *mention.aliases]:
        definition = lookup.get(_normalise(name))
        if definition:
            canonical = definition.canonical
            break
    return canonical, sorted(matched_aliases), sorted(set(validated_indices))


def merge_batch_skills(
    postings: list[JobPosting],
    batches: Iterable[dict],
) -> tuple[list[tuple[int, dict[str, set[str]]]], dict[str, list[str]]]:
    """Combine per-batch skill maps into posting-level canonical sets.

    Returns ``(per_posting_skills, alias_map)``. Each posting appears in exactly
    one batch, so summing counts cannot double count.
    """
    index_to_skill: dict[int, dict[str, set[str]]] = {}
    alias_map: dict[str, set[str]] = {}
    for batch in batches:
        for raw_index, raw_skills in (batch.get("skills_by_posting") or {}).items():
            index = int(raw_index)
            if not 0 <= index < len(postings):
                continue
            bucket = index_to_skill.setdefault(index, {})
            for skill in raw_skills:
                bucket.setdefault(skill, set())
        for canonical, aliases in (batch.get("alias_map") or {}).items():
            alias_map.setdefault(canonical, set()).update(aliases)

    # If a batch failed entirely, fall back to the deterministic lexicon for
    # that posting. This keeps thin/failed runs usable.
    for index, posting in enumerate(postings):
        if index not in index_to_skill:
            index_to_skill[index] = extract_posting_skills(posting)

    ordered = sorted(index_to_skill.items())
    cleaned_alias_map = {k: sorted(v) for k, v in sorted(alias_map.items())}
    return ordered, cleaned_alias_map
