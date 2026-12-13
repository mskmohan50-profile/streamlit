"""Deterministic stand-in for the LLM.

This is intentionally not a toy: it powers the offline demo, the samples and
the whole test suite. It makes the same decisions a well-prompted model should
make (ask when ambiguous, broaden when thin, ground every number), so CI can
exercise the graph without an API key. The real provider lives in
``providers/llm.py`` and uses the exact same Pydantic contracts.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from talent_scout.analysis.salary import format_money
from talent_scout.analysis.skills import extract_posting_skills
from talent_scout.config import Settings
from talent_scout.geo import (
    city_from_scope_answer,
    country_name,
    default_currency,
    expand_location,
    infer_country,
    is_broad_location,
    location_scope_options,
)
from talent_scout.models import (
    BatchResult,
    BriefDraft,
    ClarificationOutcome,
    ClarifyingQuestion,
    DraftInsight,
    HiringRequest,
    InsightKind,
    IntakeAssessment,
    JobPosting,
    MarketFacts,
    SearchPlan,
    WorkMode,
)

DISPLAY_ACRONYMS = {
    "sql",
    "bi",
    "qa",
    "hr",
    "ui",
    "ux",
    "ai",
    "ml",
    "aws",
    "gcp",
    "php",
    "sap",
    "crm",
    "seo",
    "sem",
    "cad",
    "hvac",
    "plc",
    "etl",
    "nlp",
    "llm",
    "api",
    "it",
    "devops",
    "sre",
    "erp",
    "ehr",
    "emr",
    "gd&t",
    "cnc",
    "vlsi",
    "iot",
}

SENIORITY_WORDS = {
    "intern": "intern",
    "internship": "intern",
    "trainee": "intern",
    "entry": "entry",
    "graduate": "entry",
    "junior": "junior",
    "jr": "junior",
    "mid": "mid",
    "mid-level": "mid",
    "midlevel": "mid",
    "intermediate": "mid",
    "senior": "senior",
    "sr": "senior",
    "lead": "lead",
    "principal": "principal",
    "staff": "staff",
    "manager": "manager",
    "director": "director",
    "head": "head",
    "vp": "director",
}

PREFIXABLE_SENIORITY = {"intern", "junior", "senior", "lead", "principal", "staff"}

VAGUE_ANSWERS = {
    "",
    "any",
    "anything",
    "whatever",
    "not sure",
    "unsure",
    "dont know",
    "don't know",
    "do not know",
    "idk",
    "no preference",
    "no idea",
    "n/a",
    "na",
    "all",
    "flexible",
    "open",
    "open to anything",
    "you decide",
    "unknown",
}

ROLE_AMBIGUITY: dict[str, dict] = {
    "engineer": {
        "field": "role",
        "question": "Which kind of engineer is this role?",
        "why": "'Engineer' can mean software, civil, mechanical, electrical or several other disciplines, and each has a different talent market.",
        "options": [
            "Software engineer",
            "Civil engineer",
            "Mechanical engineer",
            "Electrical engineer",
            "Data engineer",
        ],
        "default": "Software Engineer",
        "map": {
            "software": "Software Engineer",
            "backend": "Software Engineer",
            "frontend": "Software Engineer",
            "full stack": "Software Engineer",
            "full-stack": "Software Engineer",
            "civil": "Civil Engineer",
            "structural": "Civil Engineer",
            "site": "Civil Engineer",
            "mechanical": "Mechanical Engineer",
            "electrical": "Electrical Engineer",
            "electronics": "Electronics Engineer",
            "data": "Data Engineer",
            "devops": "DevOps Engineer",
            "cloud": "Cloud Engineer",
            "network": "Network Engineer",
            "qa": "QA Engineer",
            "test": "QA Engineer",
            "machine learning": "Machine Learning Engineer",
            "ml": "Machine Learning Engineer",
            "ai": "Machine Learning Engineer",
        },
    },
    "analyst": {
        "field": "role",
        "question": "What kind of analyst is this role?",
        "why": "Data, business and financial analysts use different tools, titles and salary benchmarks.",
        "options": [
            "Data analyst",
            "Business analyst",
            "Financial analyst",
            "Operations analyst",
            "Marketing analyst",
        ],
        "default": "Data Analyst",
        "map": {
            "data": "Data Analyst",
            "business": "Business Analyst",
            "financial": "Financial Analyst",
            "finance": "Financial Analyst",
            "operations": "Operations Analyst",
            "marketing": "Marketing Analyst",
            "product": "Product Analyst",
            "security": "Security Analyst",
        },
    },
    "developer": {
        "field": "role",
        "question": "What kind of developer should I search for?",
        "why": "Frontend, backend and mobile developers compete in different talent pools.",
        "options": [
            "Frontend developer",
            "Backend developer",
            "Full-stack developer",
            "Mobile developer",
            "Software developer",
        ],
        "default": "Software Developer",
        "map": {
            "frontend": "Frontend Developer",
            "front-end": "Frontend Developer",
            "backend": "Backend Developer",
            "back-end": "Backend Developer",
            "full stack": "Full Stack Developer",
            "full-stack": "Full Stack Developer",
            "mobile": "Mobile Developer",
            "android": "Android Developer",
            "ios": "iOS Developer",
            "software": "Software Developer",
            "web": "Web Developer",
        },
    },
    "manager": {
        "field": "role",
        "question": "Which function does this manager lead?",
        "why": "A project manager, product manager and engineering manager are different roles with different markets.",
        "options": [
            "Project manager",
            "Product manager",
            "Engineering manager",
            "Marketing manager",
            "Operations manager",
        ],
        "default": "Project Manager",
        "map": {
            "project": "Project Manager",
            "product": "Product Manager",
            "engineering": "Engineering Manager",
            "marketing": "Marketing Manager",
            "operations": "Operations Manager",
            "sales": "Sales Manager",
            "finance": "Finance Manager",
            "hr": "HR Manager",
            "data": "Data Manager",
        },
    },
    "consultant": {
        "field": "role",
        "question": "What type of consulting is this role in?",
        "why": "Technology, management and SAP consulting have very different skill and pay profiles.",
        "options": [
            "Technology consultant",
            "Management consultant",
            "SAP consultant",
            "Business consultant",
            "Strategy consultant",
        ],
        "default": "Technology Consultant",
        "map": {
            "technology": "Technology Consultant",
            "management": "Management Consultant",
            "sap": "SAP Consultant",
            "business": "Business Consultant",
            "strategy": "Strategy Consultant",
            "salesforce": "Salesforce Consultant",
        },
    },
    "designer": {
        "field": "role",
        "question": "What kind of designer are you hiring?",
        "why": "UX, graphic and product design roles require different portfolios and tools.",
        "options": [
            "UX designer",
            "UI designer",
            "Product designer",
            "Graphic designer",
            "Motion designer",
        ],
        "default": "Product Designer",
        "map": {
            "ux": "UX Designer",
            "ui": "UI Designer",
            "product": "Product Designer",
            "graphic": "Graphic Designer",
            "visual": "Visual Designer",
            "motion": "Motion Designer",
            "industrial": "Industrial Designer",
            "interior": "Interior Designer",
        },
    },
    "architect": {
        "field": "role",
        "question": "Which architecture discipline is this role?",
        "why": "Software, data and building architects are unrelated talent markets.",
        "options": [
            "Software architect",
            "Data architect",
            "Solution architect",
            "Enterprise architect",
            "Building architect",
        ],
        "default": "Software Architect",
        "map": {
            "software": "Software Architect",
            "data": "Data Architect",
            "solution": "Solution Architect",
            "enterprise": "Enterprise Architect",
            "building": "Building Architect",
            "cloud": "Cloud Architect",
        },
    },
}

DISCIPLINE_TERMS = {
    "software",
    "civil",
    "mechanical",
    "electrical",
    "electronics",
    "chemical",
    "aerospace",
    "industrial",
    "structural",
    "site",
    "project",
    "data",
    "devops",
    "cloud",
    "network",
    "qa",
    "test",
    "machine",
    "ml",
    "ai",
    "safety",
    "systems",
    "frontend",
    "front-end",
    "backend",
    "back-end",
    "full",
    "stack",
    "mobile",
    "android",
    "ios",
    "web",
    "platform",
    "reliability",
    "security",
    "sales",
    "support",
    "application",
    "applications",
    "manufacturing",
    "design",
}


def smart_title(value: str) -> str:
    value = re.sub(r"\s+", " ", (value or "").strip())
    if not value:
        return ""
    words = value.split(" ")
    out: list[str] = []
    for index, word in enumerate(words):
        low = word.lower().strip("()")
        if low in DISPLAY_ACRONYMS:
            out.append(word.upper())
        elif index > 0 and low in {"and", "of", "for", "in", "the", "a", "an"}:
            out.append(low)
        else:
            out.append(word[:1].upper() + word[1:] if word else word)
    return " ".join(out)


def normalise_seniority(value: str | None) -> str | None:
    if not value:
        return None
    text = value.strip().lower().replace("_", " ")
    for needle, canonical in SENIORITY_WORDS.items():
        if needle in text:
            return canonical
    return None


def seniority_display(value: str | None) -> str | None:
    if not value:
        return None
    return {
        "intern": "Intern",
        "entry": "Entry level",
        "junior": "Junior",
        "mid": "Mid-level",
        "senior": "Senior",
        "lead": "Lead",
        "principal": "Principal",
        "staff": "Staff",
        "manager": "Manager",
        "director": "Director",
        "head": "Head",
    }.get(value, value.title())


def _tokens(value: str) -> list[str]:
    return re.findall(r"[a-z0-9+#.]+", (value or "").lower())


def detect_ambiguity(role: str) -> dict | None:
    tokens = _tokens(role)
    if not tokens:
        return None
    for generic, config in ROLE_AMBIGUITY.items():
        if generic in tokens:
            # "Software Engineer" / "Data Analyst" / "Java Developer" are clear.
            if any(token in DISCIPLINE_TERMS for token in tokens if token != generic):
                return None
            return config
    return None


def detect_work_mode_from_text(*texts: str) -> WorkMode | None:
    text = " ".join(t for t in texts if t).lower()
    if re.search(r"\bremote\b|work from home|wfh", text):
        return WorkMode.REMOTE
    if re.search(r"\bhybrid\b", text):
        return WorkMode.HYBRID
    if re.search(r"\bon-?site\b|\bin-?office\b", text):
        return WorkMode.ONSITE
    return None


def is_vague(answer: str) -> bool:
    return (answer or "").strip().lower().strip(" .!") in VAGUE_ANSWERS


def _country_question(location: str) -> ClarifyingQuestion:
    return ClarifyingQuestion(
        id="country_scope",
        field="country",
        question="Which country should I search for this role?",
        why=f"I could not confidently map '{location}' to a jobs market, and pay data is country-specific.",
        options=["India", "United States", "United Kingdom", "Canada", "Australia"],
        required=True,
    )


def heuristic_intake(
    request: HiringRequest,
    *,
    preferences: dict | None,
    settings: Settings,
) -> IntakeAssessment:
    preferences = preferences or {}
    assumptions: list[str] = []
    role = smart_title(request.role or "")
    location = (request.location or "").strip()
    seniority = normalise_seniority(request.seniority) or next(
        (normalise_seniority(t) for t in _tokens(role) if normalise_seniority(t)), None
    )
    work_mode = request.work_mode or detect_work_mode_from_text(
        request.details or "", request.raw_request or "", location
    )

    # Long-term memory: only fill genuinely missing context.
    if not location and preferences.get("work_mode") == "remote":
        assumptions.append(
            "Used your saved preference for remote roles because no location was supplied."
        )
        location = str(preferences.get("default_location") or "Remote")
    guess = infer_country(location, request.country_code)
    if guess is None and preferences.get("default_country"):
        guess = infer_country(location, str(preferences["default_country"]))
        if guess:
            assumptions.append(
                f"Used your saved default country ({country_name(guess.country_code)}) for this search."
            )
    country_code = (
        guess.country_code if guess else (request.country_code or settings.adzuna_country)
    )
    if not guess and location:
        assumptions.append(
            f"Could not infer a country from '{location}'; defaulted to {country_name(country_code)}."
        )
    if not location:
        country_code = request.country_code or str(
            preferences.get("default_country") or settings.adzuna_country
        )

    currency = request.currency
    if not currency and preferences.get("currency"):
        pref_country = str(preferences.get("default_country") or "")
        if not pref_country or pref_country == country_code:
            currency = str(preferences["currency"])
            assumptions.append(f"Used your saved currency preference ({currency}).")
    currency = currency or default_currency(country_code)

    normalized_location = expand_location(location, country_code) if location else ""
    questions: list[ClarifyingQuestion] = []

    if not role:
        questions.append(
            ClarifyingQuestion(
                id="role_missing",
                field="role",
                question="What role are you hiring for?",
                why="I need a job title to search postings and benchmark skills.",
                options=[],
                required=True,
            )
        )
    else:
        ambiguity = detect_ambiguity(role)
        if ambiguity:
            questions.append(
                ClarifyingQuestion(
                    id="role_scope",
                    field="role",
                    question=str(ambiguity["question"]),
                    why=str(ambiguity["why"]),
                    options=list(ambiguity["options"]),
                    required=True,
                )
            )

    if not location:
        questions.append(
            ClarifyingQuestion(
                id="location_missing",
                field="location",
                question="Which location should I search?",
                why="Location changes both the number of postings and the salary benchmark.",
                options=["Bengaluru, India", "Austin, TX", "London, UK", "Remote (India)"],
                required=True,
            )
        )
    elif guess is None:
        questions.append(_country_question(location))
    elif is_broad_location(location):
        questions.append(
            ClarifyingQuestion(
                id="location_scope",
                field="location",
                question=f"Should I search all of {location}, or a specific metro?",
                why="A statewide or nationwide search returns a different market from a single city; metro-level data is more comparable on pay.",
                options=location_scope_options(location),
                required=True,
            )
        )

    if questions and len(questions) < 3:
        questions.append(
            ClarifyingQuestion(
                id="seniority_scope",
                field="seniority",
                question="What seniority should the search target?",
                why="Seniority shifts the salary band and the skills employers expect.",
                options=["Entry level", "Mid-level", "Senior", "Lead / Principal", "Any level"],
                required=False,
            )
        )

    is_clear = not any(q.required for q in questions)
    return IntakeAssessment(
        is_clear=is_clear,
        normalized_role=role or "Role to confirm",
        normalized_location=normalized_location or country_name(country_code),
        country_code=country_code,
        currency=currency,
        seniority=seniority_display(seniority),
        work_mode=work_mode,
        questions=questions[:3],
        assumptions=assumptions,
        rationale=(
            "Request is specific enough to search."
            if is_clear
            else "The request has ambiguity that would materially change the search."
        ),
    )


def _answers_as_dict(answers: object) -> dict[str, str]:
    if isinstance(answers, dict):
        # Accept either {question_id: answer} or {"answers": [{id, answer}]}
        if "answers" in answers and isinstance(answers["answers"], list):
            out: dict[str, str] = {}
            for item in answers["answers"]:
                if isinstance(item, dict):
                    key = str(item.get("id") or item.get("question_id") or item.get("field") or "")
                    if key:
                        out[key] = str(item.get("answer", ""))
            return out
        return {str(k): str(v) for k, v in answers.items() if v is not None}
    if isinstance(answers, list):
        out = {}
        for item in answers:
            if isinstance(item, dict):
                key = str(item.get("id") or item.get("question_id") or item.get("field") or "")
                if key:
                    out[key] = str(item.get("answer", ""))
        return out
    if isinstance(answers, str):
        return {"role_scope": answers}
    return {}


def heuristic_apply_clarifications(
    request: HiringRequest,
    intake: IntakeAssessment,
    answers: object,
    *,
    questions: Iterable[ClarifyingQuestion] | None = None,
) -> ClarificationOutcome:
    answer_map = _answers_as_dict(answers)
    questions = list(questions or intake.questions)
    by_id = {q.id: q for q in questions}
    assumptions: list[str] = []
    vague: list[str] = []

    role = intake.normalized_role
    location = (request.location or intake.normalized_location or "").strip()
    seniority = intake.seniority
    country_code = intake.country_code

    for qid, raw in answer_map.items():
        answer = (raw or "").strip()
        question = by_id.get(qid)
        field = question.field if question else qid
        if is_vague(answer):
            vague.append(qid)
            if field == "role":
                ambiguity = detect_ambiguity(role)
                default = ambiguity["default"] if ambiguity else role
                if default and default != role:
                    assumptions.append(
                        f"The role answer was vague, so I assumed '{default}' (the most common reading of '{role}')."
                    )
                    role = default
            elif field == "location":
                assumptions.append(
                    "The location answer was vague, so I kept the original broad location and widened the search."
                )
            elif field == "seniority":
                assumptions.append(
                    "No seniority filter was applied because the seniority answer was vague."
                )
                seniority = None
            continue

        if field == "role" or qid in {"role_scope", "role_missing"}:
            if qid == "role_scope":
                ambiguity = detect_ambiguity(role)
                mapped = None
                if ambiguity:
                    low = answer.lower()
                    for needle, canonical in ambiguity["map"].items():
                        if needle in low:
                            mapped = canonical
                            break
                if mapped:
                    role = mapped
                elif detect_ambiguity(smart_title(answer)):
                    # User repeated a vague role ("engineer"). Use the default.
                    ambiguity = detect_ambiguity(smart_title(answer)) or {}
                    role = str(ambiguity.get("default") or smart_title(answer))
                    assumptions.append(f"The clarified role was still broad; assumed '{role}'.")
                else:
                    role = smart_title(answer)
            else:
                role = smart_title(answer)
        elif field == "location" or qid in {"location_scope", "location_missing"}:
            if qid == "location_missing":
                location = answer
            else:
                city = city_from_scope_answer(answer)
                if city:
                    location = city
                elif "statewide" in answer.lower() or "whole" in answer.lower():
                    assumptions.append(f"Search kept at statewide level ({location}).")
                elif "nationwide" in answer.lower() or "national" in answer.lower():
                    location = country_name(country_code)
                    assumptions.append(f"Search widened to all of {location}.")
                else:
                    location = answer
        elif field == "seniority" or qid == "seniority_scope":
            seniority = seniority_display(normalise_seniority(answer)) or answer
        elif field == "country" or qid == "country_scope":
            guess = infer_country(answer)
            if guess:
                country_code = guess.country_code
                if location.lower() in {"", "remote", "anywhere", "global"}:
                    location = country_name(country_code)

    guess = infer_country(location, country_code)
    if guess:
        country_code = guess.country_code
    location = expand_location(location, country_code) if location else country_name(country_code)
    currency = request.currency or default_currency(country_code)

    updated = request.model_copy(
        update={
            "role": role,
            "location": location,
            "country_code": country_code,
            "currency": currency,
            "seniority": seniority,
        }
    )
    return ClarificationOutcome(
        request=updated,
        assessed_role=role,
        assessed_location=location,
        assumptions=assumptions,
        vague_answers=vague,
    )


def target_role_title(role: str, seniority: str | None, *, include_prefix: bool = True) -> str:
    role = smart_title(role)
    norm = normalise_seniority(seniority)
    if not include_prefix or not norm or norm not in PREFIXABLE_SENIORITY:
        return role
    if norm in role.lower():
        return role
    return f"{seniority_display(norm)} {role}"


DATA_ANALYST_VARIANTS = [
    "Data Analyst",
    "Business Data Analyst",
    "Analytics Analyst",
    "Business Intelligence Analyst",
    "Data Analytics Specialist",
]
SOFTWARE_ENGINEER_VARIANTS = [
    "Software Engineer",
    "Software Developer",
    "Backend Developer",
    "Full Stack Engineer",
    "Application Developer",
]
DATA_ENGINEER_VARIANTS = [
    "Data Engineer",
    "Analytics Engineer",
    "ETL Developer",
    "Data Platform Engineer",
    "Big Data Engineer",
]
GENERIC_SYNONYMS = {
    "data analyst": DATA_ANALYST_VARIANTS,
    "software engineer": SOFTWARE_ENGINEER_VARIANTS,
    "software developer": SOFTWARE_ENGINEER_VARIANTS,
    "data engineer": DATA_ENGINEER_VARIANTS,
    "business analyst": [
        "Business Analyst",
        "Business Systems Analyst",
        "Process Analyst",
        "Requirements Analyst",
    ],
    "product manager": [
        "Product Manager",
        "Product Owner",
        "Technical Product Manager",
        "Product Lead",
    ],
    "project manager": ["Project Manager", "Program Manager", "Delivery Manager", "PMO Analyst"],
    "civil engineer": [
        "Civil Engineer",
        "Site Engineer",
        "Structural Engineer",
        "Project Engineer",
        "Design Engineer",
    ],
    "mechanical engineer": [
        "Mechanical Engineer",
        "Design Engineer",
        "Product Engineer",
        "Manufacturing Engineer",
        "CAD Engineer",
    ],
    "electrical engineer": [
        "Electrical Engineer",
        "Electronics Engineer",
        "Control Engineer",
        "Electrical Design Engineer",
    ],
    "financial analyst": [
        "Financial Analyst",
        "FP&A Analyst",
        "Finance Analyst",
        "Commercial Analyst",
    ],
    "marketing manager": [
        "Marketing Manager",
        "Growth Manager",
        "Digital Marketing Manager",
        "Brand Manager",
    ],
}

INCLUDE_TERMS = {
    "data analyst": [
        "data analyst",
        "data analytics",
        "business intelligence",
        "analytics",
        "analyst",
    ],
    "software engineer": [
        "software engineer",
        "software developer",
        "developer",
        "full stack",
        "backend",
        "frontend",
        "application",
    ],
    "data engineer": ["data engineer", "analytics engineer", "etl", "data platform", "big data"],
    "business analyst": ["business analyst", "business systems", "process analyst", "requirements"],
    "civil engineer": [
        "civil engineer",
        "site engineer",
        "structural engineer",
        "project engineer",
    ],
    "mechanical engineer": [
        "mechanical engineer",
        "design engineer",
        "product engineer",
        "manufacturing engineer",
    ],
    "electrical engineer": ["electrical engineer", "electronics engineer", "control engineer"],
    "product manager": ["product manager", "product owner", "product lead"],
    "project manager": ["project manager", "program manager", "delivery manager"],
    "financial analyst": ["financial analyst", "fp&a", "finance analyst", "commercial analyst"],
}

EXCLUDE_TERMS = {
    "data analyst": ["data engineer", "software engineer", "devops", "sales"],
    "software engineer": [
        "civil",
        "mechanical",
        "electrical",
        "sales engineer",
        "support engineer",
        "network engineer",
        "qa engineer",
        "test engineer",
    ],
    "data engineer": ["data analyst", "business analyst", "sales"],
    "civil engineer": ["software", "mechanical", "electrical", "sales"],
    "mechanical engineer": ["software", "civil", "electrical", "sales"],
    "electrical engineer": ["software", "civil", "mechanical", "sales"],
}


def _variants_for(role: str, seniority: str | None, broaden_level: int) -> list[str]:
    base_role = smart_title(role)
    key = base_role.lower()
    target = target_role_title(base_role, seniority)
    variants = [target]
    for variant in GENERIC_SYNONYMS.get(key, []):
        if variant.lower() != target.lower():
            variants.append(variant)
    if broaden_level >= 1:
        variants.extend([base_role, f"{base_role} Specialist"])
    if broaden_level >= 2:
        head = next(
            (
                t
                for t in _tokens(base_role)
                if t not in {"senior", "junior", "lead", "staff", "principal"}
            ),
            base_role,
        )
        variants.extend([f"{head.title()} Consultant", f"{head.title()} Executive"])
    cleaned: list[str] = []
    seen: set[str] = set()
    for variant in variants:
        variant = smart_title(variant)
        if variant and variant.lower() not in seen:
            seen.add(variant.lower())
            cleaned.append(variant)
    return cleaned[:7]


def heuristic_plan(
    request: HiringRequest,
    intake: IntakeAssessment,
    *,
    settings: Settings,
    broaden_level: int = 0,
    previous_plan: SearchPlan | None = None,
) -> SearchPlan:
    base_role = intake.normalized_role or request.role
    target = target_role_title(base_role, intake.seniority or request.seniority)
    key = base_role.lower()
    variants = _variants_for(base_role, intake.seniority or request.seniority, broaden_level)
    include = list(
        INCLUDE_TERMS.get(
            key, sorted({t for t in _tokens(base_role) if t not in {"senior", "junior"}})
        )
    )
    exclude = list(EXCLUDE_TERMS.get(key, []))
    country = intake.country_code
    location = request.location or intake.normalized_location
    if previous_plan and broaden_level:
        include = list(dict.fromkeys([*include, *previous_plan.include_terms]))
        exclude = list(dict.fromkeys([*exclude, *previous_plan.exclude_terms]))
        location = _broaden_location(previous_plan.location, country, broaden_level)

    days = {0: 30, 1: 60, 2: 90}.get(broaden_level, 90)
    pages = min(5, {0: 2, 1: 3, 2: 4}.get(broaden_level, 4))
    assumptions: list[str] = []
    if broaden_level:
        assumptions.append(
            f"Broadening round {broaden_level}: widened the date window to {days} days and the location to '{location or country_name(country)}'."
        )
    plan = SearchPlan(
        role_title=target,
        location=location,
        country_code=country,
        currency=request.currency or intake.currency,
        title_variants=variants,
        include_terms=include,
        exclude_terms=exclude,
        max_days_old=days,
        target_postings=settings.talent_scout_target_postings,
        enough_threshold=settings.talent_scout_enough_threshold,
        pages_per_query=pages,
        broaden_level=broaden_level,
        assumptions=assumptions,
        notes=(
            f"Search {len(variants)} title variants around '{target}' in {location or country_name(country)}; "
            f"target {settings.talent_scout_target_postings} postings, minimum {settings.talent_scout_enough_threshold}."
        ),
        broaden_action=(
            f"Widened to {days} days and {location or country_name(country)}"
            if broaden_level
            else ""
        ),
    )
    if not plan.include_terms:
        plan.include_terms = sorted(
            {t for t in _tokens(base_role) if t not in {"senior", "junior"}}
        )
    return plan


def _broaden_location(location: str, country_code: str, level: int) -> str:
    if level <= 1:
        # Keep a metro but widen to its state where we know it.
        mapping = {
            "austin": "Texas",
            "dallas": "Texas",
            "houston": "Texas",
            "san antonio": "Texas",
            "bangalore": "Karnataka",
            "bengaluru": "Karnataka",
            "mumbai": "Maharashtra",
            "hyderabad": "Telangana",
            "pune": "Maharashtra",
            "chennai": "Tamil Nadu",
            "london": "England",
            "manchester": "England",
            "new york": "New York",
            "san francisco": "California",
        }
        low = location.lower()
        for city, wider in mapping.items():
            if city in low:
                return wider
        return location
    return country_name(country_code)


def heuristic_batch_analysis(
    postings: list[JobPosting],
    *,
    global_offset: int = 0,
    batch_id: int = 0,
) -> BatchResult:
    skills_by_posting: dict[int, list[str]] = {}
    alias_map: dict[str, list[str]] = {}
    for local_index, posting in enumerate(postings):
        global_index = global_offset + local_index
        extracted = extract_posting_skills(posting)
        skills_by_posting[global_index] = sorted(extracted)
        for canonical, aliases in extracted.items():
            alias_map.setdefault(canonical, sorted(aliases))
    return BatchResult(
        batch_id=batch_id,
        posting_indices=[global_offset + i for i in range(len(postings))],
        analyzed=len(postings),
        skills_by_posting=skills_by_posting,
        alias_map=alias_map,
        notes=[f"Rule-based extraction covered {len(postings)} postings in batch {batch_id + 1}."],
    )


def heuristic_brief(facts: MarketFacts) -> BriefDraft:
    volume = facts.volume
    salary = facts.salary
    role = str(facts.request.get("role") or facts.search.get("role_title") or "this role")
    location = str(facts.search.get("location") or facts.request.get("location") or "")
    n = volume.relevant_postings
    employers = volume.unique_employers
    top_skills = [s.skill for s in facts.skills[:5]]

    if n == 0:
        summary = (
            f"No relevant postings for {role} in {location} survived the search and relevance filters. "
            "That usually means the title or location is too narrow, or the jobs API returned nothing for this market. "
            "Do not treat the absence of postings as evidence that the role is easy to hire."
        )
    else:
        recency = f"{volume.share_recent_14d:.0%} were posted in the last 14 days"
        pay = (
            f"Disclosed pay centres at {format_money(salary.median, salary.currency)} "
            f"(middle 50%: {format_money(salary.p25, salary.currency)}-{format_money(salary.p75, salary.currency)}), "
            f"but only {salary.disclosure_rate:.0%} of postings disclose a salary"
            if salary.has_data
            else "Very few postings disclose pay, so the market cannot be benchmarked reliably on salary"
        )
        summary = (
            f"{location} shows {n} relevant postings from {employers} employers for {role}, and {recency}. "
            f"{pay}. The most requested skills are {', '.join(top_skills[:3]) if top_skills else 'not consistently identifiable'}, "
            f"and the demand-side outlook is {facts.outlook.value.lower()}."
        )

    insights: list[DraftInsight] = []
    if n:
        insights.append(
            DraftInsight(
                kind=InsightKind.DEMAND,
                text=(
                    f"{n} relevant postings from {employers} employers were found in {location} over the last "
                    f"{facts.search.get('date_window_days', 30)} days; {volume.recent_14d} ({volume.share_recent_14d:.0%}) "
                    "were posted in the last 14 days, so the market is active."
                ),
            )
        )
    if salary.has_data:
        insights.append(
            DraftInsight(
                kind=InsightKind.COMPENSATION,
                text=(
                    f"The disclosed annual salary band is {format_money(salary.p25, salary.currency)} to "
                    f"{format_money(salary.p75, salary.currency)}, with a median of {format_money(salary.median, salary.currency)}. "
                    f"{salary.disclosed_count} of {n} relevant postings ({salary.disclosure_rate:.0%}) disclose pay, so the band "
                    "reflects transparent employers rather than the whole market."
                ),
            )
        )
    else:
        insights.append(
            DraftInsight(
                kind=InsightKind.COMPENSATION,
                text=(
                    f"Only {salary.sample_size} usable salary data point(s) were found across {n} relevant postings. "
                    "Pay is too opaque to recommend a defensible band; ask the client for their current range and validate "
                    "against candidate expectations."
                ),
            )
        )
    if top_skills:
        skill_text = ", ".join(
            f"{s.skill} ({s.count} postings, {s.share:.0%})" for s in facts.skills[:5]
        )
        insights.append(
            DraftInsight(
                kind=InsightKind.SKILLS,
                text=f"The most requested skills are {skill_text}. Counts are once per posting, with spelling variants merged.",
            )
        )
    if volume.top_employers:
        leader = volume.top_employers[0]
        insights.append(
            DraftInsight(
                kind=InsightKind.EMPLOYERS,
                text=(
                    f"{leader.employer} is the most active employer with {leader.count} posting(s) "
                    f"({leader.share:.0%} of the sample); the top five employers account for "
                    f"{volume.employer_concentration_top5:.0%} of demand, across {employers} employers in total."
                ),
            )
        )
    mode_counts = volume.work_modes
    if mode_counts:
        mode = max(mode_counts, key=lambda name: mode_counts[name])
        mode_count = mode_counts[mode]
        insights.append(
            DraftInsight(
                kind=InsightKind.WORK_PATTERNS,
                text=(
                    f"{mode.title() if mode != 'unspecified' else 'Unspecified'} working arrangements dominate the sample "
                    f"({mode_count} of {n} postings, {mode_count / n:.0%}), based on language in the posting text."
                ),
            )
        )
    if volume.seniority_signals:
        senior = sum(
            volume.seniority_signals.get(level, 0)
            for level in ("senior", "lead", "principal", "manager", "director")
        )
        insights.append(
            DraftInsight(
                kind=InsightKind.RECENCY,
                text=(
                    f"{senior} of {n} postings ({senior / n:.0%}) signal senior/lead responsibility, and the median posting "
                    f"is {volume.median_age_days or 0:.0f} days old. This mix supports the {facts.outlook.value.lower()} outlook."
                ),
            )
        )
    if facts.data_quality.flags:
        insights.append(
            DraftInsight(
                kind=InsightKind.DATA_QUALITY,
                text=(
                    f"Data quality is {facts.data_quality.score:.0%}. "
                    + " ".join(facts.data_quality.flags[:2])
                ),
            )
        )

    suggested = str(facts.search.get("role_title") or role)
    if facts.skills:
        suggested = f"{suggested}"
    salary_note = (
        f"Use {format_money(salary.p25, salary.currency)}-{format_money(salary.p75, salary.currency)} as the advertised band "
        f"around a {format_money(salary.median, salary.currency)} median, and state the pay period and currency."
        if salary.has_data
        else "Do not anchor a band without more data; ask for the client's current range and disclose it in the ad."
    )
    return BriefDraft(
        summary=summary,
        insights=insights,
        suggested_title=suggested,
        lead_skills=top_skills,
        salary_rationale=salary_note,
        outlook_reason=facts.outlook_reason,
        limitations=facts.limitations,
    )
