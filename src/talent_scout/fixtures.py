"""Deterministic synthetic job datasets for offline demos and tests.

These are clearly labelled synthetic fixtures, not live market data. The live
path uses the real Adzuna API through the same ``search`` interface. Fixtures
exist so the project can be cloned, tested and demoed without keys, and so the
sample runs can be reproduced byte-for-byte.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from talent_scout.geo import country_name, default_currency
from talent_scout.jobs import SearchResponse

DATA_SKILLS = [
    ("SQL", 0.90),
    ("Excel", 0.76),
    ("Python", 0.58),
    ("Power BI", 0.46),
    ("Tableau", 0.34),
    ("Statistics", 0.32),
    ("Data Visualization", 0.42),
    ("Dashboarding", 0.38),
    ("Stakeholder Management", 0.40),
    ("Communication", 0.62),
    ("ETL", 0.20),
    ("Snowflake", 0.18),
    ("AWS", 0.15),
    ("PostgreSQL", 0.24),
    ("Looker", 0.14),
    ("R", 0.16),
    ("A/B Testing", 0.12),
    ("Data Modeling", 0.22),
    ("Git", 0.18),
    ("Jira", 0.10),
]

SOFTWARE_SKILLS = [
    ("Python", 0.58),
    ("Java", 0.34),
    ("JavaScript", 0.48),
    ("TypeScript", 0.38),
    ("React", 0.36),
    ("AWS", 0.46),
    ("Docker", 0.40),
    ("Kubernetes", 0.28),
    ("SQL", 0.52),
    ("PostgreSQL", 0.30),
    ("CI/CD", 0.34),
    ("Git", 0.64),
    ("Microservices", 0.30),
    ("REST API", 0.42),
    ("Node.js", 0.24),
    ("Go", 0.12),
    ("Agile", 0.55),
    ("Communication", 0.30),
]

CIVIL_SKILLS = [
    ("AutoCAD", 0.85),
    ("Civil 3D", 0.42),
    ("STAAD Pro", 0.45),
    ("ETABS", 0.30),
    ("Structural Analysis", 0.55),
    ("Project Engineering", 0.48),
    ("Primavera", 0.28),
    ("Communication", 0.45),
]

MECHANICAL_SKILLS = [
    ("SolidWorks", 0.75),
    ("AutoCAD", 0.55),
    ("ANSYS", 0.38),
    ("GD&T", 0.40),
    ("Mechanical Design", 0.62),
    ("Manufacturing", 0.58),
    ("Six Sigma", 0.28),
    ("Communication", 0.40),
]

ELECTRICAL_SKILLS = [
    ("AutoCAD", 0.52),
    ("PLC", 0.55),
    ("SCADA", 0.35),
    ("Electrical Design", 0.68),
    ("Project Engineering", 0.35),
    ("Communication", 0.38),
]

DATA_ENGINEER_SKILLS = [
    ("Python", 0.70),
    ("SQL", 0.82),
    ("ETL", 0.66),
    ("Airflow", 0.42),
    ("Snowflake", 0.38),
    ("AWS", 0.44),
    ("Kafka", 0.25),
    ("Spark", 0.32),
    ("Data Modeling", 0.46),
    ("Docker", 0.24),
]

SALES_ENGINEER_SKILLS = [
    ("Communication", 0.90),
    ("CRM", 0.62),
    ("Salesforce", 0.48),
    ("B2B Sales", 0.50),
    ("Stakeholder Management", 0.40),
]

COMPANIES = [
    ("Nimbus Analytics", 9),
    ("Saffron Retail Group", 6),
    ("Meridian Health Systems", 6),
    ("Orbit Fintech", 5),
    ("BlueKite Logistics", 5),
    ("Cognivance", 4),
    ("TalentBridge Solutions", 4),
    ("Aster Digital", 4),
    ("Northstar Foods", 3),
    ("Vistara Mobility", 3),
    ("Quantile Labs", 3),
    ("Peacock Media", 3),
    ("Greenline Energy", 2),
    ("Helix Biotech", 2),
    ("Cloudspan", 3),
    ("Finlytic", 2),
    ("RetailNova", 2),
    ("SkillHarbor", 2),
    ("MetricWorks", 2),
    ("DataDock", 2),
    ("Lone Star Systems", 8),
    ("Prairie Cloud", 6),
    ("Redwood Labs", 5),
    ("StackFoundry", 5),
    ("Bluebonnet Tech", 4),
    ("Armadillo Analytics", 4),
    ("Gulf Coast Digital", 3),
    ("Hill Country Software", 3),
    ("Rio Data Co", 3),
    ("Longhorn Cloud", 3),
    ("Ironwood Apps", 2),
    ("Beacon Health Tech", 2),
    ("Cedar AI", 2),
    ("Silverline Payments", 2),
    ("Trailhead CRM", 2),
    ("Lone Star Infrastructure", 5),
    ("Cedar Engineering", 4),
    ("Gulf Coast Construction", 4),
    ("Hill Country Design", 3),
    ("Permian Mechanical", 4),
    ("Armadillo Manufacturing", 3),
    ("Rio Grande Machines", 3),
    ("Texan Electrical Works", 4),
    ("Bluebonnet Controls", 3),
    ("Lone Star Power", 3),
    ("Quantum Ridge Labs", 3),
    ("Fermion Research", 2),
    ("Qubit Forge", 2),
]

INDIA_CITIES = [
    ("Bangalore", "Karnataka"),
    ("Bengaluru", "Karnataka"),
    ("Whitefield, Bangalore", "Karnataka"),
    ("Koramangala, Bangalore", "Karnataka"),
    ("Electronic City, Bangalore", "Karnataka"),
]

TEXAS_CITIES = [
    ("Austin", "Texas"),
    ("Dallas", "Texas"),
    ("Houston", "Texas"),
    ("San Antonio", "Texas"),
    ("Fort Worth", "Texas"),
    ("Plano", "Texas"),
    ("Irving", "Texas"),
    ("Round Rock", "Texas"),
]

DATA_TITLES = (
    ["Data Analyst"] * 22
    + ["Business Data Analyst"] * 9
    + ["BI Analyst"] * 8
    + ["Analytics Analyst"] * 8
    + ["Data Analytics Specialist"] * 7
    + ["Senior Data Analyst"] * 10
    + ["Junior Data Analyst"] * 7
    + ["Business Intelligence Analyst"] * 7
)

SOFTWARE_TITLES = (
    ["Software Engineer"] * 16
    + ["Software Developer"] * 9
    + ["Backend Developer"] * 8
    + ["Full Stack Engineer"] * 7
    + ["Senior Software Engineer"] * 8
    + ["Application Developer"] * 4
    + ["Frontend Engineer"] * 3
)

CIVIL_TITLES = (
    ["Civil Engineer"] * 9
    + ["Site Engineer"] * 5
    + ["Structural Engineer"] * 4
    + ["Project Engineer"] * 2
)
MECHANICAL_TITLES = (
    ["Mechanical Engineer"] * 9 + ["Design Engineer"] * 5 + ["Manufacturing Engineer"] * 4
)
ELECTRICAL_TITLES = (
    ["Electrical Engineer"] * 7 + ["Electrical Design Engineer"] * 5 + ["Control Engineer"] * 2
)
DATA_ENGINEER_TITLES = ["Data Engineer"] * 4 + ["Analytics Engineer"] * 2 + ["ETL Developer"] * 2
SALES_ENGINEER_TITLES = ["Sales Engineer"] * 3 + ["Pre-Sales Engineer"] * 2


def _weighted_companies(rng: random.Random, count: int) -> list[str]:
    names = [name for name, weight in COMPANIES for _ in range(weight)]
    return [rng.choice(names) for _ in range(count)]


def _select_skills(
    rng: random.Random, pool: list[tuple[str, float]], minimum: int = 4
) -> list[str]:
    selected = [name for name, probability in pool if rng.random() < probability]
    if len(selected) < minimum:
        remaining = [name for name, _ in pool if name not in selected]
        selected.extend(rng.sample(remaining, k=min(minimum - len(selected), len(remaining))))
    rng.shuffle(selected)
    return selected


def _salary_for(
    rng: random.Random,
    *,
    country: str,
    seniority: str,
    family: str,
    no_salary_probability: float,
) -> dict[str, Any]:
    if rng.random() < no_salary_probability:
        return {}
    currency = default_currency(country)
    if country == "in":
        base = {
            "junior": (500_000, 850_000),
            "mid": (850_000, 1_650_000),
            "senior": (1_800_000, 3_000_000),
        }.get(seniority, (850_000, 1_650_000))
    elif family == "software":
        base = {
            "junior": (85_000, 115_000),
            "mid": (110_000, 165_000),
            "senior": (155_000, 225_000),
        }.get(seniority, (110_000, 165_000))
    elif family in {"civil", "mechanical", "electrical"}:
        base = {
            "junior": (65_000, 85_000),
            "mid": (82_000, 115_000),
            "senior": (110_000, 145_000),
        }.get(seniority, (82_000, 115_000))
    else:
        base = (80_000, 130_000)
    low = int(rng.randint(base[0], int(base[1] * 0.82)))
    high = int(rng.randint(int(low * 1.08), base[1]))
    predicted = rng.random() < 0.08
    payload: dict[str, Any] = {
        "salary_min": low,
        "salary_max": high,
        "salary_currency": currency,
        "salary_period": "year",
        "salary_is_predicted": predicted,
        "salary_source": "fixture",
    }
    # Deliberately mix periods so normalisation is exercised.
    if country == "in" and rng.random() < 0.06:
        payload.update(
            salary_min=round(low / 12, -3),
            salary_max=round(high / 12, -3),
            salary_period="month",
        )
    if country == "us" and family == "software" and rng.random() < 0.10:
        payload.update(
            salary_min=round(low / 2080, 2),
            salary_max=round(high / 2080, 2),
            salary_period="hour",
        )
    return payload


def _description(
    rng: random.Random,
    *,
    title: str,
    company: str,
    city: str,
    skills: list[str],
    family: str,
    mode: str,
    salary_text: str = "",
) -> str:
    skill_phrase = (
        ", ".join(skills[:-1]) + f" and {skills[-1]}"
        if len(skills) > 1
        else (skills[0] if skills else "")
    )
    mode_sentence = {
        "remote": "This role can be performed remotely.",
        "hybrid": f"This is a hybrid role, with two days a week in the {city} office.",
        "onsite": f"This is an on-site role in {city}.",
    }[mode]

    if family == "data":
        team = rng.choice(["product", "marketing", "finance", "operations", "customer success"])
        bi = rng.choice(["Power BI", "Tableau", "Looker"])
        warehouse = rng.choice(["Snowflake", "BigQuery", "Redshift", "Databricks"])
        return (
            f"{company} is hiring a {title} in {city}. You will build {bi} dashboards, write SQL against "
            f"{warehouse}, and turn analysis into decisions for the {team} team. The role requires {skill_phrase}. "
            f"You will present findings to senior stakeholders and improve how the team measures performance. "
            f"{mode_sentence} {salary_text}"
        ).strip()
    if family == "software":
        product = rng.choice(
            [
                "payments platform",
                "customer portal",
                "analytics product",
                "logistics platform",
                "mobile app",
            ]
        )
        return (
            f"{company} builds a {product} used by thousands of customers. We are looking for a {title} to design, "
            f"ship and operate services in production. The stack includes {skill_phrase}. You will review code, "
            f"partner with product and design, and improve reliability. {mode_sentence} {salary_text}"
        ).strip()
    if family == "civil":
        return (
            f"{company} is delivering infrastructure projects across {city}. The {title} will prepare designs, "
            f"review structural calculations and coordinate with contractors on site. Requirements include {skill_phrase}. "
            f"You will work with project managers and ensure work meets safety and quality standards. {mode_sentence}"
        ).strip()
    if family == "mechanical":
        return (
            f"{company} is expanding its {city} manufacturing team. The {title} will own mechanical design, "
            f"run tolerance analysis and support production ramp-up. Requirements include {skill_phrase}. "
            f"You will work cross-functionally with quality and operations. {mode_sentence}"
        ).strip()
    if family == "electrical":
        return (
            f"{company} needs an {title} to design and commission electrical systems at customer sites in {city}. "
            f"Requirements include {skill_phrase}. You will review schematics, support controls testing and "
            f"ensure compliance with safety standards. {mode_sentence}"
        ).strip()
    if family == "data_engineer":
        return (
            f"{company} is hiring a {title} to build reliable data pipelines for analytics and machine learning. "
            f"You will work with {skill_phrase}, own data quality and partner with analysts. {mode_sentence}"
        ).strip()
    if family == "sales_engineer":
        return (
            f"{company} is hiring a {title} to support enterprise sales in {city}. You will run technical discovery, "
            f"build demos and translate customer requirements for product. Requirements include {skill_phrase}. "
            f"{mode_sentence}"
        ).strip()
    return (
        f"{company} is hiring a {title} in {city}. The role requires {skill_phrase}. "
        f"You will collaborate with stakeholders and deliver measurable outcomes. {mode_sentence}"
    ).strip()


def _posting(
    *,
    scenario: str,
    index: int,
    title: str,
    company: str,
    city: str,
    state: str,
    country: str,
    family: str,
    skills: list[str],
    created_days_ago: int,
    mode: str,
    salary: dict[str, Any],
) -> dict[str, Any]:
    salary_text = ""
    if salary and salary.get("salary_period") == "year" and country == "in":
        lo = salary["salary_min"] / 100_000
        hi = salary["salary_max"] / 100_000
        salary_text = f"Compensation: ₹{lo:.0f}-{hi:.0f} LPA."
    return {
        "id": f"fx-{scenario}-{index:04d}",
        "title": title,
        "company": company,
        "city": city,
        "state": state,
        "country": country,
        "description": _description(
            random.Random(index + 17),
            title=title,
            company=company,
            city=city,
            skills=skills,
            family=family,
            mode=mode,
            salary_text=salary_text,
        ),
        "url": f"https://example-jobs.invalid/{scenario}/{index:04d}",
        "created_days_ago": created_days_ago,
        "contract_type": "permanent",
        "contract_time": "full_time",
        "category": family,
        "salary": salary,
        "mode": mode,
        "scenario": scenario,
    }


def _seniority_from_title(title: str) -> str:
    low = title.lower()
    if "senior" in low or "lead" in low or "principal" in low:
        return "senior"
    if "junior" in low or "entry" in low:
        return "junior"
    return "mid"


def generate_data_analyst(
    count: int = 78, *, scenario: str = "data_analyst"
) -> list[dict[str, Any]]:
    rng = random.Random(42)
    companies = _weighted_companies(rng, count)
    titles = [DATA_TITLES[i % len(DATA_TITLES)] for i in range(count)]
    rng.shuffle(titles)
    postings: list[dict[str, Any]] = []
    for index in range(count):
        title = titles[index]
        city, state = INDIA_CITIES[index % len(INDIA_CITIES)]
        mode = "remote" if index % 19 == 0 else ("hybrid" if index % 3 else "onsite")
        salary = _salary_for(
            rng,
            country="in",
            seniority=_seniority_from_title(title),
            family="data",
            no_salary_probability=0.32,
        )
        postings.append(
            _posting(
                scenario=scenario,
                index=index,
                title=title,
                company=companies[index],
                city=city,
                state=state,
                country="in",
                family="data",
                skills=_select_skills(rng, DATA_SKILLS),
                created_days_ago=rng.randint(0, 49),
                mode=mode,
                salary=salary,
            )
        )
    return postings


def generate_texas_engineers() -> list[dict[str, Any]]:
    rng = random.Random(7)
    specs: list[tuple[str, list[str], list[tuple[str, float]], str]] = []
    specs += [("software", SOFTWARE_TITLES, SOFTWARE_SKILLS, "software") for _ in range(1)]
    titles: list[tuple[str, str, list[tuple[str, float]]]] = []
    titles += [(t, "software", SOFTWARE_SKILLS) for t in SOFTWARE_TITLES]
    titles += [(t, "civil", CIVIL_SKILLS) for t in CIVIL_TITLES]
    titles += [(t, "mechanical", MECHANICAL_SKILLS) for t in MECHANICAL_TITLES]
    titles += [(t, "electrical", ELECTRICAL_SKILLS) for t in ELECTRICAL_TITLES]
    titles += [(t, "data_engineer", DATA_ENGINEER_SKILLS) for t in DATA_ENGINEER_TITLES]
    titles += [(t, "sales_engineer", SALES_ENGINEER_SKILLS) for t in SALES_ENGINEER_TITLES]

    companies = _weighted_companies(rng, len(titles))
    postings: list[dict[str, Any]] = []
    for index, (title, family, pool) in enumerate(titles):
        if family == "software":
            city, state = TEXAS_CITIES[index % 8]
            # Keep Austin intentionally thin so the sample run exercises a broaden retry.
            if city == "Austin":
                pass
            mode = "remote" if index % 17 == 0 else ("hybrid" if index % 4 == 0 else "onsite")
        else:
            city, state = TEXAS_CITIES[index % 8]
            mode = "onsite"
        salary = _salary_for(
            rng,
            country="us",
            seniority=_seniority_from_title(title),
            family=family,
            no_salary_probability=0.38 if family == "software" else 0.28,
        )
        postings.append(
            _posting(
                scenario="engineer_texas",
                index=index,
                title=title,
                company=companies[index],
                city=city,
                state=state,
                country="us",
                family=family,
                skills=_select_skills(rng, pool),
                created_days_ago=rng.randint(0, 55),
                mode=mode,
                salary=salary,
            )
        )
    return postings


def generate_niche() -> list[dict[str, Any]]:
    companies = [
        "Quantum Ridge Labs",
        "Fermion Research",
        "Qubit Forge",
        "Nimbus Analytics",
        "Cedar AI",
        "Bluebonnet Tech",
    ]
    titles = [
        "Quantum Computing Researcher",
        "Quantum Algorithm Researcher",
        "Quantum Software Engineer",
    ]
    postings: list[dict[str, Any]] = []
    for index in range(6):
        title = titles[index % len(titles)]
        salary = (
            {
                "salary_min": 165_000 + index * 5_000,
                "salary_max": 220_000 + index * 5_000,
                "salary_currency": "USD",
                "salary_period": "year",
                "salary_is_predicted": False,
                "salary_source": "fixture",
            }
            if index < 3
            else {}
        )
        postings.append(
            _posting(
                scenario="niche",
                index=index,
                title=title,
                company=companies[index],
                city="Austin" if index % 2 else "Remote",
                state="Texas",
                country="us",
                family="data",
                skills=[
                    "Python",
                    "Machine Learning",
                    "Quantum Computing",
                    "TensorFlow",
                    "Communication",
                ],
                created_days_ago=index * 6,
                mode="hybrid" if index % 2 else "remote",
                salary=salary,
            )
        )
    return postings


def generate_generic(
    role: str, location: str, country: str, count: int = 48
) -> list[dict[str, Any]]:
    rng = random.Random(hash(role + location) % 10_000)
    companies = _weighted_companies(rng, count)
    common = [
        ("SQL", 0.5),
        ("Python", 0.45),
        ("Excel", 0.42),
        ("Communication", 0.6),
        ("Stakeholder Management", 0.4),
        ("Project Management", 0.32),
        ("Agile", 0.3),
        ("Data Visualization", 0.25),
        ("AWS", 0.2),
        ("Git", 0.28),
    ]
    city = location.split(",")[0].strip() or country_name(country)
    postings: list[dict[str, Any]] = []
    for index in range(count):
        title = role if index % 4 else f"Senior {role}"
        salary = _salary_for(
            rng,
            country=country,
            seniority="senior" if index % 4 == 0 else "mid",
            family="generic",
            no_salary_probability=0.35,
        )
        postings.append(
            _posting(
                scenario="generic",
                index=index,
                title=title,
                company=companies[index],
                city=city,
                state="",
                country=country,
                family="generic",
                skills=_select_skills(rng, common),
                created_days_ago=rng.randint(0, 50),
                mode="remote" if index % 9 == 0 else ("hybrid" if index % 3 else "onsite"),
                salary=salary,
            )
        )
    return postings


GENERIC_STOPWORDS = {
    "senior",
    "junior",
    "lead",
    "principal",
    "staff",
    "mid",
    "entry",
    "level",
    "the",
    "and",
    "of",
    "for",
    "in",
    "at",
    "a",
    "an",
}


def _query_tokens(query: str) -> list[str]:
    import re

    tokens = [t for t in re.findall(r"[a-z0-9+#.]+", query.lower()) if t not in GENERIC_STOPWORDS]
    return tokens or [query.lower()]


def _score_match(posting: dict[str, Any], tokens: list[str]) -> tuple[int, float]:
    title = posting["title"].lower()
    description = posting["description"].lower()
    title_hits = sum(1 for token in tokens if token in title)
    desc_hits = sum(1 for token in tokens if token in description)
    phrase = " ".join(tokens) in title
    score = title_hits * 3 + desc_hits * 0.6 + (6 if phrase else 0)
    return title_hits + (1 if desc_hits else 0), score


def _matches_query(posting: dict[str, Any], query: str) -> tuple[bool, float]:
    tokens = _query_tokens(query)
    hits, score = _score_match(posting, tokens)
    # Deliberately permissive: real job-board keyword search is noisy too.
    # The graph's relevance node is responsible for filtering the noise.
    required = 1 if len(tokens) <= 2 else 2
    return hits >= required, score


# City aliases deliberately do NOT include their state. A metro search must stay
# metro-level so the graph's "thin data -> broaden" branch can widen it later.
# Otherwise an Austin query would silently match every Texas posting, which is
# exactly the bug that makes a broaden retry impossible to demonstrate.
CITY_ALIASES = {
    "bangalore": {"bangalore", "bengaluru"},
    "bengaluru": {"bangalore", "bengaluru"},
    "austin": {"austin"},
    "dallas": {"dallas"},
    "houston": {"houston"},
    "san antonio": {"san antonio"},
    "fort worth": {"fort worth"},
    "plano": {"plano"},
    "irving": {"irving"},
    "round rock": {"round rock"},
    "new york": {"new york"},
    "london": {"london"},
    "manchester": {"manchester"},
    "san francisco": {"san francisco"},
    "mumbai": {"mumbai"},
    "hyderabad": {"hyderabad"},
    "pune": {"pune"},
    "chennai": {"chennai"},
}

BROAD_ALIASES = {
    "karnataka": {"karnataka", "bangalore", "bengaluru"},
    "maharashtra": {"maharashtra", "mumbai", "pune"},
    "telangana": {"telangana", "hyderabad"},
    "tamil nadu": {"tamil nadu", "chennai"},
    "texas": {"texas", "tx"},
    "tx": {"texas", "tx"},
    "california": {"california", "ca"},
    "new york state": {"new york"},
    "england": {"england"},
    "india": {"india"},
    "in": {"india"},
    "united states": {"united states", "us", "usa"},
    "us": {"united states", "us", "usa"},
    "usa": {"united states", "us", "usa"},
    "united kingdom": {"united kingdom", "uk", "gb"},
    "uk": {"united kingdom", "uk", "gb"},
    "gb": {"united kingdom", "uk", "gb"},
    "remote": {"remote"},
}


def _alias_present(key: str, low: str) -> bool:
    """Word-boundary match so 'us' does not match 'austin' and 'in' not 'india'."""

    import re

    return re.search(rf"(?<![a-z]){re.escape(key)}(?![a-z])", low) is not None


def _location_tokens(location: str) -> set[str]:
    low = location.lower()
    cities: set[str] = set()
    for key, values in CITY_ALIASES.items():
        if _alias_present(key, low):
            cities |= values
    if cities:
        return cities
    tokens: set[str] = set()
    for key, values in BROAD_ALIASES.items():
        if _alias_present(key, low):
            tokens |= values
    if not tokens:
        tokens = {t for t in re.split(r"[,\s]+", low) if len(t) > 1}
    return tokens


def _matches_location(posting: dict[str, Any], location: str) -> bool:
    if not location:
        return True
    tokens = _location_tokens(location)
    if tokens & {"remote"}:
        return posting.get("mode") == "remote" or "remote" in str(posting.get("city", "")).lower()
    haystack = " ".join(str(posting.get(key, "")) for key in ("city", "state", "country")).lower()
    if posting.get("country") == "in":
        haystack += " india"
    if posting.get("country") == "us":
        haystack += " united states usa us"
    return any(token in haystack for token in tokens)


@dataclass
class FixtureClient:
    scenario: str | None = None
    source: str = "fixture (synthetic)"
    now: datetime = field(default_factory=lambda: datetime.now(UTC))

    def resolve_scenario(self, query: str, location: str, country: str) -> str:
        if self.scenario:
            return self.scenario
        low = f"{query} {location} {country}".lower()
        if "quantum" in low or "niche" in low:
            return "niche"
        if "massive" in low:
            return "massive"
        if (
            "analyst" in low
            or "analytics" in low
            or "bangalore" in low
            or "bengaluru" in low
            or country == "in"
        ):
            return "data_analyst"
        if (
            "engineer" in low
            or "developer" in low
            or "texas" in low
            or any(city.lower() in low for city, _ in TEXAS_CITIES)
        ):
            return "engineer_texas"
        return "generic"

    def _dataset(
        self, scenario: str, query: str, location: str, country: str
    ) -> list[dict[str, Any]]:
        if scenario == "data_analyst":
            return generate_data_analyst()
        if scenario == "massive":
            # Sized so that a >200-posting batch analysis is actually exercised.
            return generate_data_analyst(count=340, scenario="massive")
        if scenario == "engineer_texas":
            return generate_texas_engineers()
        if scenario == "niche":
            return generate_niche()
        return generate_generic(query, location, country)

    def search(
        self,
        *,
        query: str,
        location: str = "",
        country: str = "in",
        max_days_old: int = 30,
        page: int = 1,
        results_per_page: int = 50,
    ) -> SearchResponse:
        scenario = self.resolve_scenario(query, location, country)
        dataset = self._dataset(scenario, query, location, country)
        candidates: list[tuple[float, dict[str, Any]]] = []
        for posting in dataset:
            if posting.get("created_days_ago", 0) > max_days_old:
                continue
            if not _matches_location(posting, location):
                continue
            matched, score = _matches_query(posting, query)
            if matched:
                candidates.append((score, posting))
        candidates.sort(key=lambda item: (-item[0], item[1]["created_days_ago"]))
        filtered = [item[1] for item in candidates]
        total = len(filtered)
        start = max(0, (page - 1) * results_per_page)
        page_items = filtered[start : start + results_per_page]

        postings: list[dict[str, Any]] = []
        for item in page_items:
            created = self.now - timedelta(days=int(item["created_days_ago"]))
            postings.append(
                {
                    "external_id": item["id"],
                    "title": item["title"],
                    "company": item["company"],
                    "location": f"{item['city']}, {item['state']}".strip(", "),
                    "description": item["description"],
                    "url": item["url"],
                    "created": created,
                    "salary_min": item["salary"].get("salary_min"),
                    "salary_max": item["salary"].get("salary_max"),
                    "salary_currency": item["salary"].get(
                        "salary_currency", default_currency(country)
                    ),
                    "salary_period": item["salary"].get("salary_period"),
                    "salary_is_predicted": bool(item["salary"].get("salary_is_predicted", False)),
                    "salary_source": item["salary"].get("salary_source"),
                    "contract_type": item.get("contract_type"),
                    "contract_time": item.get("contract_time"),
                    "category": item.get("category"),
                    "source": "fixture",
                    "search_query": query,
                    "search_location": location,
                    "found_by": [query],
                }
            )
        return SearchResponse(
            postings=postings,
            total=total,
            page=page,
            source=self.source,
            scenario=scenario,
        )
