"""Small, dependency-free geography helpers.

Adzuna needs an ISO-2 country plus a free-text ``where``. The user should not
have to know that, so we infer the country from city/state/country names and
default the reporting currency. Unknown places fall back to the configured
country and are recorded as an assumption.
"""

from __future__ import annotations

from dataclasses import dataclass

SUPPORTED_COUNTRIES: dict[str, str] = {
    "gb": "United Kingdom",
    "us": "United States",
    "at": "Austria",
    "au": "Australia",
    "be": "Belgium",
    "br": "Brazil",
    "ca": "Canada",
    "ch": "Switzerland",
    "de": "Germany",
    "es": "Spain",
    "fr": "France",
    "in": "India",
    "it": "Italy",
    "mx": "Mexico",
    "nl": "Netherlands",
    "nz": "New Zealand",
    "pl": "Poland",
    "sg": "Singapore",
    "za": "South Africa",
}

COUNTRY_CURRENCY: dict[str, str] = {
    "gb": "GBP",
    "us": "USD",
    "at": "EUR",
    "au": "AUD",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "za": "ZAR",
}

CURRENCY_SYMBOLS: dict[str, str] = {
    "INR": "₹",
    "USD": "$",
    "GBP": "£",
    "EUR": "€",
    "AUD": "A$",
    "CAD": "C$",
    "SGD": "S$",
    "NZD": "NZ$",
    "CHF": "CHF ",
    "BRL": "R$",
    "MXN": "MX$",
    "PLN": "zł",
    "ZAR": "R",
}

COUNTRY_ALIASES: dict[str, str] = {
    "india": "in",
    "bharat": "in",
    "united states": "us",
    "usa": "us",
    "u.s.": "us",
    "u.s.a.": "us",
    "america": "us",
    "united kingdom": "gb",
    "uk": "gb",
    "england": "gb",
    "scotland": "gb",
    "wales": "gb",
    "canada": "ca",
    "australia": "au",
    "germany": "de",
    "deutschland": "de",
    "france": "fr",
    "netherlands": "nl",
    "holland": "nl",
    "singapore": "sg",
    "new zealand": "nz",
    "south africa": "za",
    "ireland": "gb",  # Adzuna has no IE endpoint; closest supported market
    "spain": "es",
    "italy": "it",
    "poland": "pl",
    "brazil": "br",
    "mexico": "mx",
    "switzerland": "ch",
    "austria": "at",
    "belgium": "be",
}

CITY_COUNTRY: dict[str, str] = {
    # India
    "bangalore": "in",
    "bengaluru": "in",
    "mumbai": "in",
    "bombay": "in",
    "delhi": "in",
    "new delhi": "in",
    "noida": "in",
    "gurgaon": "in",
    "gurugram": "in",
    "hyderabad": "in",
    "pune": "in",
    "chennai": "in",
    "madras": "in",
    "kolkata": "in",
    "calcutta": "in",
    "ahmedabad": "in",
    "jaipur": "in",
    "kochi": "in",
    "cochin": "in",
    "coimbatore": "in",
    "indore": "in",
    "chandigarh": "in",
    "trivandrum": "in",
    "thiruvananthapuram": "in",
    "mysore": "in",
    "mysuru": "in",
    "nagpur": "in",
    "surat": "in",
    "vadodara": "in",
    # United States
    "austin": "us",
    "dallas": "us",
    "fort worth": "us",
    "houston": "us",
    "san antonio": "us",
    "new york": "us",
    "nyc": "us",
    "brooklyn": "us",
    "seattle": "us",
    "san francisco": "us",
    "bay area": "us",
    "los angeles": "us",
    "chicago": "us",
    "boston": "us",
    "atlanta": "us",
    "denver": "us",
    "phoenix": "us",
    "philadelphia": "us",
    "san diego": "us",
    "washington dc": "us",
    "washington, dc": "us",
    "miami": "us",
    "portland": "us",
    "raleigh": "us",
    "charlotte": "us",
    "nashville": "us",
    "detroit": "us",
    "minneapolis": "us",
    "salt lake city": "us",
    "salt lake": "us",
    # UK
    "london": "gb",
    "manchester": "gb",
    "birmingham": "gb",
    "leeds": "gb",
    "glasgow": "gb",
    "edinburgh": "gb",
    "bristol": "gb",
    "liverpool": "gb",
    "sheffield": "gb",
    "nottingham": "gb",
    "cambridge": "gb",
    "oxford": "gb",
    "cardiff": "gb",
    "belfast": "gb",
    # Canada
    "toronto": "ca",
    "vancouver": "ca",
    "montreal": "ca",
    "calgary": "ca",
    "ottawa": "ca",
    "edmonton": "ca",
    "waterloo": "ca",
    # Australia
    "sydney": "au",
    "melbourne": "au",
    "brisbane": "au",
    "perth": "au",
    "adelaide": "au",
    "canberra": "au",
    # Europe / Asia
    "berlin": "de",
    "munich": "de",
    "münchen": "de",
    "hamburg": "de",
    "frankfurt": "de",
    "cologne": "de",
    "paris": "fr",
    "lyon": "fr",
    "amsterdam": "nl",
    "rotterdam": "nl",
    "madrid": "es",
    "barcelona": "es",
    "milan": "it",
    "rome": "it",
    "warsaw": "pl",
    "krakow": "pl",
    "são paulo": "br",
    "sao paulo": "br",
    "mexico city": "mx",
    "zurich": "ch",
    "vienna": "at",
    "brussels": "be",
    "dublin": "gb",
}

US_STATES: dict[str, str] = {
    "alabama": "AL",
    "alaska": "AK",
    "arizona": "AZ",
    "arkansas": "AR",
    "california": "CA",
    "colorado": "CO",
    "connecticut": "CT",
    "delaware": "DE",
    "florida": "FL",
    "georgia": "GA",
    "hawaii": "HI",
    "idaho": "ID",
    "illinois": "IL",
    "indiana": "IN",
    "iowa": "IA",
    "kansas": "KS",
    "kentucky": "KY",
    "louisiana": "LA",
    "maine": "ME",
    "maryland": "MD",
    "massachusetts": "MA",
    "michigan": "MI",
    "minnesota": "MN",
    "mississippi": "MS",
    "missouri": "MO",
    "montana": "MT",
    "nebraska": "NE",
    "nevada": "NV",
    "new hampshire": "NH",
    "new jersey": "NJ",
    "new mexico": "NM",
    "new york state": "NY",
    "north carolina": "NC",
    "north dakota": "ND",
    "ohio": "OH",
    "oklahoma": "OK",
    "oregon": "OR",
    "pennsylvania": "PA",
    "rhode island": "RI",
    "south carolina": "SC",
    "south dakota": "SD",
    "tennessee": "TN",
    "texas": "TX",
    "utah": "UT",
    "vermont": "VT",
    "virginia": "VA",
    "washington state": "WA",
    "west virginia": "WV",
    "wisconsin": "WI",
    "wyoming": "WY",
}
US_STATE_CODES = set(US_STATES.values())

INDIAN_STATES = {
    "andhra pradesh",
    "arunachal pradesh",
    "assam",
    "bihar",
    "chhattisgarh",
    "goa",
    "gujarat",
    "haryana",
    "himachal pradesh",
    "jharkhand",
    "karnataka",
    "kerala",
    "madhya pradesh",
    "maharashtra",
    "manipur",
    "meghalaya",
    "mizoram",
    "nagaland",
    "odisha",
    "punjab",
    "rajasthan",
    "sikkim",
    "tamil nadu",
    "telangana",
    "tripura",
    "uttar pradesh",
    "uttarakhand",
    "west bengal",
}

CANADIAN_PROVINCES = {
    "ontario",
    "quebec",
    "british columbia",
    "alberta",
    "manitoba",
    "saskatchewan",
    "nova scotia",
    "new brunswick",
    "newfoundland",
    "prince edward island",
}

AUSTRALIAN_STATES = {
    "new south wales",
    "victoria",
    "queensland",
    "western australia",
    "south australia",
    "tasmania",
    "australian capital territory",
    "northern territory",
}

BROAD_LOCATION_WORDS = {
    "remote",
    "anywhere",
    "nationwide",
    "national",
    "global",
    "worldwide",
    "pan india",
    "all india",
    "statewide",
    "metro",
    "region",
    "multiple locations",
}

COUNTRY_DISPLAY_SUFFIX = {
    "in": "India",
    "us": "United States",
    "gb": "United Kingdom",
    "ca": "Canada",
    "au": "Australia",
    "de": "Germany",
    "fr": "France",
    "nl": "Netherlands",
    "sg": "Singapore",
}


@dataclass(frozen=True)
class LocationGuess:
    country_code: str
    broad: bool
    matched: str
    reason: str


def _normalise(text: str) -> str:
    return " ".join(text.lower().replace("–", "-").replace("—", "-").split()).strip(" ,.")


def infer_country(location: str | None, explicit: str | None = None) -> LocationGuess | None:
    if explicit:
        code = explicit.strip().lower()
        if code in SUPPORTED_COUNTRIES:
            return LocationGuess(
                code, is_broad_location(location or ""), code, "explicit country code"
            )
    if not location:
        return None
    text = _normalise(location)
    if not text:
        return None

    # Country name anywhere in the string.
    for alias, code in sorted(COUNTRY_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if alias in text:
            return LocationGuess(code, is_broad_location(text), alias, "country name")

    # US state full names and two-letter codes (e.g. "Austin, TX").
    for state in sorted(US_STATES, key=len, reverse=True):
        if state in text:
            return LocationGuess("us", is_broad_location(text), state, "US state")
    for token in text.replace(",", " ").split():
        if token.upper() in US_STATE_CODES and len(token) == 2:
            return LocationGuess("us", is_broad_location(text), token.upper(), "US state code")

    if any(state in text for state in INDIAN_STATES):
        return LocationGuess("in", is_broad_location(text), "Indian state", "Indian state")
    if any(province in text for province in CANADIAN_PROVINCES):
        return LocationGuess(
            "ca", is_broad_location(text), "Canadian province", "Canadian province"
        )
    if any(state in text for state in AUSTRALIAN_STATES):
        return LocationGuess("au", is_broad_location(text), "Australian state", "Australian state")

    # Cities (longest first so "new york" beats "york" if it existed).
    for city, code in sorted(CITY_COUNTRY.items(), key=lambda kv: -len(kv[0])):
        if city in text:
            return LocationGuess(code, is_broad_location(text), city, "city")

    return None


def is_broad_location(location: str) -> bool:
    text = _normalise(location)
    if not text:
        return True
    if text in BROAD_LOCATION_WORDS:
        return True
    if any(word in text for word in ("nationwide", "statewide", "remote", "anywhere", "global")):
        return True
    if text in US_STATES or text in US_STATE_CODES or text.upper() in US_STATE_CODES:
        return True
    if text in INDIAN_STATES or text in CANADIAN_PROVINCES or text in AUSTRALIAN_STATES:
        return True
    return text in COUNTRY_ALIASES


def default_currency(country_code: str | None, fallback: str = "USD") -> str:
    return COUNTRY_CURRENCY.get((country_code or "").lower(), fallback)


def country_name(code: str) -> str:
    return SUPPORTED_COUNTRIES.get(code.lower(), code.upper())


def expand_location(location: str, country_code: str | None) -> str:
    """Add a country for display when the input is just a city/state."""
    location = (location or "").strip()
    if not location:
        return country_name(country_code) if country_code else ""
    low = _normalise(location)
    if low in COUNTRY_ALIASES or low in SUPPORTED_COUNTRIES:
        return country_name(low if low in SUPPORTED_COUNTRIES else COUNTRY_ALIASES[low])
    if country_code and country_code in COUNTRY_DISPLAY_SUFFIX:
        country = COUNTRY_DISPLAY_SUFFIX[country_code]
        # "Austin, TX" and "New York, NY" already carry the country implicitly.
        if country_code == "us" and (
            low.endswith(("tx", "ca", "ny", "wa", "il", "ma", "fl", "co", "ga", "nc", "az"))
            or low.split(",")[-1].strip().upper() in US_STATE_CODES
        ):
            return location
        if country.lower() not in low:
            return f"{location}, {country}"
    return location


def location_scope_options(location: str) -> list[str]:
    text = _normalise(location)
    if text == "texas" or text == "tx":
        return ["Austin metro", "Dallas-Fort Worth", "Houston", "Statewide (Texas)"]
    if text in {"india", "nationwide", "pan india"}:
        return ["Bangalore", "Mumbai", "Delhi NCR", "Hyderabad", "Nationwide (India)"]
    if text in {"united states", "usa", "us", "nationwide"}:
        return ["New York metro", "San Francisco Bay Area", "Austin", "Nationwide (US)"]
    if text in {"united kingdom", "uk", "england"}:
        return ["London", "Manchester", "Birmingham", "Nationwide (UK)"]
    if text == "remote" or text in {"anywhere", "global"}:
        return ["Remote (India)", "Remote (US)", "Remote (UK)", "Remote (global)"]
    if text in US_STATES or text.upper() in US_STATE_CODES:
        return [f"{location.title()} statewide", "Pick a metro", "Nationwide (US)"]
    return [f"{location.title()} metro", f"{location.title()} statewide", "Nationwide"]


def city_from_scope_answer(answer: str) -> str | None:
    """Map common clarification answers to an Adzuna-friendly ``where`` value."""
    a = _normalise(answer)
    if not a:
        return None
    if "statewide" in a or "whole state" in a or "all of" in a:
        return None  # caller keeps the broad location
    if "nationwide" in a or "national" in a:
        return None
    mapping = {
        "austin": "Austin, TX",
        "dallas": "Dallas, TX",
        "fort worth": "Fort Worth, TX",
        "houston": "Houston, TX",
        "san antonio": "San Antonio, TX",
        "bangalore": "Bangalore",
        "bengaluru": "Bangalore",
        "mumbai": "Mumbai",
        "delhi": "Delhi",
        "ncr": "Delhi NCR",
        "hyderabad": "Hyderabad",
        "london": "London",
        "manchester": "Manchester",
        "birmingham": "Birmingham",
        "new york": "New York, NY",
        "bay area": "San Francisco, CA",
        "san francisco": "San Francisco, CA",
    }
    for key, value in mapping.items():
        if key in a:
            return value
    return None
