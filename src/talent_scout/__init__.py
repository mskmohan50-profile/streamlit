"""Talent Market Scout: a human-in-the-loop talent market research agent."""

import warnings

# Importing the LangChain meta-package (via langchain_core.globals) installs
# "default" filters for LangChain deprecation warnings at the front of the
# warning list. Import it first, then override the one noisy notice below.
import langchain  # noqa: F401

# LangGraph 0.6 emits a pending-deprecation notice about ``allowed_objects``
# every time its checkpoint serializer is imported. It is harmless and would
# otherwise print on every CLI/UI run, so keep the console clean for demos.
warnings.filterwarnings(
    "ignore",
    message=r"The default value of `allowed_objects` will change.*",
    category=PendingDeprecationWarning,
)

from talent_scout.models import HiringRequest, MarketBrief, ScoutResult  # noqa: E402

__all__ = ["HiringRequest", "MarketBrief", "ScoutResult"]
__version__ = "1.0.0"
