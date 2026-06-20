"""Three-agent writing pipeline on Google ADK.

Importing ``agent`` exposes ``root_agent``, which is the entry point ADK's
``adk web`` / ``adk run`` tooling looks for when it loads this package.
"""

from . import agent
from .agent import root_agent

__all__ = ["agent", "root_agent"]
