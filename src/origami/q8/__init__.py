"""Q8 (R08 / R16 tool calling), built as pre-registered in ``docs/experiment-log.md`` ("Q8 pre-registration").

Every registered failure raises :class:`Q8Stop`; the runner stops on it, writes the reason and exits.
Nothing in this package retries a failed request or writes an error record.
"""

from __future__ import annotations

TOOL_CALL_ID = 151657  # `<tool_call>` in both Q8 GGUFs
SEED = 20261213
METHODS = ("generation", "pick")


class Q8Stop(RuntimeError):
    """A failure the pre-registration lists: the run stops before the next request."""
