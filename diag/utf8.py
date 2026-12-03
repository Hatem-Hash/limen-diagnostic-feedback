"""Make sure Python runs in UTF-8 mode (Windows only matters).

LIMEN writes each candidate's code to a temporary file with the OS default encoding. On Windows that
is cp1252, so any non-ASCII character in LLM code (e.g. an arrow or dash in a comment) raises an
error and the candidate counts as crashed. The paper ran on Linux (UTF-8), where this cannot happen.
UTF-8 mode removes the difference without changing LIMEN's code.
"""

import subprocess
import sys


def ensure_utf8_mode():
    """Re-run the current script under `python -X utf8` unless already in UTF-8 mode."""
    if sys.flags.utf8_mode:
        return
    raise SystemExit(subprocess.call([sys.executable, "-X", "utf8"] + sys.argv))
