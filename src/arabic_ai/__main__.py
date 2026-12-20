"""Entry point for ``python -m arabic_ai``.

Delegates to :func:`arabic_ai.cli.main` so the package works with or
without an installed console script, and with or without the sibling
research modules (the CLI falls back to its built-in demo engines).
"""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
