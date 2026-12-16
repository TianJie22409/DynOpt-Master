"""Standalone deterministic writing-norm compliance checker for a LaTeX manuscript directory.

Usage:
    python scripts/check_norm.py <manuscript_project_dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dynopt.tools.paper import run_writing_norm_compliance_audit


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python scripts/check_norm.py <manuscript_project_dir>", file=sys.stderr)
        return 2
    project_dir = Path(sys.argv[1]).resolve()
    norm_id = Path(__file__).resolve().parents[1].name
    report = run_writing_norm_compliance_audit(project_dir, norm_id=norm_id)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
