"""Sync documented host-test counts: py -3 scripts/update_counts.py <tests> <checks>."""
import pathlib
import re
import sys

if len(sys.argv) != 3 or not all(a.isdigit() for a in sys.argv[1:]):
    print("usage: update_counts.py <tests> <checks>")
    raise SystemExit(2)
tests, checks = sys.argv[1], sys.argv[2]

FILES = ["README.md", "AGENTS.md", "HANDOFF.md", "TEST_REPORT.md", "CHANGELOG.md",
         "PROJECT_STATE.md", "TASK_LEDGER.json"]
patterns = [
    (r"\d+ tests?, \d+ checks", f"{tests} tests, {checks} checks"),
    (r"\d+ checks / \d+ tests", f"{checks} checks / {tests} tests"),
    (r"\d+ host tests / \d+ checks", f"{tests} host tests / {checks} checks"),
]
for name in FILES:
    path = pathlib.Path(name)
    data = path.read_text(encoding="utf-8")
    original = data
    for pattern, replacement in patterns:
        data = re.sub(pattern, replacement, data)
    if data != original:
        path.write_text(data, encoding="utf-8")
        print("updated", name)
