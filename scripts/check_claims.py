"""Verify that every repository path cited in TASK_LEDGER.json exists.

Run from the repository root: py -3 scripts/check_claims.py
Exits non-zero when the ledger points at a file that is not in the tree, which is
how fabricated evidence entries were caught before.
"""
import json
import pathlib
import re
import sys

root = pathlib.Path(".")
ledger = json.loads((root / "TASK_LEDGER.json").read_text(encoding="utf-8"))
missing = []
for task in ledger["tasks"]:
    for evidence in task.get("evidence", []):
        for token in re.findall(r"[A-Za-z0-9_./*\-]+", evidence):
            if "/" not in token:
                continue
            if "*" in token:
                if not list(root.glob(token)):
                    missing.append((task["id"], evidence, token))
                continue
            if "." not in token.split("/")[-1]:
                continue  # prose such as run/chat, not a path
            if not (root / token).exists():
                missing.append((task["id"], evidence, token))

# Markdown: every backticked repo path with a source/document extension must exist.
code_span = re.compile(r"`([^`\s]+?\.(?:cpp|hpp|h|json|sh|jsonc|md))`")
skip_prefix = ("sdmc:", "dist/", "build/", "switch/TegraNova/", "assets/", "outputs/")
markdown_paths = 0
for doc in sorted(root.glob("*.md")) + sorted(root.glob("docs/*.md")) + sorted(root.glob("docs/**/*.md")):
    for lineno, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
        for token in code_span.findall(line):
            if token.startswith(skip_prefix) or "<" in token or "…" in token or "*" in token:
                continue
            if not (token.startswith(("src/", "include/", "tests/", "scripts/", "tools/", "switch/app/", "docs/", "data/"))):
                continue
            markdown_paths += 1
            if not (root / token).exists():
                missing.append((f"{doc}:{lineno}", "markdown", token))

if missing:
    for task_id, evidence, path in missing:
        print(f"MISSING {task_id}: {path} (cited as {evidence})")
    sys.exit(1)
print(f"ledger evidence paths OK ({len(ledger['tasks'])} tasks); markdown paths OK ({markdown_paths} checks)")
