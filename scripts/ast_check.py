#!/usr/bin/env python3
"""AST-parse every package file; used by CI as a syntax gate."""

import ast
import pathlib
import sys

failures = []
files = sorted(pathlib.Path("src/anagnost").glob("*.py"))
for path in files:
    try:
        ast.parse(path.read_text())
    except SyntaxError as exc:
        failures.append(f"{path}: {exc}")

if failures:
    print("\n".join(failures))
    sys.exit(1)

print(f"AST parse OK for {len(files)} files")