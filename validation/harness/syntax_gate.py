#!/usr/bin/env python3
"""Syntax-check every ```python block in every question file; build the
inventory of coding questions whose code should be executed."""
import ast
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
OUT = Path(__file__).resolve().parent

BLOCK_RE = re.compile(r"```python\n(.*?)```", re.S)
OUTPUT_CLAIM_RE = re.compile(r"predicted output|expected output|^output:|the output (is|would be)", re.I | re.M)

# lines that mark a block as intentionally incomplete (fill-in-the-blank etc.)
PLACEHOLDER_RE = re.compile(r"_{3,}|\.\.\.|# TODO|# YOUR CODE|<[A-Za-z_ ]+>")


def blocks(path: Path):
    return BLOCK_RE.findall(path.read_text(encoding="utf-8", errors="replace"))


def main() -> int:
    syntax_errors = []
    inventory = []
    n_files = n_blocks = 0
    for qdir in sorted(REPO.glob("0*/*/questions")):
        for p in sorted(qdir.rglob("*.md")):
            bs = blocks(p)
            if not bs:
                continue
            n_files += 1
            content = p.read_text(encoding="utf-8", errors="replace")
            file_errors = []
            for i, b in enumerate(bs, 1):
                n_blocks += 1
                if PLACEHOLDER_RE.search(b):
                    continue  # intentionally incomplete: not a syntax defect
                try:
                    ast.parse(b)
                except SyntaxError as e:
                    file_errors.append({"block": i, "line": e.lineno, "msg": e.msg,
                                        "text": (e.text or "").strip()[:120]})
            if file_errors:
                syntax_errors.append({"file": str(p.relative_to(REPO)), "errors": file_errors})
            is_coding = ("coding" in p.name.lower() or "answer_key" in p.name.lower()
                         or bool(OUTPUT_CLAIM_RE.search(content)))
            if is_coding:
                inventory.append({"file": str(p), "blocks": len(bs),
                                  "has_output_claim": bool(OUTPUT_CLAIM_RE.search(content))})

    result = {"files_with_code": n_files, "python_blocks": n_blocks,
              "syntax_errors": syntax_errors, "coding_inventory": inventory}
    (OUT / "syntax_gate.json").write_text(json.dumps(result, indent=1))
    print(f"files with python blocks: {n_files} | blocks: {n_blocks}")
    print(f"files with SYNTAX ERRORS: {len(syntax_errors)}")
    for s in syntax_errors[:20]:
        for e in s["errors"]:
            print(f"  - {s['file']} block {e['block']} line {e['line']}: {e['msg']} | {e['text']}")
    print(f"coding inventory (to execute): {len(inventory)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
