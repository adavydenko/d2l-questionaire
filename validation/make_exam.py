#!/usr/bin/env python3
"""Build answer-free exam sheets for the student-experiment workflow.

For each topic/variant, copies every question file into
validation/exam/<slug>--<variant>/ with everything from the first
answer/explanation heading onward removed, and prints the unit manifest
(JSON) to pass as the workflow's `units` arg.

Usage:
  python3 validation/make_exam.py                      # all topics
  python3 validation/make_exam.py "01-chapter_preliminaries/06 - autograd" ...
"""
import json
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXAM = REPO / "validation" / "exam"
MAX_UNIT = 18  # questions per student session

CUT = re.compile(
    r"^\s{0,3}(#{1,4}\s*)?\**\s*(correct\s+answer|expected\s+answer|answer\s*key|answer|solution|"
    r"sample\s+answer|model\s+answer|detailed\s+explanation|explanation|grading\s+rubric)\b", re.I)
SKIP = re.compile(r"readme|summary|research_plan|complete_content|00_complete_index|\.harness\.py$", re.I)


def slugify(topic_dir: Path) -> str:
    names = {"01": "01-preliminaries", "02": "02-linreg", "03": "03-linclass",
             "04": "04-mlp", "05": "05-builders"}
    ch = names[topic_dir.parent.name.split("-chapter_")[0]]
    return f"{ch}--{re.sub(r'[^a-zA-Z0-9_-]', '', topic_dir.name)}"


def main() -> int:
    wanted = [REPO / a for a in sys.argv[1:]] or None
    units, nocut = [], []
    for qdir in sorted(REPO.glob("0*/*/questions")):
        topic = qdir.parent
        if wanted and topic not in wanted:
            continue
        for variant in ("free", "pro"):
            vdir = qdir / variant
            if not vdir.is_dir():
                continue
            files = [p for p in sorted(vdir.glob("*.md")) if not SKIP.search(p.name)]
            if not files:
                continue
            outdir = EXAM / f"{slugify(topic)}--{variant}"
            if outdir.exists():
                shutil.rmtree(outdir)
            outdir.mkdir(parents=True)
            kept = 0
            for p in files:
                lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
                cut_at = next((i for i, ln in enumerate(lines) if CUT.match(ln)), None)
                if cut_at is None or len("\n".join(lines[:cut_at]).strip()) < 80:
                    nocut.append(str(p.relative_to(REPO)))
                    continue
                (outdir / p.name).write_text("\n".join(lines[:cut_at]).rstrip() + "\n")
                kept += 1
            for s in range(0, kept, MAX_UNIT):
                units.append({"slug": slugify(topic), "variant": variant,
                              "examDir": str(outdir), "origDir": str(vdir),
                              "start": s + 1, "end": min(s + MAX_UNIT, kept)})
    print(json.dumps({"units": units, "excluded_no_clean_cut": nocut}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
