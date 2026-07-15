#!/usr/bin/env python3
"""Mechanical lint for d2l-questionaire question files.

Read-only over question files; writes validation/lint.json and prints a summary.
"""
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "lint.json"

DIFFICULTY_RE = re.compile(r"difficulty[^:\n]*:?\**\s*:?\s*\**\s*(easy|medium|hard)", re.I)
QTYPE_RE = re.compile(r"question\s*type\**\s*:?\s*\**\s*:?\s*([^\n*]+)", re.I)
ARTIFACT_PATTERNS = {
    "minimax_signature": re.compile(r"minimax\s+agent", re.I),
    "template_leftover": re.compile(r"\{\{[^}]*\}\}"),
    "ai_disclaimer": re.compile(r"as an ai\b", re.I),
}
SECTION_CHECKS = {
    "question": re.compile(r"^#{1,3}\s*\**\s*question", re.I | re.M),
    "answer": re.compile(r"^#{1,3}\s*\**\s*(correct\s+answer|answer|expected\s+answer)", re.I | re.M),
    "explanation": re.compile(r"^#{1,3}\s*\**\s*(detailed\s+)?explanation", re.I | re.M),
}

TARGET_DIST = {"easy": 0.30, "medium": 0.40, "hard": 0.20}


def normalize(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def question_stem(content: str) -> str:
    m = re.search(r"^#{1,3}\s*\**\s*question.*?$", content, re.I | re.M)
    if not m:
        return ""
    rest = content[m.end():]
    nxt = re.search(r"^#{1,3}\s", rest, re.M)
    return rest[: nxt.start()] if nxt else rest


def analyze_file(path: Path) -> dict:
    content = path.read_text(encoding="utf-8", errors="replace")
    issues = []
    if not content.strip():
        return {"file": str(path.relative_to(REPO)), "empty": True, "issues": ["empty file"]}
    for name, rx in SECTION_CHECKS.items():
        if not rx.search(content):
            issues.append(f"missing section: {name}")
    for name, rx in ARTIFACT_PATTERNS.items():
        if rx.search(content):
            issues.append(f"artifact: {name}")
    dm = DIFFICULTY_RE.search(content)
    tm = QTYPE_RE.search(content)
    if not dm:
        issues.append("no difficulty label")
    return {
        "file": str(path.relative_to(REPO)),
        "empty": False,
        "difficulty": dm.group(1).lower() if dm else None,
        "qtype": tm.group(1).strip() if tm else None,
        "stem": normalize(question_stem(content))[:600],
        "issues": issues,
    }


def main() -> None:
    topics = {}
    for qdir in sorted(REPO.glob("*/*/questions")):
        topic = str(qdir.parent.relative_to(REPO))
        variants = {}
        for variant in ("free", "pro"):
            vdir = qdir / variant
            if not vdir.is_dir():
                continue
            files = sorted(p for p in vdir.glob("*.md") if p.name.lower() != "readme.md")
            variants[variant] = [analyze_file(p) for p in files]
        topics[topic] = variants

    # near-duplicate detection within each topic (free vs pro and within-set)
    dup_report = {}
    for topic, variants in topics.items():
        entries = [(v, e) for v, files in variants.items() for e in files if e.get("stem")]
        dups = []
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                (v1, e1), (v2, e2) = entries[i], entries[j]
                a, b = e1["stem"], e2["stem"]
                if not a or not b or min(len(a), len(b)) < 40:
                    continue
                ratio = SequenceMatcher(None, a, b).ratio()
                if ratio >= 0.72:
                    dups.append({"a": e1["file"], "b": e2["file"], "similarity": round(ratio, 2),
                                 "pair": f"{v1}/{v2}"})
        if dups:
            dup_report[topic] = sorted(dups, key=lambda d: -d["similarity"])

    # difficulty distribution per topic/variant
    dist_report = {}
    for topic, variants in topics.items():
        for variant, files in variants.items():
            counts = {"easy": 0, "medium": 0, "hard": 0, "unlabeled": 0}
            for e in files:
                counts[e.get("difficulty") or "unlabeled"] += 1
            total = len(files)
            if total:
                dist_report[f"{topic} [{variant}]"] = {
                    "total": total, **counts,
                    "pct": {k: round(counts[k] / total, 2) for k in ("easy", "medium", "hard")},
                }

    flagged = [e for variants in topics.values() for files in variants.values()
               for e in files if e["issues"]]

    result = {
        "totals": {
            "topics": len(topics),
            "questions": sum(len(f) for v in topics.values() for f in v.values()),
            "free": sum(len(v.get("free", [])) for v in topics.values()),
            "pro": sum(len(v.get("pro", [])) for v in topics.values()),
            "flagged_by_lint": len(flagged),
        },
        "flagged": flagged,
        "near_duplicates": dup_report,
        "difficulty_distribution": dist_report,
        "target_distribution": TARGET_DIST,
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")

    t = result["totals"]
    print(f"topics={t['topics']} questions={t['questions']} (free={t['free']}, pro={t['pro']})")
    print(f"lint-flagged files: {t['flagged_by_lint']}")
    for e in flagged[:40]:
        print(f"  - {e['file']}: {', '.join(e['issues'])}")
    if len(flagged) > 40:
        print(f"  ... and {len(flagged) - 40} more (see lint.json)")
    ndup = sum(len(v) for v in dup_report.values())
    print(f"near-duplicate pairs (>=0.72 similarity): {ndup} across {len(dup_report)} topics")
    for topic, dups in list(dup_report.items())[:10]:
        for d in dups[:3]:
            print(f"  - [{d['similarity']}] {d['a']}  <->  {d['b']}")


if __name__ == "__main__":
    sys.exit(main())
