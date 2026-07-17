#!/usr/bin/env python3
"""Harness <-> question sync checker.

Every coding question `<name>.md` is verified by an executable sibling
`<name>.harness.py` whose header records the SHA-256 of the question file at
verification time. This script reports:

  STALE      question changed after its harness last verified it -> re-verify,
             then re-stamp with --stamp
  ORPHANED   harness whose sibling question file is missing
  UNCOVERED  coding question (filename contains 'coding') with no harness
  IN-SYNC    hash matches

Usage:
  python3 validation/harness/check_sync.py            # report only
  python3 validation/harness/check_sync.py --run      # also execute in-sync harnesses
  python3 validation/harness/check_sync.py --stamp F  # re-stamp harness F after re-verifying it

Exit code is non-zero if anything is STALE, ORPHANED, or UNCOVERED.
"""
import hashlib
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
PYTHON = REPO / ".venv" / "bin" / "python"
SHA_RE = re.compile(r"^# QUESTION-SHA256: (\S+)", re.M)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stamp(harness: Path) -> None:
    q = harness.with_name(harness.name.replace(".harness.py", ".md"))
    if not q.exists():
        sys.exit(f"cannot stamp: sibling question {q} missing")
    text = harness.read_text()
    text = SHA_RE.sub(f"# QUESTION-SHA256: {sha(q)}", text, count=1)
    text = re.sub(r"^# VERIFIED: \S+", f"# VERIFIED: {__import__('datetime').date.today()}", text, count=1, flags=re.M)
    harness.write_text(text)
    print(f"stamped {harness.relative_to(REPO)}")


def main() -> int:
    if "--stamp" in sys.argv:
        stamp(Path(sys.argv[sys.argv.index("--stamp") + 1]).resolve())
        return 0
    run = "--run" in sys.argv

    stale, orphaned, uncovered, ok = [], [], [], []
    harnesses = sorted(REPO.glob("0*/*/questions/*/*.harness.py"))
    for h in harnesses:
        q = h.with_name(h.name.replace(".harness.py", ".md"))
        if not q.exists():
            orphaned.append(h)
            continue
        m = SHA_RE.search(h.read_text())
        if not m or m.group(1) != sha(q):
            stale.append(h)
        else:
            ok.append(h)
    covered = {h.with_name(h.name.replace(".harness.py", ".md")) for h in harnesses}
    coding_name = re.compile(r"(^|_)coding(_|$)")  # segment match: not 'encoding'
    for q in REPO.glob("0*/*/questions/*/*.md"):
        if coding_name.search(q.stem) and q not in covered:
            uncovered.append(q)

    print(f"harnesses: {len(harnesses)} | in-sync: {len(ok)} | stale: {len(stale)} | "
          f"orphaned: {len(orphaned)} | uncovered coding questions: {len(uncovered)}")
    for label, items in (("STALE", stale), ("ORPHANED", orphaned), ("UNCOVERED", uncovered)):
        for p in items:
            print(f"  {label}: {p.relative_to(REPO)}")

    failures = []
    if run:
        print("\nexecuting in-sync harnesses...")
        for h in ok:
            r = subprocess.run([str(PYTHON), str(h)], capture_output=True, text=True, timeout=180)
            status = "PASS" if r.returncode == 0 else "FAIL"
            if r.returncode != 0:
                failures.append(h)
            print(f"  {status} {h.relative_to(REPO)}")
            if r.returncode != 0:
                print("    " + (r.stderr.strip().splitlines() or ["(no stderr)"])[-1])
        print(f"\nexecuted {len(ok)}: {len(ok) - len(failures)} pass, {len(failures)} fail")

    return 1 if (stale or orphaned or uncovered or failures) else 0


if __name__ == "__main__":
    sys.exit(main())
