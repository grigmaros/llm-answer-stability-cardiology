#!/usr/bin/env python3
"""Compare the results just written with those stored in expected_output/.

    python3 compare_with_expected.py RESULTS_DIR EXPECTED_DIR

JSON files are compared value by value (numbers to a relative tolerance of 1e-6); the block 'meta', which holds file
hashes, is left out. Tables (CSV) and printed output (TXT) are compared number by number with the same tolerance, so
that a difference in the last digits between versions of the numerical libraries is not reported as a difference.
"""
import json
import math
import re
import sys
from pathlib import Path

res, exp = Path(sys.argv[1]), Path(sys.argv[2])
TOL = 1e-6
NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
bad = 0


def close(x, y):
    return math.isclose(x, y, rel_tol=TOL, abs_tol=1e-9) or (math.isnan(x) and math.isnan(y))


def walk(x, y, path, out):
    if isinstance(x, dict) and isinstance(y, dict):
        for k in sorted(set(x) | set(y)):
            if path == "" and k == "meta":
                continue
            if k not in x or k not in y:
                out.append(path + "/" + k + ": on one side only")
            else:
                walk(x[k], y[k], path + "/" + k, out)
    elif isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            out.append(path + ": lists of different length")
        else:
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, "%s[%d]" % (path, i), out)
    elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool) and not isinstance(y, bool):
        if not close(float(x), float(y)):
            out.append("%s: %r against %r" % (path, x, y))
    elif x != y:
        out.append("%s: %r against %r" % (path, x, y))


def text_differences(a, b):
    """Lines that differ in their words, or in a number by more than the tolerance."""
    la, lb = a.splitlines(), b.splitlines()
    if len(la) != len(lb):
        return ["%d lines against %d" % (len(la), len(lb))]
    out = []
    for i, (u, v) in enumerate(zip(la, lb), 1):
        if u == v:
            continue
        nu, nv = NUM.findall(u), NUM.findall(v)
        if NUM.sub("#", u) != NUM.sub("#", v) or len(nu) != len(nv) or not all(close(float(p), float(q)) for p, q in zip(nu, nv)):
            out.append("line %d" % i)
    return out


files = sorted(p for p in exp.rglob("*") if p.is_file())
for e in files:
    r = res / e.relative_to(exp)
    if not r.exists():
        print("MISSING   %s" % e.relative_to(exp))
        bad += 1
        continue
    if e.suffix == ".json":
        out = []
        walk(json.loads(r.read_text(encoding="utf-8")), json.loads(e.read_text(encoding="utf-8")), "", out)
    else:
        out = text_differences(r.read_text(encoding="utf-8"), e.read_text(encoding="utf-8"))
    print("%-9s %s%s" % ("same" if not out else "DIFFERS", e.relative_to(exp), "" if not out else "   " + "; ".join(out[:5])))
    bad += bool(out)
print("\n%d files compared with %s; %d differ" % (len(files), exp, bad))
sys.exit(1 if bad else 0)
