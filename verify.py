"""Compare results regenerated in data/ with the published results (default results_published/; pass results_published_v8 for the earlier pipeline)."""
import json, os, sys

def flat(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flat(v, f"{p}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from flat(v, f"{p}[{i}]")
    else:
        yield p, o

REF = sys.argv[1] if len(sys.argv) > 1 else "results_published"
bad = 0
for f in sorted(os.listdir(REF)):
    if not os.path.exists(os.path.join("data", f)):
        print(f"{f}: not regenerated"); bad += 1; continue
    a = dict(flat(json.load(open(os.path.join("data", f)))))
    b = dict(flat(json.load(open(os.path.join(REF, f)))))
    d = [k for k in set(a) | set(b) if a.get(k) != b.get(k)]
    print(f"{f}: {len(b)} values, {len(d)} differ")
    bad += bool(d)
sys.exit(1 if bad else 0)
