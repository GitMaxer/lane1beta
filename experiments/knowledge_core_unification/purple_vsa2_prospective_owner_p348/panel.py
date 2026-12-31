"""Recompute the prospective A-panel gate; the B confirmation is not read."""
from hashlib import sha256

def _tokens(x):
    if type(x) is not list or any(type(i) is not int or not 0 <= i < 50256 for i in x):
        raise ValueError("invalid surface token sequence")
    return tuple(x)

def score_panel(rows, manifest):
    """Exact source targets from the pre-training manifest, independent of free_correct."""
    if type(rows) is not list or type(manifest) is not dict:
        raise ValueError("invalid evaluation panel")
    seen=set();count=0
    for r in rows:
        key=r["source"]
        if key in seen or key not in manifest:
            raise ValueError("foreign or duplicate source")
        seen.add(key)
        target=_tokens(r["target"]);actual=_tokens(r["free_ids"])
        if not target or target != manifest[key]:
            raise ValueError("source target changed")
        if type(r["free_eos"]) is not bool or type(r["finish"]) is not str:
            raise ValueError("invalid EOS receipt")
        count+=int(actual==target and r["free_eos"] and r["finish"]=="learned_eos")
    if seen!=set(manifest):
        raise ValueError("incomplete evaluation panel")
    return count

def make_manifest(rows, encode):
    result={}
    for source,target in rows:
        key=sha256(source.encode()).hexdigest()
        if key in result:
            raise ValueError("duplicate preregistered source")
        result[key]=_tokens(list(encode(target)))
        if not result[key]:
            raise ValueError("missing preregistered target")
    return result
