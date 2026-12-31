"""Research-only retention admission from independently issued native receipts.

A held-out cohort is a *contract*, not an observed success counter. This code
does not learn, change physiology, mask EOS or assert authority for an input.
The caller must authenticate native receipts and bind them to a checkpoint.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import math

EOS = 50256

def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def pin(value):
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("invalid digest")
    return value

def tokens(value):
    if type(value) is not list or any(type(i) is not int or not 0 <= i < EOS for i in value):
        raise ValueError("invalid surface token sequence")
    return tuple(value)

def normalize(rows):
    """Refuse duplicate source identity, malformed labels and unverifiable EOS.
    'correct' is an observed convenience field, never an authority.
    """
    if type(rows) is not dict:
        raise ValueError("invalid cohort")
    result = {}
    for group, items in rows.items():
        if type(group) is not str or type(items) is not list:
            raise ValueError("invalid cohort")
        for r in items:
            if type(r) is not dict:
                raise ValueError("invalid cohort row")
            source = pin(r["source"])
            if source in result:
                raise ValueError("duplicate source")
            target = None if r["target"] is None else tokens(r["target"])
            if target == ():
                raise ValueError("empty positive target")
            actual = tokens(r["actual"])
            if type(r["eos"]) is not bool:
                raise ValueError("invalid EOS")
            if type(r["finish"]) is not str or (r["finish"] == "learned_eos" and not r["eos"]):
                raise ValueError("inconsistent finish receipt")
            natural = r["eos"] and r["finish"] == "learned_eos"
            active = None
            if "score" in r:
                scores = r["score"]
                if type(scores) is not list or not scores:
                    raise ValueError("missing score receipt")
                for i, s in enumerate(scores):
                    if type(s["pos"]) is not int or s["pos"] != i or type(s["active"]) is not bool:
                        raise ValueError("invalid score trace")
                    pin(s["base"])
                    pin(s["logits"])
                    if not s["active"] and s["base"] != s["logits"]:
                        raise ValueError("inactive adapter changed score")
                if natural and len(scores) != len(actual) + 1:
                    raise ValueError("incomplete natural trajectory")
                active = any(s["active"] for s in scores)
            onset = None
            if "events" in r:
                events = r["events"]
                if type(events) is not list or not events:
                    raise ValueError("missing native events")
                if natural and len(events) != len(actual) + 1:
                    raise ValueError("incomplete native event trajectory")
                for i, e in enumerate(events):
                    if type(e) is not dict:
                        raise ValueError("invalid event")
                    pin(e["logit_sha"]); pin(e["feature"])
                    if type(e["event"]) is not bool:
                        raise ValueError("invalid event")
                    if ("pos" in e and (type(e["pos"]) is not int or e["pos"] != i)):
                        raise ValueError("unordered event trajectory")
                    if any(type(e[k]) is not int or not 0 <= e[k] <= EOS for k in ("target", "top")):
                        raise ValueError("invalid native token identity")
                    values = [e["target_logit"], e["eos_logit"], e["margin_eos"], e["margin_rival"]]
                    if any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
                        raise ValueError("nonfinite margin")
                    if not math.isclose(values[0]-values[1], values[2], rel_tol=0., abs_tol=2e-6) or values[3]>values[2]+2e-6:
                        raise ValueError("inconsistent rival margin")
                    if values[3] > 2e-6 and e["top"] != e["target"]:
                        raise ValueError("positive margin disagrees with top")
                    # The P341 trace supplies rank. Preserve the numerical
                    # margin/tie policy if no rank was emitted by another producer.
                    if "target_rank" in e:
                        rank = e["target_rank"]
                        if (type(rank) is not int or not 1 <= rank <= EOS+1
                                or (e["top"] == e["target"] and rank != 1)
                                or (e["top"] != e["target"] and values[3] > 2e-6)):
                            raise ValueError("invalid native rank")
                if "score" in r and (len(events) != len(scores)
                        or any(e["logit_sha"] != s["logits"] for e,s in zip(events,scores))):
                    raise ValueError("score/event receipt mismatch")
                e = events[0]
                if target is None or e["target"] != target[0]:
                    raise ValueError("onset target mismatch")
                onset = (e["event"], float(e["margin_rival"]), e["top"])
            result[source] = (group, target, actual, natural, active, onset)
    return result

@dataclass(frozen=True)
class Plan:
    owner: str
    baseline_state: str
    baseline: tuple
    required_counts: tuple
    sha: str

    @classmethod
    def issue(cls, owner, baseline_state, rows, *, required_counts):
        pin(owner); pin(baseline_state)
        data = normalize(rows)
        if not data or any(v[0] not in ("old", "oldfresh") or v[1] is None for v in data.values()):
            raise ValueError("old qualification only")
        if set(required_counts) != {"old", "oldfresh"} or any(type(n) is not int or n <= 0 for n in required_counts.values()):
            raise ValueError("explicit nonempty old cohorts required")
        if {g:sum(v[0]==g for v in data.values()) for g in required_counts} != required_counts:
            raise ValueError("baseline cohort cardinality mismatch")
        manifest = tuple(sorted((k, *v) for k,v in data.items()))
        counts = tuple(sorted(required_counts.items()))
        return cls(owner, baseline_state, manifest, counts, digest([owner, baseline_state, manifest, counts]))

def assess(plan, owner, candidate_state, rows, *, expected_plan):
    """Compare every baseline source; never authorize an unseen candidate row.
    Separate observed retention, baseline qualification, margin diagnostics and
    full scientific admission (which additionally requires new/held/negative).
    """
    pin(owner); pin(candidate_state)
    if type(plan) is not Plan or pin(expected_plan) != plan.sha or plan.owner != owner or digest([plan.owner,plan.baseline_state,plan.baseline,plan.required_counts]) != plan.sha:
        raise ValueError("foreign or modified plan")
    candidate = normalize(rows)
    expected = {r[0]:r[1:] for r in plan.baseline}
    if set(candidate) != set(expected):
        raise ValueError("candidate cohort mismatch")
    lost, recovered, old_adapter, unverified_adapter, warnings = [], [], [], [], []
    counts = {}
    for source, prior in expected.items():
        g,t,a,n,active,margin=prior
        gg,tt,aa,nn,ac,mm=candidate[source]
        if (g,t)!=(gg,tt):
            raise ValueError("candidate source/target changed")
        before=(a==t and n); after=(aa==t and nn)
        d=counts.setdefault(g,dict(total=0,baseline=0,candidate=0,retained=0))
        d["total"]+=1;d["baseline"]+=before;d["candidate"]+=after;d["retained"]+=before and after
        if before and not after:
            lost.append(source)
        if not before and after:
            recovered.append(source)
        if ac is True or active is True:
            old_adapter.append(source)
        if ac is None or active is None:
            unverified_adapter.append(source)
        if before and margin is not None and mm is not None:
            event0,m0,top0=margin;event1,m1,top1=mm
            # Reserve is measured in logit units, not normalized by spikes.
            # The ratio is diagnostic; no threshold selected on these outcomes.
            warnings.append(dict(source=source, baseline_margin=m0, candidate_margin=m1,
                                 displacement=m1-m0, event=event1, top=top1,
                                 crossed_zero=m0>0 and m1<=0,
                                 event_lost=event0 and not event1))
    qualified=all(v["baseline"]==v["total"] for v in counts.values()) and set(counts)=={"old","oldfresh"}
    return dict(plan=plan.sha, candidate_state=candidate_state, counts=counts,
                baseline_qualified=qualified, preserved=not lost, lost=lost,recovered=recovered,
                old_adapter=old_adapter, unverified_adapter=unverified_adapter,
                old_gate=qualified and not lost and not old_adapter and not unverified_adapter,
                margin_diagnostics=warnings)
