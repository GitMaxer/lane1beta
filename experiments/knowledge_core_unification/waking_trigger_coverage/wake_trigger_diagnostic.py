"""Independent detached diagnostic for PR103 wake-trigger coverage.

This does not grant native authority. The caller must independently verify actual
public train-only observation/score receipts, owner and source provenance. The
diagnostic joins those receipts; hashes here are comparison identifiers, not
cryptographic authentication of arbitrary callers. No state mutation or fit.
"""
import math
from dataclasses import dataclass

ROLES=("CONTENT","STOP")
STATUSES=("EXACT_EOS","INCORRECT","UNAVAILABLE")
def require(value, reason):
    if not value: raise ValueError(reason)
def sha(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)
def key(x):return type(x) is str and bool(x)
def tick(x):return type(x) is int and x>=0
def number(x):return type(x) in (float,int) and math.isfinite(x)

@dataclass(frozen=True)
class Scope:
    prior_owner: str
    prior_projector: str
    prior_tick: int
    current_owner: str
    current_projector: str
    current_tick: int
    def validate(self):
        require(all(sha(x) for x in (self.prior_owner,self.prior_projector,self.current_owner,self.current_projector))
                and tick(self.prior_tick) and tick(self.current_tick) and self.current_tick>=self.prior_tick,"invalid scope")

def two_rows(rows):
    require(type(rows) is list and len(rows)==2 and all(type(r) is dict for r in rows),"missing paired positions")
    require([r.get("position") for r in rows]==[0,1] and all(type(r["position"]) is int for r in rows)
            and tuple(r.get("role") for r in rows)==ROLES and all(sha(r.get("feature")) and number(r.get("margin")) for r in rows),
            "invalid paired position/role/feature/margin")
    return [r["margin"] for r in rows], tuple(r["feature"] for r in rows)

def index_rows(rows, roster, scope, current):
    require(type(rows) is list and all(type(r) is dict for r in rows),"invalid receipt list")
    result={}; receipts=set()
    own=scope.current_owner if current else scope.prior_owner
    project=scope.current_projector if current else scope.prior_projector
    when=scope.current_tick if current else scope.prior_tick
    for r in rows:
        k=r.get("key");ident=r.get("receipt")
        require(key(k) and k in roster and k not in result and sha(ident) and ident not in receipts,
                "unknown, duplicate or unbound receipt")
        require(r.get("split")=="train" and r.get("source")==roster[k] and r.get("owner")==own
                and r.get("projector")==project and tick(r.get("tick")) and r["tick"]==when,
                "wrong source/owner/projector/clock/split")
        if current:
            require(r.get("kind")=="DETACHED_SAME_FEATURE_RESCORE","not an independent rescore receipt")
            two_rows(r.get("positions"))
        else:
            require(r.get("kind")=="NATIVE_FREE_WAKE" and r.get("status") in STATUSES,"not an actual wake observation")
            if r["status"]=="EXACT_EOS":
                margins,_=two_rows(r.get("positions"))
                require(min(margins)>0,"exact acquired pair lacks positive margins")
            # Incorrect/unavailable are distinct observed outcomes, not a basis
            # to fabricate missing complete feature pairs or score them.
            else:
                require("positions" not in r or r["positions"] is None,"nonexact pair cannot supply complete prior geometry")
        result[k]=r;receipts.add(ident)
    return result

def audit_wake_trigger(scope, roster, prior_receipts, current_receipts, stored_ticks, claim):
    """Report complete observed interference or explicit abstention.
    The roster is the FULL earlier-family train-key inventory from current scope.
    Current score receipts must be independently measured for every *actually*
    previously correct old pair, even if the donor claims no trigger and skips fit.
    Stored dedup timestamps never substitute for observation chronology.
    """
    require(type(scope) is Scope,"invalid scope");scope.validate()
    require(type(roster) is dict and all(key(k) and sha(v) for k,v in roster.items()),"invalid train roster")
    require(type(stored_ticks) is dict and set(stored_ticks)<=set(roster),"invalid stored history")
    for hist in stored_ticks.values():
        require(type(hist) is list and all(tick(t) and t<=scope.prior_tick for t in hist) and all(a<b for a,b in zip(hist,hist[1:])),
                "invalid stored clock")
    prior=index_rows(prior_receipts,roster,scope,False)
    current=index_rows(current_receipts,roster,scope,True)
    # A rescore cannot claim target authority from a missing/incorrect wake.
    eligible={k for k,r in prior.items() if r["status"]=="EXACT_EOS"}
    require(set(current)<=eligible,"current receipt has no actual prior exact pair")
    require(not ({r["receipt"] for r in prior.values()} & {r["receipt"] for r in current.values()}),"replayed wake receipt as rescore")
    before={};after={}
    for k in sorted(eligible&set(current)):
        old,f=two_rows(prior[k]["positions"]);new,g=two_rows(current[k]["positions"])
        require(f==g,"rescore feature or role changed")
        require(prior[k]["receipt"]!=current[k]["receipt"],"replayed observation as rescore")
        before[k]=old;after[k]=new
    missing_prior=sorted(set(roster)-set(prior));missing_rescore=sorted(eligible-set(current))
    stale_but_observed=sorted(k for k in eligible if stored_ticks.get(k) and stored_ticks[k][-1]<scope.prior_tick)
    missing_stored_but_observed=sorted(k for k in eligible if not stored_ticks.get(k))
    observed_nonexact={status:sorted(k for k,r in prior.items() if r["status"]==status) for status in STATUSES[1:]}
    degraded=sorted(k for k in before if min(after[k])<=0)
    result=dict(requested=len(roster),prior_observed=len(prior),eligible=sorted(eligible),rescored=sorted(before),
        missing_prior=missing_prior,missing_rescore=missing_rescore,stale_but_observed=stale_but_observed,
        missing_stored_but_observed=missing_stored_but_observed,observed_nonexact=observed_nonexact,verified_degraded=degraded,complete=False,claim_matches=False)
    if missing_prior or missing_rescore:
        return dict(result,status="ABSTAIN_INCOMPLETE_WITNESS")
    require(type(claim) is dict,"invalid donor claim")
    for block in ("prior","current"):
        d=claim.get(block)
        require(type(d) is dict and all(key(k) and type(v) is list and len(v)==2 and all(number(x) for x in v) for k,v in d.items()),"invalid claimed margins")
    require(type(claim.get("degraded")) is list and all(key(k) for k in claim["degraded"]) and len(set(claim["degraded"]))==len(claim["degraded"]),"invalid claimed degraded keys")
    invariant=(claim.get("prior")==before and claim.get("current")==after
            and type(claim.get("degraded")) is list and sorted(claim["degraded"])==degraded)
    return dict(result,complete=True,claim_matches=invariant,
                status="MATCHED_INTERFERENCE_DIAGNOSTIC" if invariant else "INCONSISTENT_TRIGGER_COVERAGE")
