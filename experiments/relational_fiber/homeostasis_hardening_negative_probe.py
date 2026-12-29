"""Independent old-vs-hardened actual fixture controls.
Run with exact original and hardened modules separately loaded under the same names.
"""
from dataclasses import replace
import hashlib,json
from test_genome_homeostasis_hardening import RFC16HardeningTests
from genome_homeostasis import PairedCredit,AUDIT_PERIOD
from homeostasis_audit import run_policy,alias_control

def probe():
    c=PairedCredit();bad=0
    for i in range(60):
        try:c.observe("stable",(100+i,100),.1);bad+=1
        except ValueError:pass
    base,m,a,b,k,alt=RFC16HardeningTests._certified()
    # Actual source test worlds explicitly named verified-0..11. Their
    # closed order is known independently of the patched cursor field.
    last=int(m.alias_state[k]["last"].split("-")[-1])+1
    n=0
    while m.home_cursor+1-last<AUDIT_PERIOD or m.home_cursor%AUDIT_PERIOD==0:
        RFC16HardeningTests._drive(base,m,a,alt,f"neg-cold-{n}",2300+n);n+=1
    before=m.home_cursor;assert before%AUDIT_PERIOD!=0
    proof=m.proofs[k];m.proofs[k]=replace(proof,shift=tuple(v+.1 for v in proof.shift))
    ticket,receipt=RFC16HardeningTests._drive(base,m,a,b,"neg-overdue",2399)
    return dict(invalid_accepted=bad,credit_entries=len(c.stats),absent_worlds=n,last_actual_audit=last,
                next_issue_cursor=before,off_schedule=before%AUDIT_PERIOD!=0,
                revoked=k in receipt["alias_revoked"],loss=receipt["losses"][b],
                fallback_raw=receipt["reconstructed_gene_rows"]==0)

def full_policy():
    # Consolidation disabled in matched policy audit, so valid credit
    # hardening must not change any actual issued outcome or checkpoint.
    result,checkpoints=run_policy(1531)
    raw=json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return dict(raw_sha=hashlib.sha256(raw).hexdigest(),
                checkpoint_hashes={k:hashlib.sha256(v).hexdigest() for k,v in checkpoints.items()},
                summary=result["summary"],comparisons=result["comparisons"],worlds=result["worlds"])

def alias_kernel():
    r=alias_control()
    return {k:v for k,v in r.items() if k!="records"}
