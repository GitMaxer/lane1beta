#!/usr/bin/env python3
"""Actual native CA3 component A/B on identical analog source vectors.

Controlled source-only fixture, not native language or trained Flat. No
teacher labels, answer ids or learned output. Pure source-address attribution.
"""
import argparse,json,hashlib,itertools
from pathlib import Path
import numpy as np
import torch

from knowledge_core import Evidence
from address import AddressAuthority
from bank import ContextBank
from test_context import fixture,request,row,owner,ROLES
from writer import ReadoutBanks,ReadoutMath
from pilot_scope import capture_bank,Registry,PilotScope,LiteralOccurrence
from ziwago.organism.trainer_handoff import data_sha256


def require(ok, message):
    if not ok: raise RuntimeError(message)


def main_seed(seed):
    k=fixture(seed);o=owner(seed);a=AddressAuthority(k);bank=ContextBank(o,a,capacity=32)
    baseline=capture_bank(o);stock=capture_bank(o);reg=Registry();legacy=PilotScope(o,reg,32);legacy_rows=()
    pre=data_sha256(o.export_state_dict())
    # Same unit query for all 16 inputs by design: the writer/lookup collision
    # challenge is isolated from geometry. Distinct axes, not output labels.
    rng=np.random.default_rng(seed);v=rng.normal(size=64);q=(v/np.linalg.norm(v)).astype(np.float32)
    values=list(itertools.product(("Ada",),("Mia","Ivy","Leo","Noa"),("north","south"),("sends","receives")))
    data=[];reqs=[];index_checks=0
    for i,axes in enumerate(values):
        row(k,"world",f"event-{i}",axes);reqs.append(request(k,"world",axes))
    for i,r in enumerate(reqs):
        require(a.qualify(r)==a.qualify(r,use_index=False),"post index vs full scan");index_checks+=1
        legacy_span=r.spans[0]
        lr=LiteralOccurrence("world",f"literal-{i}",0,f"legacy-{i}",r.raw,
                             legacy_span.start,legacy_span.end,"agent","person","Ada")
        reg.add(lr)
        j=ReadoutBanks._imprint_ca3_pole(stock,torch.from_numpy(q.copy()),list(r.raw),[],1.)
        st=legacy.stage(o,baseline,legacy_rows,lr,q,list(r.raw),[],1.)
        require(st is not None and legacy.validate_stage(o,baseline,legacy_rows,st),"legacy stage")
        baseline,legacy_rows=st.bank,st.rows
        s=bank.prepare(o,r,q);require(s is not None,"orange stage");index=bank.commit(o,s)
        data.append(dict(address=a.qualify(r).address.axes,address_sha=a.qualify(r).address.digest,
                         stock_row=j,legacy_row=st.row,orange_row=index,raw=r.raw.decode(),
                         physical_query_sha=data_sha256(torch.from_numpy(q.copy())),
                         source_proof=s.proof,write_parent=s.prior_digest,write_result=s.result_digest,
                         input_spans=[dict(role=w.cue.role,identity=w.cue.identity,start=w.start,end=w.end,query_id=w.cue.query_id,witnesses=w.cue.witnesses)for w in r.spans]))
    _,snapshot,entries=bank.snapshot(o);require(len(entries)==16,"unexpected orange bank count")
    for i,r in enumerate(reqs):
        d=bank.read(o,r,q);same=request(k,"world",values[i],order=(2,0,3,1),prefix=b"new wrapper")
        require(a.qualify(same)==a.qualify(same,use_index=False),"held post index vs full scan");index_checks+=1
        dd=bank.read(o,same,q);before=bank.snapshot(o)[1]
        s=bank.prepare(o,same,q);require(s is not None and s.status=="MERGE","same-key transfer")
        ref=before.clone([i]);ReadoutBanks._imprint_ca3_pole(ref,torch.from_numpy(q.copy()),list(same.raw),[],1.)
        bank.commit(o,s);after=bank.snapshot(o)[1]
        unchanged=sum(all(torch.equal(getattr(before,f)[j],getattr(after,f)[j])for f in
                          ("w_ca3_attractors","w_ca3_sdr","w_ca3_salience")) for j in range(16) if i!=j)
        singleton=all(torch.equal(getattr(ref,f)[0],getattr(after,f)[i])for f in
                      ("w_ca3_attractors","w_ca3_sdr","w_ca3_salience")) and torch.equal(ref.sdr_column_usage,after.sdr_column_usage)
        require(d.row==dd.row==i and s.row==i and singleton and unchanged==15,"scoped read/merge parity")
        data[i].update(read=d.row,held_surface_read=dd.row,held_surface_merge=s.row,
                       eligible=list(dd.eligible),native_resonance=dd.resonance,
                       exact_singleton=singleton,unrelated_rows_unchanged=unchanged,held_raw=same.raw.decode(),
                       merge_parent=s.prior_digest,merge_result=s.result_digest)
    # Exact current proof invalidates matching entry, but not other contexts.
    old=bank.snapshot(o)[1].digest()
    k.observe(Evidence("world","retract-first","event-0","w0","group-a",0,"retract"))
    for r in reqs:
        require(a.qualify(r)==a.qualify(r,use_index=False),"retracted post index vs full scan");index_checks+=1
    outcomes=[bank.read(o,r,q)for r in reqs]
    require(outcomes[0].row is None and all(v.row==i for i,v in enumerate(outcomes[1:],1)),"revocation scope")
    require(old==bank.snapshot(o)[1].digest() and pre==data_sha256(o.export_state_dict()),"owner mutated")
    def pairs(field):
        return sum(x[field]==y[field]for x,y in itertools.combinations(data,2))
    return dict(seed=seed,cases=data,unique_rows=dict(stock=len(stock.w_ca3_attractors),
                legacy=len(baseline.w_ca3_attractors),orange=len(entries)),
                same_row_cross_address_pairs=dict(stock=pairs("stock_row"),legacy=pairs("legacy_row"),orange=pairs("orange_row")),
                revocation=[dict(status=v.status,row=v.row)for v in outcomes],owner_unchanged=True,
                bank_digest_after_revoke=old,source_only=True,index_full_scan_exact=index_checks,release_permitted=False)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1)
    results=[main_seed(seed)for seed in (7101,7103,7109)]
    body=json.dumps(dict(status="complete",panels=results),indent=2,sort_keys=True)+"\n"
    a.out.write_text(body)
    print("actual native component",len(results),"seeds",sum(len(p["cases"])for p in results),"addresses")
    print("SHA256",hashlib.sha256(body.encode()).hexdigest())
