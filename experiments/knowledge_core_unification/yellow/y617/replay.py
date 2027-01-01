"""Re-audit actual Y595 native archive and expose geometry-neutral canonical numeric field only."""
import argparse,json
from pathlib import Path
from dataclasses import replace
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.yellow.y595.audit import audit
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y585.epoch import replay_residual
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y617.receipt import _from_replayed_ledger
SEEDS=(28561,28563,28567)
def refuse(fn):
 try:fn()
 except (ValueError,TypeError):return True
 return False
def replay(path):
    aud=audit(path);raw=path.read_bytes();doc=json.loads(raw);seed=doc['seed'];assert aud['raw_sha']==sha256(raw).hexdigest() and seed in SEEDS
    w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));before=q.validate(m).payload
    tt=[tree(t) for t in doc['trees']];caps=tuple(len(valid(t)) for t in tt);g=choose(q.packet.h()>0,caps,safety(doc['initial_chemistry']),active_cap=2);cs,p=build(q,m,g,tt,budget_multiple=1.)
    l=begin(q,m,doc['rest_clock'][0],p.budget,p.scale);safe=tuple(doc['prediction']['conservative_safe']);witness=doc['witness'];a=doc['arms']['predicted_stock'];r=[z['receipt'] for z in a['continuation']['records']]
    assert aud['arms']['predicted_stock']['status']=='qualified_support_assisted'
    full=replay_residual(q,m,l.start_tick,l.budget,l.scale,[],tt,safe,witness,r);receipt=_from_replayed_ledger(q,m,full,aud['raw_sha'],digest(aud));v=receipt.verified_values(q,m)
    assert np.max(abs(v-q.packet.h().ravel()))==aud['arms']['predicted_stock']['error'] and q.validate(m).payload==before
    frozen=doc['arms']['frozen_stock'];rr=[z['receipt'] for z in frozen['continuation']['records']];incomplete=append_epoch(q,m,l,g,p,rr) if rr else l
    tests=dict(incomplete_frozen_refused=refuse(lambda:_from_replayed_ledger(q,m,incomplete,aud['raw_sha'],digest(aud))),reverse_sham_refused=aud['arms']['predicted_sham']['status']=='refused',tampered_payload_refused=refuse(lambda:replace(receipt,values=receipt.values[:-1]+bytes([receipt.values[-1]^1])).verified_values(q,m)),foreign_generation_refused=refuse(lambda:replace(receipt,generation='not-current').verified_values(q,m)),foreign_source_refused=refuse(lambda:replace(receipt,source_pin='0'*64).verified_values(q,m)),archive_promotion_refused=refuse(receipt.to_online),bitwise_h_exact=q.validate(m).payload==before)
    assert all(tests.values())
    return dict(seed=seed,receipt=receipt.summary(),tests=tests,frozen_observed=aud['arms']['frozen_stock']['observed'],actual_correct_observed=aud['arms']['predicted_stock']['observed'],already_counted_committed=aud['committed'],already_counted_speculative=aud['speculative'])
def main(root):
    o=[replay(root/f'{s}.json') for s in SEEDS]
    return dict(owners=o,qualified_archived_fields=len(o),actual_positive_coordinates=sum(x['receipt']['observed_positive'] for x in o),structural_zeros_declared=sum(x['receipt']['declared_zero_count'] for x in o),max_error=max(x['receipt']['max_error'] for x in o),all_refusal_checks=sum(len(x['tests']) for x in o),committed=0,speculative=0,physical_authority=False,current_authority=False,production_activation=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('out',type=Path);a=p.parse_args();d=main(a.raw);a.out.write_text(json.dumps(d,indent=2));print({k:v for k,v in d.items() if k!='owners'})
