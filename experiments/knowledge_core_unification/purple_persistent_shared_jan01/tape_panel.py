"""Actual optional derived HKB tape over one persistent source/M owner."""
import json,sys,resource
from pathlib import Path
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,FEATURES
from ..purple_hkb_fast_tape_jan01.fixture import ops,revision,LEAK_IDS
from ..purple_hkb_fast_tape_jan01.tape import Tape
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_shared_basis_jan01.codec import Policy
from ..purple_compact_sole_jan01.heap_probe import retained
from .body import Body
from .checkpoint import export,restore,h
def setup(seed,mode,fit=12,cal=8):
    w=World(seed);anchors=[i for s in w.fit[:fit+2]+w.cal[:cal]for i in s.ids]+list(LEAK_IDS);o=KnowledgeBody(w.calibration._owner.namespace,anchors,SCHEMA,deep_limit=2048)
    w.install(o,w.fit[:fit],(0,1,2),'fit');w.install(o,w.cal[:cal],(0,1,2),'cal')
    a=Body.open(o,Policy(tuple(sorted(SCHEMA)),seed,'geo'if mode=='integer'else'flat',True,lattice_bits=40),1<<22,tape=True,share_metadata=True)
    require(a.tape is not None and a.tape.status().law_ready,'qualified source tape')
    return w,a
def require(x,msg):
    if not x:raise ValueError(msg)
def compare_tape(a):
    t=perf_counter();cold=Tape(a.owner,a.gate.guard);ms=(perf_counter()-t)*1e3
    assert a.tape.tape.current()and a.tape.tape.exact(cold)and a.tape.tape.global_proof()==cold.global_proof()
    for f in FEATURES:
        assert a.tape.tape.roots_for(f)[:2]==cold.roots_for(f)[:2]
        x,g=a.tape.tape.arrays(f);y,h=cold.arrays(f);assert g==h
        for part in ('fit','validate'):assert np.array_equal(x[part][0],y[part][0])and np.array_equal(x[part][1],y[part][1])
    return dict(cold_ms=ms,chains=len(cold.chains),events=len(cold.events),proof=cold.global_proof(),feature_roots=[(f,*(v.hex()if isinstance(v,bytes)else v for v in a.tape.tape.roots_for(f)))for f in FEATURES])
def run(seed,mode):
    w,a=setup(seed,mode);s0=w.fit[0];s1=w.fit[1];old_atlas=a.owner._atlas;rows=[]
    rows.append(dict(phase='initial',audit=compare_tape(a),state=a.state(),heap=retained(a)))
    for phase in ('unrelated','acquire','revision','revoke','restore','transient_aba'):
        if phase=='unrelated':batch=tuple(Write(paired('orphan-fit','fit-'+g,'fit',LEAK_IDS[0],s0.target_pred,LEAK_IDS[1],s0.states[2],s0.states[3],place=('lab',s0.context,999)),None)for g in ('red','blue'))
        elif phase=='acquire':batch=tuple(ops([w.fit[12]]))
        elif phase=='revision':batch=tuple(revision(s0,1,0,.2))
        elif phase=='revoke':batch=tuple(Revoke(_receipt(a.owner._active[s1.tag+'-event-2.fit-'+g][0]))for g in ('red','blue'))
        elif phase=='restore':batch=tuple(revision(s1,1,0,.3,restore=True))
        else:
            bb=tuple(Write(paired('transient','fit-'+g,'fit',s0.ids[2],s0.target_pred,s0.ids[3],s0.states[2],s0.states[3],place=('lab',s0.context,s0.time)),None)for g in ('red','blue'))
            # Independent fixture construction of exact revoke receipts only;
            # never part of derived observer or operational source update.
            tmp=KnowledgeBody.loads(a.owner.dumps())
            for op in bb:tmp.write(op.packet,expected_prior=op.expected_prior)
            batch=bb+tuple(Revoke(_receipt(tmp._active['transient.fit-'+g][0]))for g in ('red','blue'));del tmp
        n=len(a.owner._journal);state=a.owner._atlas._state;t=perf_counter();x=a.write(batch);ms=(perf_counter()-t)*1e3
        assert x.status=='source_and_memory_current'and a.gate.transition.current()and len(a.owner._journal)-n==a.gate.transition.writes==len(batch)and a.tape.tape.state is a.owner._atlas._state and a.closure.current()
        if phase=='transient_aba':assert a.last_closure['transient']and a.last_tape['forced_aba_features']
        audit=compare_tape(a)
        rows.append(dict(phase=phase,ops=len(batch),ms=ms,source_state=a.state(),closure=a.last_closure,tape=a.last_tape,audit=audit,heap=retained(a),wire=a.allocation()['combined']))
    # Current checkpoint: same source/M, no transported old Tape law;
    # reconstruct derived view from one current owner, equal cold proof.
    raw=export(a);z=restore(raw,h(raw));assert z.gate.transition is None and z.tape.tape.current()and z.tape.tape.global_proof()==a.tape.tape.global_proof()
    checkpoint=dict(bytes=len(raw),audit=compare_tape(z),state=z.state())
    # Missed source transitions: directly perform two actual source CAS
    # without consuming derived observer, then require explicit rebuild.
    for i in (0,1):
        batch=tuple(Write(paired('orphan-miss-'+str(i),'fit-'+g,'fit',LEAK_IDS[0],s0.target_pred,LEAK_IDS[1],s0.states[2],s0.states[3],place=('lab',s0.context,1100+i)),None)for g in ('red','blue'))
        d=z.gate.commit(z.gate.prepare(z.gate.issued,batch));z.gate.issue(z.gate.build_candidate(d),d)
    stale=z.tape.tape;z.consume();assert z.last_closure['status']=='stale'and not z.tape.status().tape_current and not stale.current()and z.gate.issued.current()
    z.closure.rebuild();z.tape.rebuild();assert z.closure.current()and z.tape.status().law_ready;missed=dict(stale=True,rebuilt=compare_tape(z),state=z.state())
    return dict(seed=seed,mode=mode,rows=rows,checkpoint=checkpoint,missed=missed,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    mode=sys.argv[1];x=run(24601,mode);Path(__file__).with_name('tape_'+mode+'.json').write_text(json.dumps(x,indent=2)+'\n');print(mode,x['rows'][-1]['tape'],x['missed'],flush=True)
