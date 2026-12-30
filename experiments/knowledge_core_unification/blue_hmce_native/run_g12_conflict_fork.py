#!/usr/bin/env python3
"""Prospective G12c: one ordinary acquired A owner, exact B branch forks.

No repeated A under alternate geometry. Passive actual row provenance, true
new-cue admission then conflict-only native retrieval/writer. No comparison
if no genuine acquired old source. No source/target phase routing.
"""
from __future__ import annotations
import argparse,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import run_native as rn
import run_g12_native as g12
from g12_source_panel import inventory,schedule
from g12_conflict_only import ConflictGate,POLICIES

def req(v,m):
    if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--seed',type=int,default=3577);p.add_argument('--seconds',type=int,default=8000);p.add_argument('--evidence-gib',type=float,default=1.1);a=p.parse_args()
    req(not a.out.exists()and a.seed==3577 and 0<a.evidence_gib<=2.0 and a.seconds>0,'unique bounded actual exposed3577 conflict fork')
    root=Path(__file__).resolve().parent;pins=json.loads((root/'G12_CONFLICT_SOURCE_PINS.json').read_text());req(all(sha((root/k).read_bytes())==v for k,v in pins.items()),'frozen exact conflict-fork sources')
    req(all(sha(Path(m.__file__).read_bytes())==v for m,v in rn.PINS.items()),'exact native observer versions')
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve());torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);start=time.monotonic()
    def guard():req(time.monotonic()-start<a.seconds and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=3145728 and rn.ar.available()>=1572864,'bounded actual owner/time/RSS')
    req(rn.ar.available()>=3145728,'startup actual available memory floor 3GiB before owner')
    core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        ss=inventory('A')+inventory('B');rows=g12.freeze(core,ss);pa=[x for x in rows if x['phase']=='A'];pb=[x for x in rows if x['phase']=='B'];initial_owner=nr.digest(core);initial_W=nr.data_sha256(core.spiking_language_loop.w_projector)
        with a.out.open('x')as file:
            count=0
            def emit(r):
                nonlocal count
                line=json.dumps(r,separators=(',',':'),allow_nan=False,sort_keys=True)+'\n';count+=len(line);req(count<=a.evidence_gib*1024**3,'actual evidence byte guard');file.write(line);file.flush()
            try:
                emit(dict(stage='start',experiment='G12c_conflict_only_actual_stock_A_same_owner_fork',seed=a.seed,known_prior_acquisition_seed=a.seed==3577,runtime=rn.ar.RUNTIME,initial_owner=initial_owner,initial_W=initial_W,cases=rows,policies=POLICIES,source_pins=pins,strict_known_first=32,release_permitted=False))
                alog=lambda r:emit(dict(r,arm='stock_A',order='AB'));g=ConflictGate(core,ss,alog,seed=a.seed);g.configure('stock')
                alog(dict(stage='arm_start',mode='stock_A',owner=initial_owner,W=initial_W,clock=0));a_before=g12.panel(core,Flat,pa,ids,nr,observe,GenerationCase,score_raw,'pre-first',g,ss,alog,guard);A_dose=[]
                for w in range(1,4):A_dose.append(g12.train_wave(core,Flat,schedule(pa,w),Pair,w,'stock_A',g,ss,alog,nr,guard))
                acquired=g12.panel(core,Flat,pa,ids,nr,observe,GenerationCase,score_raw,'post-first',g,ss,alog,guard)
                prior=[k for k,x in acquired.items()if x['expected']and x['exact']is True];strict=sum(x['expected']is not None for x in acquired.values())==32 and len(prior)==32
                req(not g.verified and all(z['actual_admissions']==0 for z in A_dose),'ordinary stock A actual provenance no activation')
                alog(dict(stage='stock_A_acquired',strict_first_acquired=strict,prior_exact=len(prior),prior_sources=prior,pre_first=g12.summary(a_before),post_first=g12.summary(acquired),dose=A_dose,bank_rows=len(g.rows),truth_sidecar=g.row_digest(),owner=nr.digest(core),W=nr.data_sha256(core.spiking_language_loop.w_projector),clock=int(core.chemistry.tick)))
                if not prior:
                    emit(dict(stage='terminal',status='UNQUALIFIED_NO_GENUINE_PRIOR_A',seed=a.seed,prior_exact=0,comparisons_started=False,release_permitted=False,wall_s=time.monotonic()-start));return
                before_B=g12.panel(core,Flat,pb,ids,nr,observe,GenerationCase,score_raw,'pre-second',g,ss,alog,guard)
                # Acquired A is saved *once*, within this exact live native
                # owner. Every B branch must restore it and its passive true
                # source sidecar; no replay/rebuild of A under different scope.
                snap=core.export_runtime_state();owner=nr.digest(core);W=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);tr=torch.get_rng_state().clone();py=random.getstate();npr=np.random.get_state();fork=g.freeze_fork(owner,W,tick);side=g.state_digest()
                def rng_sha():
                    t=torch.get_rng_state().numpy().tobytes();p0=repr(random.getstate()).encode();n=np.random.get_state();return sha(t+b'\0'+p0+b'\0'+n[1].tobytes()+repr((n[0],n[2],n[3],n[4])).encode())
                rand_digest=rng_sha()
                emit(dict(stage='acquired_fork_checkpoint',owner=owner,W=W,clock=tick,bank_digest=fork.bank_digest,truth_row_digest=fork.row_digest,truth_state_digest=side,rng_sha=rand_digest,truth_rows=[sorted(repr(k)for k in rs)for rs in g.rows],prior_exact_sources=prior,strict_first_acquired=strict,all_acquired_from_ordinary_stock=True))
                def restore_A():
                    g.configure('stock');core.load_runtime_state(snap,remove_missing_attributes=True);torch.set_rng_state(tr);random.setstate(py);np.random.set_state(npr)
                    req(nr.digest(core)==owner and nr.data_sha256(core.spiking_language_loop.w_projector)==W and int(core.chemistry.tick)==tick and rng_sha()==rand_digest,'exact actual acquired owner/W/clock/RNG restore')
                    g.restore_fork(fork,owner,W,tick);req(g.state_digest()==side,'exact acquired true source provenance restore')
                priors=[x for x in pa if x['key']in prior];probe=[pb[0],pb[7]]
                # All genuinely acquired specific prior A cases must remain
                # exact and identical native receipts at every fork entry.
                for policy in POLICIES:
                    guard();restore_A();log=lambda r:emit(dict(r,arm=policy,order='AB'));g.emit=log;g.admission.emit=log;g.configure(policy)
                    log(dict(stage='fork_arm_start',mode=policy,owner=owner,W=W,clock=tick,truth_sidecar=g.row_digest(),truth_state=g.state_digest(),rng_sha=rng_sha()))
                    parity=g12.panel(core,Flat,priors,ids,nr,observe,GenerationCase,score_raw,'fork-prior-parity',g,ss,log,guard);req(all(x['exact']is True for x in parity.values()),'actual acquired old specific answer before each B branch')
                    g12.parity({k:acquired[k]for k in prior},parity)
                    bpar=g12.panel(core,Flat,probe,ids,nr,observe,GenerationCase,score_raw,'fork-B-parity',g,ss,log,guard);g12.parity({x['key']:before_B[x['key']]for x in probe},bpar)
                    req(g.state_digest()==side and nr.digest(core)==owner and rng_sha()==rand_digest,'fork parity read-only exact owner/truth/RNG state');log(dict(stage='fork_parity',status='PASS',actual_prior_exact=len(prior),B_cases=len(probe),owner=owner,truth_state=side))
                    dose=[]
                    for w in range(4,7):
                        dose.append(g12.train_wave(core,Flat,schedule(pb,w),Pair,w,policy,g,ss,log,nr,guard));log(dict(stage='conflict_wave_state',wave=w,truth_rows=len(g.rows),truth_digest=g.row_digest(),verified_families={repr(k):v for k,v in g.verified.items()},truth_state=g.state_digest()))
                    post_A=g12.panel(core,Flat,pa,ids,nr,observe,GenerationCase,score_raw,'retention-first',g,ss,log,guard);post_B=g12.panel(core,Flat,pb,ids,nr,observe,GenerationCase,score_raw,'post-second',g,ss,log,guard)
                    old=dict(prior_exact=len(prior),retained=sum(post_A[k]['exact']is True for k in prior),per_source=[dict(source=k,exact_after=post_A[k]['exact'],eventful_after=bool(post_A[k]['ranks']and post_A[k]['ranks'][0]['eventful']),actual_after=post_A[k]['actual']['decision_ids'])for k in prior])
                    log(dict(stage='arm_terminal',status='COMPLETE',mode=policy,strict_first_acquired=strict,conditional_same_acquired_prior=True,old_answers=old,retention=g12.summary(post_A),post_second=g12.summary(post_B),dose=dose,rows=len(g.rows),truth_row_digest=g.row_digest(),truth_state=g.state_digest(),verified_families={repr(k):v for k,v in g.verified.items()},owner=nr.digest(core),clock=int(core.chemistry.tick),release_permitted=False))
                    restore_A();log(dict(stage='arm_restored',mode=policy,owner=nr.digest(core),W=W,clock=tick,truth_sidecar=g.row_digest(),truth_state=g.state_digest(),rng_sha=rng_sha()))
                restore_A();emit(dict(stage='terminal',status='COMPLETE',owner=nr.digest(core),W=W,clock=tick,truth_state=g.state_digest(),rng_sha=rng_sha(),prior_exact=len(prior),strict_first_acquired=strict,wall_s=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,release_permitted=False))
            except BaseException as e:
                emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),release_permitted=False));raise
    finally:core.close()
if __name__=='__main__':main()
