#!/usr/bin/env python3
"""Prospective native role geometry causal diagnostic. Default HARD CLOSED.
No actual owner until separately pinned independent hidden replication and slot.
"""
from __future__ import annotations
import argparse,contextlib,gzip,json,os,random,resource,sys,time
from pathlib import Path
import numpy as np
from role_trace_probe_v19 import RoleBank,RoleProbe,MODES,need,sha,vec,digest,join_physical
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];BASE=HERE.parent
DONOR_PINS={
'run_hidden.py':'ba1073c4b3dd5c93e1e2a314ca1f7c36ed0eb4da9168be5467c2d0f33366e7f7',
'panel_hidden.py':'bef5e4a873474a8a21309ac87b64318f4412674b7a823d6e007cbfff9f804692',
'source_hidden.py':'a766cb28869478bf6dc849d36bc8f3301e3955830614351fc8eeab4dd6f5f070',
'run_g11.py':'29eed5c1659c0572453ef296c9c5a8461aaeef40d037b2e1b0729029f7247bde',
'audit-4051.json':'b06756a9d45f6007a0fd99b1fbf1c36111a072a24a2bdc64935b3e0a0e197caf'}
RAW_SHA='3ac5671ef5048b765526cddf328e6d25ec20b204c07383d2e0552af54afbe8f0'
# Separate future preregistered activation revision needed; no running by default.
APPROVED_INDEPENDENT_REPLICATION={}
ACTIVATION=object()
def imports(a):
    for k,v in DONOR_PINS.items():need(sha((a.donor/k).read_bytes())==v,'exact frozen terminal hidden donor '+k)
    for p in (ROOT,BASE/'blue_hmce_relation_gate',BASE/'blue_hmce_address_provenance',BASE/'blue_hmce_pole_provenance',BASE/'blue_hmce_native',BASE/'next_native',a.donor):sys.path.insert(0,str(p))
    import run_hidden as h
    h.verify_donor();need(sha(Path(h.__file__).read_bytes())==DONOR_PINS['run_hidden.py'],'actually imported pinned hidden donor')
    q=json.loads((a.donor/'audit-4051.json').read_text());need(q['complete']and q['structural_pass']and q['strict_held_acquisition_gate']and q['actual_W_path_matched']and not q['terminal']['release_permitted'],'actual prior hidden seed4051 qualified narrow hidden acquisition, no release')
    return h,q
def verify_only(a,h,q):
    ss,_,_=h.ph.inventory();tr=[s for s in ss if s.split=='train'];held=[s for s in ss if s.split=='heldout' and s.source_id.startswith('both-')]
    need(len(tr)==len(held)==8 and set(h.sh.source_key(s)for s in tr)==set(h.sh.source_key(s)for s in held),'fixed all 8 role/ref keys and held grammar+pair source variants')
    h.g11.rn.ar.source(a.repo,a.assets)
    print(json.dumps(dict(stage='V19_PROSPECTIVE_PREFLIGHT',prior_hidden_seed=4051,prior_strict_hidden_pass=True,source_train=[s.source_id for s in tr],source_held=[s.source_id for s in held],modes=MODES,owner_created=False,activation_permitted=False,independent_replication_pinned=False),sort_keys=True))
def raw_history(a):
    # Exposed seed mechanism only, no claim of independent efficacy. Historical
    # actual source source-cue train/read records used solely for exact mechanical reproduction.
    p=a.donor/'raw-4051.jsonl';need(sha(p.read_bytes())==RAW_SHA,'exact actual historical source-arm bytes')
    out={}
    for l in p.open():
        z=json.loads(l)
        if z.get('arm')=='source_cue'and z['stage']=='arm_terminal':out['terminal']=z
        if z.get('mode')=='source_cue'and z['stage']=='panel' and z['tag']=='post':out[z['key']]=z
    need(len(out)==33,'historical exact source-cue all known checks and terminal');return out

def run(a,h,emit,token):
    need(token is ACTIVATION and bool(APPROVED_INDEPENDENT_REPLICATION),'HARD CLOSED: independent hidden role replication needs separately pinned reviewed gate and explicit owner assignment')
    history=raw_history(a);g11=h.g11;sh=h.sh;ph=h.ph;S,A0,_=ph.inventory();torch,Flat,Pair,GenerationCase,score_raw,nr,observe=g11.rn.ar.source(a.repo,a.assets);sh.install(g11)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(4051);np.random.seed(4051);torch.manual_seed(4051)
    start=time.monotonic();need(g11.rn.ar.available()>=5033165,'actual donor memory floor')
    def guard():need(time.monotonic()-start<a.seconds and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and g11.rn.ar.available()>=1572864,'bounded disposable native scope')
    c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=4051,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    try:
        ids=list(range(50257));c.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(c,ids);A=g11.rn.ar.freeze(c,A0);rows=[r for r in A if r['response']is not None];by={r['key']:r for r in rows};sources={s.source_id:s for s in S}
        need(len(rows)==32 and all(not(set(r['prompt_ids'])&set(ph.BADGE_IDS))for r in A),'actual full known and hidden teacher absent source bytes')
        for s in S:sh.source_bpe(c,s)
        pristine=nr.digest(c);snap=c.export_runtime_state();tstate=torch.get_rng_state().clone();py=random.getstate();npr=np.random.get_state();pristine_W=nr.data_sha256(c.spiking_language_loop.w_projector)
        tr=[];deflog=lambda z:(tr.append(z) if z.get('stage')in ('relation_write','relation_trace')else None,emit(z))
        gate=g11.Gate(c,S,'keyed',deflog,capacity=32,key_fn=sh.source_key,parse_fn=sh.literal)
        try:
            # Reproduce exact exposed-source training pass, only then freeze one
            # actual native owner. No candidate probe/perturbation in training.
            g11.panel(c,rows,ids,nr,observe,GenerationCase,score_raw,'v19-reproduction-pre','source_cue',gate,S,emit,guard)
            for wave in (1,2,3):
                schedule=ph.schedule(A,wave);scope=g11.rn.ar.PositionScope(c.spiking_language_loop,'stock_observe')
                with gate.scope([r['key']for r in schedule]),g11.source_scope(c,gate,S,'source_cue',deflog,True),g11.rn.a2917.observe_training(c,Flat,'stock',schedule,wave,deflog,nr,guard):
                    z=g11.rn.ar.train(c,Pair,schedule,wave,scope,deflog,guard)
                need(z['physical_ticks']==240,'exact exposed prior native ordinary training schedule')
            bank=RoleBank(c,gate,S,sh.parse,tr,tr);owner=nr.digest(c);W=nr.data_sha256(c.spiking_language_loop.w_projector);tick=int(c.chemistry.tick);side=gate.row_digest()
            old=history['terminal'];need(tick==720 and [vec(x)['sha256']for x in bank.ro.w_ca3_attractors]==[x['sha256']for x in old['row_poles']] and W==history['train-0-0-sender']['W_after'],'exact actual historical source-arm W and physical poles recreated; raw old process cache hash not assumed portable')
            selected=[s for s in S if s.split=='train' or (a.include_held and s.split=='heldout' and s.source_id.startswith('both-'))]
            emit(dict(stage='v19_frozen_owner',owner=owner,W=W,tick=tick,side=side,bank=bank.bank_sha,sources=[s.source_id for s in selected],actual_historical_poles_W_exact=True,all_source_train_keys=True,mode='same_owner_read_only_exposed_mechanism'))
            by_mode={}
            with nr.ExternalEvaluationBackupCache()as cache:
                for s in selected:
                    r=by[s.source_id];ref=GenerationCase(r['key'],r['key'],r['prompt'],(r['response'],));want=list(r['response_ids'])+[50256]
                    for mode in MODES:
                        guard();geo=[];records=[]
                        with c.evaluation_context(external_backup_cache=cache):
                            with gate.scope(),g11.source_scope(c,gate,S,'source_cue',geo.append,False):
                                with RoleProbe(bank,s,mode,geo,records.append).scope()as probe,g11.rn.cap.observe_source(c,'stock')as events,observe(c,[],ids,1)as(ranks,receipts):
                                    gen=c.pure_neural_generate_response(r['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
                                end=int(c.chemistry.tick);j=join_physical(probe,events,ranks,native_feature_hash=lambda a:nr.data_sha256(torch.from_numpy(a)));check=nr.verify_recovered_rollout(c,ref,gen,receipts,start_tick=tick,end_tick=end,max_tokens=2,recovery=1,release=True);actual=score_raw(ref,gen,eos_token_id=50256,physical_ticks=end-tick,max_tokens=2,expected_vocab_count=50257);actual.update(check)
                        bank.verify();need(nr.digest(c)==owner and nr.data_sha256(c.spiking_language_loop.w_projector)==W and c.chemistry.tick==tick and gate.row_digest()==side,'exact same current frozen owner/W/tick/source lease rollback; no writer')
                        z=dict(stage='v19_panel',key=s.source_id,split=s.split,mode=mode,actual=actual,ranks=ranks,receipts=receipts,events=events,geometry=geo,probe=records,join=j,owner=owner,W=W,tick=tick,side=side,exact=actual['decision_ids']==want and actual['learned_eos'] and actual['eventless_decisions']==0 and actual['observed_output'].strip()==r['response'],output_authority=False)
                        emit(z);by_mode[(s.source_id,mode)]=z
                        if mode=='own':
                            need(z['actual']['decision_ids']==history[s.source_id]['actual']['decision_ids'] and [(a['eventful'],a.get('score_f32_sha256'))for a in z['ranks']]==[(a['eventful'],a.get('score_f32_sha256'))for a in history[s.source_id]['ranks']],'own observation exact prior native baseline, no observer intervention')
            emit(dict(stage='v19_terminal',status='MECHANISM_ONLY_COMPLETE',source_panels=len(by_mode),source_keys=len(selected),same_owner=True,no_trace_replacement=True,no_writes_in_test=True,independent_efficacy=False,release_permitted=False))
        finally:
            c.load_runtime_state(snap,remove_missing_attributes=True);torch.set_rng_state(tstate);random.setstate(py);np.random.set_state(npr);need(nr.digest(c)==pristine and nr.data_sha256(c.spiking_language_loop.w_projector)==pristine_W,'exact original pristine owner restore')
    finally:c.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--donor',type=Path,required=True);p.add_argument('--verify-only',action='store_true');p.add_argument('--run-probe',action='store_true');p.add_argument('--include-held',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--seconds',type=int,default=2400);a=p.parse_args();h,q=imports(a)
    if a.verify_only:need(not a.run_probe and a.out is None,'read-only preflight');verify_only(a,h,q);return
    need(a.run_probe and a.out and bool(APPROVED_INDEPENDENT_REPLICATION),'HARD CLOSED pending independently qualified hidden replication and explicit assigned owner slot')
    with a.out.open('xb')as handle,gzip.GzipFile(filename='',mode='wb',fileobj=handle,mtime=0,compresslevel=3)as g:
        n=0
        def emit(z):
            nonlocal n
            r=(json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode();n+=len(r);need(n<=1024**3,'bounded raw receipts');g.write(r);g.flush()
        try:run(a,h,emit,ACTIVATION)
        except BaseException as e:emit(dict(stage='terminal',status='FAIL',error=str(e),release_permitted=False));raise
if __name__=='__main__':main()
