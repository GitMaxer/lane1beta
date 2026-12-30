"""Actual public Flat source-query and physical prep, detached scoped-reader control.
Fresh 2x128 CPU owner, source-only staged poles, no response IDs or training.
"""
from __future__ import annotations
import argparse,contextlib,functools,hashlib,json,random,resource,shutil,tempfile,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from pilot_scope import LiteralOccurrence,Registry,PilotScope,capture_bank
from reader import ReadLease,FIELDS
import reader
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
import pilot_scope
import ziwago.organism.flat as flat_source
PILOT_PIN='cc306a50a778c0a7bb284dec987598d5263ecfba67a21732549c7d18949e62aa'
READER_PIN='b2f583fca1f8ee7a9534fdef4378abbb04c83b6eb64e343ddd3c60b899b3ee40'
RUNTIME='c1cd3005c749f31390b129b7649d64973abd095d3ff07381dcff32aa4f0ca31a'
PUBLIC={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
PROMPTS={'fox':'A fox crosses the bridge. Name the animal.','owl':'A owl crosses the bridge. Name the animal.'}

def sha(x):return data_sha256(x)
def tensor(x):return dict(sha=sha(x),v=x.detach().cpu().contiguous().tolist())
def owner_sha(c):
    versions={};snap=c.export_runtime_state(reuse_tensors=True,versions=versions);h=sha(snap);assert all(t._version==v for t,v in versions.values());return h
@contextlib.contextmanager
def hook(obj,name,fn):
    had=name in vars(obj);old=vars(obj).get(name);setattr(obj,name,fn)
    try:yield
    finally:
        if had:setattr(obj,name,old)
        else:delattr(obj,name)
def literal(word,prompt,name,scope='scene',role='observed_subject',source_class='animal',revision=0):
    raw=prompt.encode();start=raw.index(word.encode());return LiteralOccurrence(scope,name,revision,name+':occ:'+str(revision),raw,start,start+len(word.encode()),role,source_class,word)
def capture_primary(core,prompt):
    ro=core.dendritic_plateau_readout;original=ro.clean_up_stimulus_in_ca3_attractor;calls=[];pin=owner_sha(core);tick=core.chemistry.tick
    def wrapped(q,*a,**kw):
        s=kw.get('q_sdr2048',a[0]if a else None);calls.append((q.detach().clone(),s.detach().clone(),kw.get('recent_poles')));return original(q,*a,**kw)
    with core.evaluation_context(strict_content=True):
        with hook(ro,'clean_up_stimulus_in_ca3_attractor',wrapped):core.compute_clause_attractor_poles(prompt)
        ids=core.clause_content_ids(core.encode_text(prompt));q=core.compute_stimulus_vec64(ids);s=ro._compute_cortical_sdr2048(ids,normalize=False)
        assert calls and torch.equal(calls[0][0],q)and torch.equal(calls[0][1],s)and not calls[0][2]
    assert owner_sha(core)==pin and core.chemistry.tick==tick
    return dict(q=q.detach().clone(),sdr=s.detach().clone(),source_ids=list(ids),stock_empty_call_count=len(calls))
def install_bank(ro,stage):
    # Disposable fixture setup only: the staged four tensors are copied once,
    # before an evaluation anchor. No live owner/trace/decoder commit claim.
    for k in FIELDS:setattr(ro,k,getattr(stage.bank,k).detach().clone())

def stage_fixture(core,source,mode):
    ro=core.dendritic_plateau_readout;registry=Registry();scope=PilotScope(ro,registry,capacity=4);rows=();bank=capture_bank(ro)
    assert len(bank.w_ca3_attractors)==0 and bool((bank.sdr_column_usage>0).all())
    rec={w:literal(w,p,f'{mode}:source:{w}')for w,p in PROMPTS.items()}
    for r in rec.values():registry.add(r)
    for w in ('fox','owl'):
        # Natural arm preserves both actual observed q. Duplicate is explicit
        # constructive collision control, not a reconstruction of learned state.
        q=source['fox']['q']if mode=='duplicate'else source[w]['q']
        # Vectors from real source are unit within native fixture tolerance.
        stage=scope.stage(ro,bank,rows,rec[w],q.detach().numpy().copy(),source[w]['source_ids'],[],5.0 if w=='fox'else 1.0)
        assert stage is not None and stage.status=='APPEND'and scope.validate_stage(ro,bank,rows,stage)
        bank,rows=stage.bank,stage.rows
    install_bank(ro,stage)
    return scope,rows,rec,registry

def physical(core,scope,rows,rec,actual,word,mode):
    ro=core.dendritic_plateau_readout;prompt=PROMPTS[word];pin=owner_sha(core);tick=core.chemistry.tick;trace=[];decisions=[];tele=[];life=core._require_life();stock_cleanup=ro.clean_up_stimulus_in_ca3_attractor;stock_tele=core._record_pole_telemetry_from_vectors;stock_tick=life.tick
    with ReadLease(ro,scope,rows)as lease:
        def cleanup(q,*args,**kw):
            s=kw.get('q_sdr2048',args[0]if args else None);recent=kw.get('recent_poles')
            assert not decisions and torch.equal(q,actual['q'])and torch.equal(s,actual['sdr']),'one actual primary clause only'
            d=lease.cleanup(ro,prompt,rec[word]if mode=='scoped'else None,q,s,recent)
            if mode=='stock':
                p,info=stock_cleanup(q,*args,**kw);assert torch.equal(p,d.vector)and len(info)==len(d.candidates)and all(x[0]==y[0]and torch.equal(x[1],y[1])for x,y in zip(info,d.candidates));assert ro.last_top_pole_idx==d.telemetry['row'] and float(ro.last_top_pole_resonance)==d.telemetry['resonance'] and float(ro.last_top_pole_salience)==d.telemetry['salience'] and bool(ro.last_ca3_no_match)==d.telemetry['no_match'] and bool(ro.last_consolidated_boost_applied)==d.telemetry['consolidated_boost']
            else:
                assert d.authority and d.receipt is not None and not d.execution_permitted
                t=d.telemetry;ro.last_top_pole_idx=t['row'];ro.last_top_pole_resonance=t['resonance'];ro.last_top_pole_salience=t['salience'];ro.last_ca3_no_match=t['no_match'];ro.last_consolidated_boost_applied=t['consolidated_boost'];p,info=d.vector,list(d.candidates)
            decisions.append(d);return p,info
        def telemetry(poles,res):
            assert len(poles)==1 and len(decisions)==1 and torch.equal(poles[0],decisions[0].vector)
            stock_tele(poles,res);old=list(core.last_selected_ca3_pole_indices);stock_i,stock_res=ro.resolve_episode_pole(poles[0]);d=decisions[0]
            if mode=='scoped':
                explicit,r,reason=lease.resolve(ro,poles[0],d.receipt);assert explicit==d.receipt.row and r>=ro.apical_min_resonance
                # Explicit row propagation only in this research wrapper, not
                # native apical cache wiring or deployed behavior.
                core.last_selected_ca3_pole_indices=[explicit];core.last_selected_ca3_pole_saliences=[d.telemetry['salience']]
            else:explicit=None;r=None;reason='stock no authority'
            tele.append(dict(stock_reverse_index=old,stock_resolver_row=stock_i,stock_resolver_resonance=stock_res,explicit_row=explicit,explicit_resolver_resonance=r,reason=reason))
        def tick_fn(owner,x,*a,**kw):
            begin=core.chemistry.tick;assert owner is core;out=stock_tick(owner,x,*a,**kw);end=core.chemistry.tick;assert end==begin+1 and len(out.zone_event_frames)==1 and out.zone_event_frames[0].tick_id==end
            f=out.zone_event_frames[0];trace.append(dict(tick=end,input=tensor(x),mesh_sha=sha(f.mesh_activity),spike_sha=sha(f.spikes_by_zone),router_sha=sha(f.router_input)if f.router_input is not None else None));return out
        with core.evaluation_context(strict_content=True):
            with contextlib.ExitStack()as stack:
                for obj,name,fn in ((ro,'clean_up_stimulus_in_ca3_attractor',cleanup),(core,'_record_pole_telemetry_from_vectors',telemetry),(life,'tick',tick_fn)):stack.enter_context(hook(obj,name,fn))
                raw=core.compute_stimulus_vec64(core.encode_text(prompt));q,poles,_=core._prepare_language_query(prompt,raw,use_ngrams=False,enable_multi_hop=False,fast=True,hippocampal_learning_override=False,query_preparation_mode='native')
            assert len(decisions)==len(tele)==1 and len(poles)==1 and len(trace)>0 and torch.equal(q,decisions[0].vector)
            d=decisions[0];result=dict(mode=mode,word=word,actual_primary=tensor(actual['q']),selected=tensor(q),native_cleanup_row=d.telemetry['row'],scoped_authority=d.authority,native_cleanup_score=d.telemetry['resonance'],candidates=[float(s)for s,v in d.candidates],telemetry=tele[0],final_index=list(core.last_selected_ca3_pole_indices),physical=trace,ticks=core.chemistry.tick-tick,owner_sha=pin)
        assert owner_sha(core)==pin and core.chemistry.tick==tick
    result['owner_restored']=True;return result

def run(assets):
    assert hashlib.sha256(Path(pilot_scope.__file__).read_bytes()).hexdigest()==PILOT_PIN and hashlib.sha256(Path(reader.__file__).read_bytes()).hexdigest()==READER_PIN and runtime_source_sha256()==RUNTIME
    for f,h in PUBLIC.items():assert hashlib.sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);random.seed(2917);np.random.seed(2917);torch.manual_seed(2917);t=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='native-scoped-cleanup-')as tmp:
        r=Path(tmp);target=r/'data/gpt2';target.mkdir(parents=True)
        for f in PUBLIC:shutil.copyfile(assets/'data/gpt2'/f,target/f)
        core=Flat(root=r,workers=1,cpu_threads=1,seed=2917,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=True)
        try:
            core.dialogue_writes_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.learning_enabled=False;core.life.learning_enabled=False
            ro=core.dendritic_plateau_readout;empty=capture_bank(ro);source={w:capture_primary(core,p)for w,p in PROMPTS.items()};rows=[]
            cosmos=float(F.cosine_similarity(source['fox']['q'],source['owl']['q'],dim=0));source_norm={w:float(s['q'].norm())for w,s in source.items()}
            for geometry in ('natural','duplicate'):
                for k in FIELDS:setattr(ro,k,getattr(empty,k).clone())
                scope,sidecar,receipts,registry=stage_fixture(core,source,geometry)
                panel=[physical(core,scope,sidecar,receipts,source[w],w,m)for m in ('stock','scoped')for w in ('fox','owl')]
                scoped=[q for q in panel if q['mode']=='scoped'];stock=[q for q in panel if q['mode']=='stock']
                rows.append(dict(geometry=geometry,poles=[tensor(v)for v in ro.w_ca3_attractors],stock_rows=[q['native_cleanup_row']for q in stock],scoped_rows=[q['native_cleanup_row']for q in scoped],stock_first_physical_distinct=stock[0]['physical'][0]['input']['sha']!=stock[1]['physical'][0]['input']['sha'],scoped_first_physical_distinct=scoped[0]['physical'][0]['input']['sha']!=scoped[1]['physical'][0]['input']['sha'],panel=panel))
                scope.close()
            return dict(source=RUNTIME,reader_sha256=READER_PIN,writer_scope_sha256=PILOT_PIN,published_main='3d230e2ccb419d8a165e19933b7151db8dc1cfb9',source_q_cosine=cosmos,source_query_norms=source_norm,public_assets=PUBLIC,seed=2917,geometry=[2,128],prompts=PROMPTS,source_queries={w:{'q':tensor(s['q']),'source_ids':s['source_ids'],'sdr_sha':sha(s['sdr']),'stock_empty_call_count':s['stock_empty_call_count']}for w,s in source.items()},rows=rows,seconds=time.monotonic()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,status='DETACHED_COMPONENT_PHYSICAL_PREPARATION_ONLY_NOT_ACCEPTED')
        finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=run(a.assets)
    with a.out.open('x')as f:json.dump(r,f,sort_keys=True,allow_nan=False)
    print(dict(cosine=r['source_q_cosine'],panels=[{k:v for k,v in x.items()if k in ('geometry','stock_rows','scoped_rows','stock_first_physical_distinct','scoped_first_physical_distinct')}for x in r['rows']],sec=r['seconds'],rss=r['peak_rss_kib']))
if __name__=='__main__':main()
