"""Fresh actual source-only native role chart qualification; no teacher IDs.
One small public Flat owner; calibration physical read and held new partner.
"""
from __future__ import annotations
import argparse,contextlib,hashlib,json,random,resource,shutil,tempfile,time
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from atlas import Atlas,Observation,MODES
from pilot_scope import LiteralOccurrence,Registry,PilotScope,capture_bank
from reader import ReadLease,FIELDS
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
RUNTIME='c1cd3005c749f31390b129b7649d64973abd095d3ff07381dcff32aa4f0ca31a'
PUBLIC={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
NAMES=('Lena','Noah','Iris','Omar');SCOPE='witnessed_note_transfer_atlas_v1';SEED=3011
PHYSICAL_ARMS=('raw','physiology','input_only','matched_sham','wrong_identity') # wrong-role geometry native lookup only

def sha(x):return data_sha256(x)
def hfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tvec(x):return dict(sha=sha(x),v=x.detach().cpu().contiguous().reshape(-1).tolist(),shape=list(x.shape))
def owner_sha(c):
    versions={};snap=c.export_runtime_state(reuse_tensors=True,versions=versions);h=sha(snap);assert all(t._version==v for t,v in versions.values());return h
@contextlib.contextmanager
def hook(obj,name,fn):
    had=name in vars(obj);old=vars(obj).get(name);setattr(obj,name,fn)
    try:yield
    finally:
        if had:setattr(obj,name,old)
        else:delattr(obj,name)
@dataclass(frozen=True)
class Event:
    source_id:str;split:str;role:str;prompt:str;occurrences:tuple
    @property
    def selected(self):return next(r for r in self.occurrences if r.role==self.role)
def event(tag,split,giver,receiver,role,template):
    if template==0:s=f'{giver} gave a note to {receiver}.';q=' Who gave the note?'if role=='giver'else' Who received the note?'
    elif template==1:s=f'A letter went from {giver} to {receiver}.';q=' Name the sender.'if role=='giver'else' Name the recipient.'
    else:s=f'{receiver} was handed a message by {giver}.';q=' Identify the giver.'if role=='giver'else' Identify the receiver.'
    prompt=s+q;raw=prompt.encode();rows=[]
    for r,n in [('giver',giver),('receiver',receiver)]:
        start=raw.index(n.encode());assert raw.count(n.encode())==1;rows.append(LiteralOccurrence(SCOPE,tag,0,tag+':'+r,raw,start,start+len(n.encode()),r,'person',n))
    return Event(tag,split,role,prompt,tuple(rows))
def design():
    rows=[]
    for split,pairs in [('calibration',[(0,1),(1,2),(2,3),(3,0)]),('held',[(0,2),(1,3)])]:
        for i,(a,b)in enumerate(pairs):
            for order,(g,r)in enumerate(((a,b),(b,a))):
                for role in ('giver','receiver'):rows.append(event(f'{split}:{i}:{order}:{role}',split,NAMES[g],NAMES[r],role,i%2 if split=='calibration'else 2))
    assert len(rows)==24;cal=[r for r in rows if r.split=='calibration'];held=[r for r in rows if r.split=='held'];assert len(cal)==16 and len(held)==8
    for k in {e.selected.key for e in cal}:assert len([e for e in cal if e.selected.key==k])==2 and len([e for e in held if e.selected.key==k])==1
    return rows

def actual_source(core,events):
    ro=core.dendritic_plateau_readout;original=ro.clean_up_stimulus_in_ca3_attractor;pin=owner_sha(core);tick=core.chemistry.tick;out={};calls=[]
    def observe(q,*a,**kw):
        s=kw.get('q_sdr2048',a[0]if a else None);calls.append((q.detach().clone(),s.detach().clone(),kw.get('recent_poles')));return original(q,*a,**kw)
    with core.evaluation_context(strict_content=True):
        with hook(ro,'clean_up_stimulus_in_ca3_attractor',observe):
            for e in events:
                calls.clear();ids=list(core.encode_text(e.prompt));raw=b''.join(bytes(_GPT2_BYTE_DECODER[x]for x in core._id_to_token_raw[t])for t in ids);assert raw==b' '+e.prompt.encode()
                # Actual source BPE bytes must cover exactly each independently
                # supplied literal span (only whitespace outside boundary).
                intervals=[];p=0
                for tid in ids:
                    b=bytes(_GPT2_BYTE_DECODER[x]for x in core._id_to_token_raw[tid]);intervals.append((p,p+len(b),tid));p+=len(b)
                spans={}
                for r in e.occurrences:
                    a,b=r.start+1,r.end+1;hits=[(i,j,t)for i,j,t in intervals if i<b and j>a];assert hits and all(c in b' \t\r\n'for c in raw[hits[0][0]:a]+raw[b:hits[-1][1]]);spans[r.role]=[t for i,j,t in hits]
                core.compute_clause_attractor_poles(e.prompt);content=core.clause_content_ids(ids);q=core.compute_stimulus_vec64(content);sdr=ro._compute_cortical_sdr2048(content,normalize=False);assert calls and torch.equal(calls[0][0],q)and torch.equal(calls[0][1],sdr)and not calls[0][2]
                out[e.source_id]=dict(q=q.detach().clone(),sdr=sdr.detach().clone(),content=list(content),ids=ids,span_ids=spans,empty_calls=len(calls))
    assert owner_sha(core)==pin and core.chemistry.tick==tick
    return out

def native_phys_read(core,q,prompt,guard):
    guard();pin=owner_sha(core);start=core.chemistry.tick;life=core._require_life();original=life.tick;frames=[];actual=[]
    def tick(owner,x,*a,**kw):
        before=core.chemistry.tick;assert owner is core;out=original(owner,x,*a,**kw);after=core.chemistry.tick;assert after==before+1 and len(out.zone_event_frames)==1 and out.zone_event_frames[0].tick_id==after;f=out.zone_event_frames[0]
        router=f.router_input.detach().float().reshape(-1).clone();mesh=f.mesh_activity.detach().float().reshape(-1).clone();frames.append((router,mesh));actual.append(dict(tick=after,input=tvec(x),router=tvec(router),mesh=tvec(mesh),spikes_sha=sha(f.spikes_by_zone),final_source_sha=sha(f.mesh_final_source),has_final_zone=bool((f.mesh_final_source>=0).any())));return out
    with core.evaluation_context(strict_content=True):
        with hook(life,'tick',tick):
            core._prepare_language_sequence(q,[q],fast=False,concepts=core._language_concept_labels(core.encode_text(prompt)),hippocampal_learning_override=False)
            prep_ticks=len(frames)
            # Genuine native read-only position0; no manufactured onset. No
            # learned trace is staged, so explicit CA3 trace ablation isolates
            # sensory geometry and prevents accidental global reverse lookup.
            # Fixed arbitrary source-independent vocabulary; scores not used.
            core._language_token_distribution(q,[],0,ablation={'ca3':True},mesh_recovery_extra_windows=0)
        assert frames and len(frames)>prep_ticks and torch.equal(torch.tensor(actual[0]['input']['v'],dtype=torch.float32),q)
        loop=core.spiking_language_loop;read=loop.decoder_input(loop.last_features).detach().float().clone();eventful=bool(getattr(loop,'last_spike_nonzero',False))and float(read.norm())>0
        # Fixed physical first decoder-read window router+Mesh channels,
        # separately normalized at first and last actual physical tick.
        feature=torch.cat([F.normalize(z,dim=0)if float(z.norm())>1e-10 else z for pair in (frames[prep_ticks],frames[-1])for z in pair]);phys=feature.detach().numpy().copy()
        row=dict(physical=tvec(feature),read=tvec(read),eventful=eventful,frames=actual,prep_ticks=prep_ticks,decoder_read_ticks=len(frames)-prep_ticks,ticks=core.chemistry.tick-start,owner_before=pin)
    assert owner_sha(core)==pin and core.chemistry.tick==start;row['owner_restored']=True
    return row,phys

def build_bank(core,registry,atlas,events,source,mode,empty):
    ro=core.dendritic_plateau_readout
    for k in FIELDS:setattr(ro,k,getattr(empty,k).clone())
    scope=PilotScope(ro,registry,capacity=32);bank=capture_bank(ro);rows=();writes=[]
    for e in events:
        if e.split!='calibration':continue
        s=source[e.source_id];d=atlas.transport(e.prompt,e.selected,s['q'],mode);assert d.source_authority and d.status=='SOURCE_CANDIDATE'
        st=scope.stage(ro,bank,rows,e.selected,d.vector.numpy().copy(),s['content'],[],1.) # no response IDs, identical gain
        if st is None:raise RuntimeError('source-only staged writer unexpectedly refused')
        assert scope.validate_stage(ro,bank,rows,st);bank,rows=st.bank,st.rows;writes.append(dict(source=e.source_id,key=list(e.selected.key),row=st.row,status=st.status,angle=d.angle,query=tvec(d.vector)))
    for k in FIELDS:setattr(ro,k,getattr(bank,k).clone())
    return scope,rows,writes

def held_read(core,scope,rows,atlas,e,s,mode,guard,physical=True):
    d=atlas.transport(e.prompt,e.selected,s['q'],mode);ro=core.dendritic_plateau_readout
    with ReadLease(ro,scope,rows)as lease:
        if not d.source_authority:status=dict(source_status=d.status,reason=d.reason,row=None,authority=False,candidate_score=0.,attempted=tvec(d.vector),angle=d.angle,selected=tvec(F.normalize(s['q'],dim=0)));q=F.normalize(s['q'],dim=0)
        else:
            r=lease.cleanup(ro,e.prompt,e.selected,d.vector,s['sdr']);idx,res,why=(lease.resolve(ro,r.vector,r.receipt)if r.receipt is not None else (None,0.,'no receipt'))
            if r.authority:assert idx is not None and rows[idx].receipt.key==e.selected.key and r.receipt.row==idx and not r.execution_permitted
            # Explicit refusal is exact raw fallback (no forced chart pole).
            q=r.vector if r.authority else F.normalize(s['q'],dim=0)
            status=dict(source_status=d.status,reason=r.reason,row=idx,authority=r.authority,candidate_score=float(r.telemetry['resonance']),candidate_scores=[float(v)for v,_ in r.candidates],native_resolver_resonance=res,attempted=tvec(d.vector),angle=d.angle,selected=tvec(q))
        if physical:read,_=native_phys_read(core,q,e.prompt,guard);status['native_read']=read
    return status

def run(assets):
    assert runtime_source_sha256()==RUNTIME
    for n,h in PUBLIC.items():assert hfile(assets/'data/gpt2'/n)==h
    torch.set_num_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
    def guard():assert time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<900*1024,'small native read budget'
    with tempfile.TemporaryDirectory(prefix='source-atlas-native-')as tmp:
        root=Path(tmp);target=root/'data/gpt2';target.mkdir(parents=True)
        for n in PUBLIC:shutil.copyfile(assets/'data/gpt2'/n,target/n)
        core=Flat(root=root,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=True)
        try:
            fixed_vocab=list(range(32))+[core.eos_token_id];core.spiking_language_loop.ensure_tokens(fixed_vocab)
            core.dialogue_writes_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.learning_enabled=False;core.life.learning_enabled=False
            events=design();registry=Registry();ro=core.dendritic_plateau_readout;empty=capture_bank(ro)
            for e in events:
                for r in e.occurrences:registry.add(r)
            source=actual_source(core,events);observations=[];cal=[]
            for e in events:
                if e.split!='calibration':continue
                raw=source[e.source_id]['q'];row,phys=native_phys_read(core,raw,e.prompt,guard);observations.append(Observation(e.selected,raw.numpy(),phys));cal.append(dict(source=e.source_id,key=list(e.selected.key),native_read=row))
            atlas=Atlas(registry,tuple(observations));panels=[]
            # Wrong-role geometry diagnostic reuses the physiology arm bank
            # and never changes eligible key or causes actual physical ticks.
            for mode in PHYSICAL_ARMS:
                scope,rows,writes=build_bank(core,registry,atlas,events,source,mode,empty);results=[];negative_role=[]
                for e in events:
                    if e.split!='held':continue
                    result=held_read(core,scope,rows,atlas,e,source[e.source_id],mode,guard);results.append(dict(source=e.source_id,key=list(e.selected.key),role=e.role,**result))
                    if mode=='physiology':negative_role.append(dict(source=e.source_id,key=list(e.selected.key),**held_read(core,scope,rows,atlas,e,source[e.source_id],'wrong_role',guard,physical=False)))
                panels.append(dict(mode=mode,bank_rows=len(rows),writes=writes,held=results,wrong_role_lookup_only=negative_role));scope.close()
            # Negative explicit current source gates; no physical work or
            # target IDs involved. Revoked current held receipt refuses atlas.
            unknown=event('negative:unknown','held','Leo','Lena','giver',2)
            for r in unknown.occurrences:registry.add(r)
            raw=source[events[0].source_id]['q'];u=atlas.transport(unknown.prompt,unknown.selected,raw,'physiology');assert not u.source_authority and u.reason=='unseen_source_key'
            held=next(e for e in events if e.split=='held');registry.revoke(held.selected.occurrence_id);rev=atlas.transport(held.prompt,held.selected,raw,'physiology');assert not rev.source_authority
            bad=atlas.transport(events[1].prompt,events[0].selected,raw,'physiology');assert not bad.source_authority
            # Source declarations retained, no external parser claim.
            return dict(status='SOURCE_ONLY_NATIVE_PHYSICAL_ATLAS_NOT_ACCEPTED',runtime=RUNTIME,seed=SEED,geometry=[2,128],fixed_source_independent_vocab=fixed_vocab,physical_read_ca3_trace_ablated=True,public_assets=PUBLIC,calibration=atlas.calibration,events=[dict(source=e.source_id,split=e.split,role=e.role,prompt=e.prompt,occurrences=[dict(key=list(r.key),start=r.start,end=r.end,raw_sha=r.raw_sha)for r in e.occurrences])for e in events],source={k:dict(q=tvec(v['q']),sdr_sha=sha(v['sdr']),ids=v['ids'],content=v['content'],span_ids=v['span_ids'],empty_calls=v['empty_calls'])for k,v in source.items()},calibration_reads=cal,panels=panels,negative=dict(unknown=u.reason,revoked=rev.reason,mismatched_raw=bad.reason,no_execution=True),seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=run(a.assets)
    with a.out.open('x')as f:json.dump(r,f,sort_keys=True,allow_nan=False)
    print(dict(calibration=r['calibration'],panels=[dict(mode=x['mode'],rows=x['bank_rows'],authority=sum(y['authority']for y in x['held']),eventful=sum(y['native_read']['eventful']for y in x['held']))for x in r['panels']],seconds=r['seconds'],peak_rss_kib=r['peak_rss_kib']))
if __name__=='__main__':main()
