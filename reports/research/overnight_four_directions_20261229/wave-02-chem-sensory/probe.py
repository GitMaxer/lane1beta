"""Controlled real native physical chemistry seam experiment; no learning."""
import argparse,hashlib,json,subprocess,time
from pathlib import Path
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import runtime_source_sha256
PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
SOURCES=('archive identifier 猫','archive identifier 狗','archive identifier -7','archive identifier +7','The doctor follows the pilot.','The pilot follows the doctor.','The copper switch is active.','The copper switch is not active.')
ARMS={'native':None,'central':(.5,.5,.5),'ach_low':(.125,.875,.5),'ach_high':(.875,.125,.5),'vigilance_low':(.125,.125,.5),'vigilance_high':(.875,.875,.5),'da_low':(.5,.5,.125),'da_high':(.5,.5,.875)}
def digest(x):return hashlib.sha256(x).hexdigest()
def thash(x):return digest(x.detach().cpu().contiguous().numpy().tobytes())
def data(x):return x.detach().cpu().contiguous().float().tolist()
def clock(c):return [int(c.chemistry.tick),int(c.moe_cortex.global_clock_tick),int(c.moe_cortex.synaptic_mesh.total_steps)]
def core(a,seed):
    c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    return c
@torch.no_grad()
def case(a,seed,i,arm,source_text=None):
    c=core(a,seed);source=SOURCES[i] if source_text is None else source_text;ids=c.encode_text(source);q=c.compute_stimulus_vec64(ids)
    raw_bundle=[];hippo_inputs=[]
    original=c.life.modulator_bundle;original_hip=c.life.hippo.tick
    def actuator(owner,bundle=None):
        out=original(owner,bundle)
        if bundle is not None:
            raw={k:float(out[k]) for k in ('ach','ne','da','ado','f_mod','atp_mean')}
            if ARMS[arm] is not None:out.update(dict(zip(('ach','ne','da'),ARMS[arm])))
            applied={k:float(out[k]) for k in ('ach','ne','da','ado','f_mod','atp_mean')}
            raw_bundle.append(dict(raw=raw,applied=applied))
        return out
    def hippo_tick(x,*args,**kwargs):
        hippo_inputs.append(dict(relay=x.detach().cpu().clone(),ach=float(kwargs['ach']),ado=float(kwargs['adenosine'])))
        return original_hip(x,*args,**kwargs)
    c.life.modulator_bundle=actuator;c.life.hippo.tick=hippo_tick
    results=[]
    for t in range(2):
        before=clock(c);out=c.life.tick(c,q,hippocampal_learning_override=False);after=clock(c)
        assert [y-x for x,y in zip(before,after)]==[1,1,1] and torch.equal(c.life.action_context,q)
        assert len(raw_bundle)==len(hippo_inputs)==t+1 and c.chemistry.phase=='awake'
        h=c.life._last_hippo;owner=c.life.hippo.episodic
        inp=hippo_inputs[-1];applied=raw_bundle[-1]['applied']
        assert inp['ach']==applied['ach'] and inp['ado']==applied['ado']
        frames=out.zone_event_frames;assert len(frames)==1 and int(frames[0].tick_id)==after[0]
        f=frames[0]
        ctx=owner._context_ema.detach().clone()
        codes=owner.modality_codes(h.hippo.ec,dg=h.hippo.dg,ca3=h.hippo.ca3,context=ctx)
        tensors={'source':q,'trn':c.life.trn.gate,'fo_gate':c.life.fo.gate,'relay':inp['relay'],'ec':h.hippo.ec,'ec_gated':h.hippo.ec_gated,'dg':h.hippo.dg,'ca3':h.hippo.ca3,'context':ctx,'mesh':f.mesh_activity,'spikes':f.spikes_by_zone,'router':f.router_input}
        results.append(dict(tick=after[0],chemistry=raw_bundle[-1],mode=c.life.fo.mode,ca3_steps=owner.last_ca3_metrics['n_steps'],mismatch=float(h.hippo.mismatch),probe_budget=owner.vsa_dht.adaptive_num_probes(float(h.hippo.mismatch)),sha={k:thash(x) for k,x in tensors.items()},norms={k:float(x.norm()) for k,x in tensors.items()},vectors={k:data(tensors[k]) for k in ('ec','ec_gated','dg','ca3','context','relay')},codes=codes,concept_winner=owner.last_winner_concept_idx,fo_telemetry=dict(c.life.fo.telemetry)))
    assert int(c.spiking_language_loop.total_updates)==0 and not c.life.hippo.episodic.episodes
    return dict(seed=seed,source=i,arm=arm,ids=ids,source_sha=thash(q),ticks=results)
def hd(a,b):return sum(x!=y for x,y in zip(a,b))
def compare(a,b):
    return dict(equal={k:a['sha'][k]==b['sha'][k] for k in a['sha']},code_hd=[hd(x,y) for x,y in zip(a['codes'],b['codes'])],dg_hd=int((torch.tensor(a['vectors']['dg'])!=torch.tensor(b['vectors']['dg'])).sum()),ca3_hd=int((torch.tensor(a['vectors']['ca3'])!=torch.tensor(b['vectors']['ca3'])).sum()),mismatch_delta=b['mismatch']-a['mismatch'],steps=[a['ca3_steps'],b['ca3_steps']],mode=[a['mode'],b['mode']])
@torch.no_grad()
def retrieval(a,seed,rows):
    c=core(a,seed);owner=c.life.hippo.episodic;dht=owner.vsa_dht
    reference=sorted([x for x in rows if x['arm']=='central'],key=lambda x:x['source'])
    mapping={};anchors=[]
    for rr in reference:
        o=rr['ticks'][0];v={k:torch.tensor(x) for k,x in o['vectors'].items()}
        id0=dht.next_ep_id
        assert owner.store_episode(v['ec'],v['dg'],v['ca3'],error=.5,uncertainty=.1,context=v['context'])
        mapping[rr['source']]=id0
        anchors.append(v['ec'].flatten())
    assert len(dht.episodes_vsa)==len(SOURCES)
    res=[]
    for rr in rows:
        for tick in rr['ticks']:
            code=[tuple(x) for x in tick['codes']]
            actual=owner.vsa_dht.retrieve_multiprobe(code,ca1_mismatch=tick['mismatch'],top_k=5)
            fixed=owner.vsa_dht.retrieve_multiprobe(code,ca1_mismatch=.35,top_k=5)
            target=mapping[rr['source']]
            ec=torch.tensor(tick['vectors']['ec']).flatten()
            scores=[float(torch.nn.functional.cosine_similarity(ec,a0,dim=0)) for a0 in anchors]
            rank=sorted(range(len(scores)),key=lambda i:(-scores[i],i))
            res.append(dict(source=rr['source'],arm=rr['arm'],tick=tick['tick'],target=target,adaptive_ids=actual['top_episode_ids'],fixed_ids=fixed['top_episode_ids'],adaptive_scores=actual['top_scores'],fixed_scores=fixed['top_scores'],adaptive_probes=actual['n_probes_used'],fixed_probes=fixed['n_probes_used'],ec_top1=rank[0],ec_target_cos=scores[rr['source']],ec_margin=scores[rank[0]]-scores[rank[1]],ec_unique_top=rank[0]==rr['source'] and scores[rank[0]]>scores[rank[1]]))
    return res
def run(a):
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assets={n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS};assert assets==ASSETS
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    rows=[];comparisons=[];ranks=[];t0=time.monotonic()
    for seed in (71,72):
        local=[]
        for i in range(len(SOURCES)):
            cases={arm:case(a,seed,i,arm) for arm in ARMS}
            local.extend(cases.values())
            assert len({c['source_sha'] for c in cases.values()})==1
            for name,l,r in [('iso_ach_ne','ach_low','ach_high'),('vigilance','vigilance_low','vigilance_high'),('da','da_low','da_high')]:
                for t in range(2):comparisons.append(dict(seed=seed,source=i,pair=name,tick=t+1,**compare(cases[l]['ticks'][t],cases[r]['ticks'][t])))
            print(seed,i,'elapsed',round(time.monotonic()-t0,2),flush=True)
        rows.extend(local);ranks.extend(dict(seed=seed,**x) for x in retrieval(a,seed,local))
    out=dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=assets,sources=SOURCES,arms=ARMS,physical_ticks=sum(len(x['ticks']) for x in rows),sll_updates=0,rows=rows,comparisons=comparisons,retrieval=ranks,elapsed=time.monotonic()-t0)
    with a.out.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
    print('done',len(rows),out['physical_ticks'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
