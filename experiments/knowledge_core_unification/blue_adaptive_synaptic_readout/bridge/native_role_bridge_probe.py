"""Full-vocabulary real RACR+Blue prefix/temporal bridge smoke.
No learned controller or new readout in the decision path; receiver unqualified.
"""
from pathlib import Path
import argparse,hashlib,json,random
import numpy as np
import torch

from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from role_window import role_wave_session
from physical_window_extension import local_method,physical_frame,bits
from role_prefix_bridge import observe,array

ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783',
'merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
SOURCES=(('Alice',' carries',' garden'),('Boris',' follows',' office'))
PROMPTS=('Alice carries a parcel in the garden.','Boris follows a visitor in the office.')
LABELS=('gold circle','silver square')

def run(root,seed):
    for name,pin in ASSETS.items():
        if hashlib.sha256((root/'data/gpt2'/name).read_bytes()).hexdigest()!=pin:raise ValueError('tokenizer pin')
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    q=Flat(root,workers=1,cpu_threads=1,seed=seed,integration_config=IntegrationConfig(language_full_window=True,ticks_per_token=4),
           cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=True)
    try:
        loop=q.spiking_language_loop;loop.ensure_tokens(list(range(50257)))
        if loop.token_ids!=list(range(50257)):raise RuntimeError('full vocab missing')
        q.configure_online_learning(enabled=False);bank=NativeKnowledgeCore(2,Layout(width=512),seed=seed)
        hs=[]
        for parts in SOURCES:
            fields=[];off=0
            for literal,n in zip(parts,bank.layout.roles,strict=True):
                v=torch.stack([q.get_vec64(t) for t in q.encode_text(literal)]).mean(0).detach().cpu().numpy()
                fields.append(v[off:off+n]);off+=n
            hs.append(HarmonicCode.from_fields(bank.layout,fields))
        for prompt,label in zip(PROMPTS,LABELS,strict=True):
            for token in q.encode_text(prompt)+q.encode_text(label):q.get_vec64(token)
            if set(q.encode_text(prompt))&set(q.encode_text(label)):raise RuntimeError('target leak')
        start=int(q.chemistry.tick);acq=[]
        for i,(prompt,label,h) in enumerate(zip(PROMPTS,LABELS,hs,strict=True)):
            lesson=TokenizedDialogPair('blue-role-bridge',q.encode_text(prompt),q.encode_text(label))
            with q.native_knowledge_session(bank,h,mode='observe',budget=2) as s:
                stats=q.train_wave_with_neuromodulator_reward([lesson],wave_idx=i+1,
                    training_modules=('spiking','hippocampus','dendritic','onset'))
            acq.append(s.learn_observed(f'page-{i}') if stats.get('spiking_token_updates',0)>0 else 'native_no_update')
        training=int(q.chemistry.tick)-start
        if len(bank.pages)!=2:return dict(seed=seed,acquisition=acq,train_ticks=training,physical_ticks=training,cases=[],qualification='page acquisition failed')
        q.life.cfg.ticks_per_token=8
        q.moe_cortex.capture_zone_afferents=True
        bsha=bank.fingerprint();v=CoordinateView(q,bank)
        same=v.compose(*(v.address('page-0',r) for r in ROLES))
        mixed=v.compose(v.address('page-0','object'),v.address('page-1','relation'),v.address('page-0','context'))
        # Read-only fixed axis is a numeric CA3 plumbing probe, not a learned
        # semantic orientation. The actual original CA3 vector hash is required.
        axis=np.ones(64,dtype=np.float32);axis.setflags(write=False)
        cases=[]
        for name,lease,prompt,label in (('same',same,PROMPTS[0],LABELS[0]),('mixed',mixed,'Alice follows a visitor in the garden.',LABELS[0])):
            case=GenerationCase(name,'role-transport-only',prompt,(label,));pre=capture_native_checkpoint(q);arms={}
            for arm,mode,callback in (('clock','clock',False),('observe','observe',False),('bridge','observe',True),('unread_bridge','unread_first',True)):
                preds=[];current={};orig=loop.predict;components=q._language_token_components
                def components_capture(qvec,*a,**kw):
                    if current:raise RuntimeError('nested CA3 read')
                    value=qvec.detach().float().cpu().contiguous().numpy().reshape(64).copy();value.setflags(write=False)
                    current['ca3']=value
                    try:return components(qvec,*a,**kw)
                    finally:current.clear()
                def prefix_cb(admission,prefix):
                    if 'ca3' not in current:raise RuntimeError('missing actual CA3 vector')
                    return observe(admission,prefix,ca3=current['ca3'],ca3_axis=axis)
                def predict(out,token_ids,*a,**kw):
                    frames=tuple(map(physical_frame,out.zone_event_frames));logits=orig(out,token_ids,*a,**kw)
                    if list(token_ids)!=list(range(50257)) or logits.numel()!=50257:raise RuntimeError('vocabulary truncated')
                    preds.append(dict(frames=frames,score=bits(logits).sha,features=bits(loop.last_features).sha,event=bool(loop.last_spike_nonzero)))
                    return logits
                with role_wave_session(q,bank,v,lease,lease.h,mode=mode,budget=2,prefix_observer=prefix_cb if callback else None) as report:
                    with local_method(q,'_language_token_components',components_capture),local_method(loop,'predict',predict):
                        output=run_native_generation_probe(q,[case],max_tokens=2,max_physical_ticks=1000,max_seconds=180.,
                                                           mesh_recovery_extra_windows=0,release_adaptation=False)
                if capture_native_checkpoint(q)!=pre or bank.fingerprint()!=bsha:raise RuntimeError('rollback leak')
                windows=report['windows'];records=report['records']
                if len(windows)!=len(preds):raise RuntimeError('one finish/decode')
                diag=[];basal=0;direct=0
                for r,p in zip(records,preds,strict=True) if mode!='clock' else ():
                    if r.final.frames!=p['frames']:raise RuntimeError('frame identity')
                    for d in r.final.deliveries:
                        f=r.final.frames[d.tick-r.final.start-1]
                        ff=array(f.actual_afferents)
                        if ff is None or ff[d.zone].tobytes()!=d.afferent.data:raise RuntimeError('actual local basal join')
                        basal+=1;direct+=d.requested_dose>0
                    if callback:
                        ob=json.loads(r.prefix_diagnostic)
                        if (ob['action'] is not None or ob['native_utility_qualified'] or not ob['numeric_ca3_available']
                                or not ob['compact_temporal_diagnostics']['available']):
                            raise RuntimeError('incomplete read-only bridge')
                        diag.append(ob)
                a=dict(predictions=[dict(score=p['score'],features=p['features'],event=p['event'],frame_sha=[f.mesh.sha for f in p['frames']]) for p in preds],
                        native_windows=windows,physical_ticks=output['physical_ticks'],output=output,
                        diagnostics=diag,basal_joined=basal,direct_captured=direct)
                arms[arm]=a
            a,b,c=arms['clock'],arms['observe'],arms['bridge']
            for field in ('predictions','native_windows','physical_ticks'):
                if a[field]!=b[field] or a[field]!=c[field]:raise RuntimeError('observation/bridge changed physical read '+field)
            for field in ('raw_decisions','content_exact','completed_correct','learned_eos','immediate_eos'):
                rows=[x['output']['rows'][0].get(field) for x in (a,b,c)]
                if rows[0]!=rows[1] or rows[0]!=rows[2]:raise RuntimeError('bridge changed native decision')
            cases.append(dict(lease=name,exact_noop_and_bridge=True,arms=arms))
        return dict(seed=seed,registered_vocab=50257,architecture=loop.architecture_id,train_ticks=training,acquisition=acq,
                    page_count=len(bank.pages),cases=cases,physical_ticks=training+sum(a['physical_ticks'] for c in cases for a in c['arms'].values()),
                    qualification='actual full-vocab read-only role/temporal diagnostics and CA3 hash pin, not native ASAP or autonomous semantic gain')
    finally:q.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(run(a.root,a.seed),indent=2,allow_nan=False))
