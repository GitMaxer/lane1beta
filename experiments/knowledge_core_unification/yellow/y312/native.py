"""Actual native evaluations on disposable copies of the original physiological state."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from ziwago.organism.trainer_handoff import data_sha256
from ..y295.native import pack,unpack,QUERIES,ARMS,SEEDS
from ..y250.readout import metrics
from ..y276.bank import canonical

def native(core,d,torch,checkpoint=None):
    c=d['capture'];m=c['manifest'];seed=m['seed'];assert c['status']=='complete' and c['rollback_exact']
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def arr(t):return t.detach().float().cpu().contiguous().numpy().copy()
    mesh=core.moe_cortex.synaptic_mesh;loop=core.spiking_language_loop
    def weights():return dict(zone=pack(arr(mesh.zone_connection_weights)),recurrent=pack(arr(mesh.recurrent_connection_weights)))
    def frozen():
        return {k:sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k,t in dict(zone_targets=mesh.zone_targets,recurrent_targets=mesh.recurrent_targets,mesh_encoder=loop.mesh_vector_encoder,temporal_encoder=loop.temporal_encoder,projector=loop.w_projector,router=core.moe_cortex.w_router).items()}
    assert digest()==m['owner'] and weights()==m['initial_weights'] and frozen()==m['frozen']
    w=world(seed+20000,28);body=w.body;mem=Memory.acquire(body,('sense',),width=256,seed=seed);large=Memory.acquire(body,('sense',),width=512,seed=seed)
    assert (mem.generation,large.generation)==(m['memory256'],m['memory512'])
    for s,record in m['truth'].items():
        key=tuple(record['key']);f=factual(body,_probe(key));assert f.evidence.status=='observed' and canonical(f.evidence.pins)==canonical(record['pins'])
    base=core.export_runtime_state();pin=digest();rng=(torch.random.get_rng_state(),np.random.get_state(),random.getstate())
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));truth=m['truth'];B=unpack(c['decoder']['B']);bias=unpack(c['decoder']['b'])
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2])
        assert digest()==pin and weights()==m['initial_weights'] and frozen()==m['frozen']
    def set_weights(wt):
        for k,t in (('zone',mesh.zone_connection_weights),('recurrent',mesh.recurrent_connection_weights)):
            a=unpack(wt[k]);assert a.shape==tuple(t.shape)
            with torch.no_grad():t.copy_(torch.from_numpy(a).to(t))
        assert weights()==wt and frozen()==m['frozen']
    ref={(r['source'],r['query_index']):r for r in c['initial']}
    def read(wt):
        rr=[]
        for part in ('old','new'):
            for s in m['groups'][part]:
                for j,template in enumerate(QUERIES):
                    restore();set_weights(wt)
                    text=template.format(s);ids=list(map(int,core.encode_text(text)));x=arr(core.compute_stimulus_vec64(ids)).reshape(64);a=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
                    assert ids==ref[s,j]['ids'] and pack(x)==ref[s,j]['input']
                    raw=[];counts=[];first=None
                    for i in range(4):
                        o=core._single_tick_cortical_step(a,hippocampal_learning_override=False);f=o.zone_event_frames[-1];v=arr(f.mesh_activity).reshape(128);n=int(torch.count_nonzero(f.mesh_final_source>=0).item());raw.append(v);counts.append(n)
                        if n and first is None:first=i
                    assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(start[0]+4,start[1]+4) and weights()==wt and frozen()==m['frozen']
                    feature=np.zeros(128,float) if first is None else raw[first].astype(float)
                    rr.append(dict(source=s,query_index=j,cue=text,ids=ids,input=pack(x),raw=pack(np.stack(raw)),winners=counts,first=first,prediction=(feature@B+bias).tolist()))
        restore();return rr
    result=dict(seed=seed,source_owner=pin,protocol='Y312-v1',initial=[],arms={})
    if checkpoint is not None and checkpoint.exists():
        result=json.loads(checkpoint.read_text());assert result['source_owner']==pin and result['seed']==seed and result['protocol']=='Y312-v1'
    def save():
        if checkpoint is not None:
            tmp=checkpoint.with_suffix('.tmp');tmp.write_text(json.dumps(result,separators=(',',':'),allow_nan=False));tmp.replace(checkpoint)
    if not result['initial']:
        result['initial']=read(m['initial_weights'])
        for r,q in zip(result['initial'],c['initial'],strict=True):
            assert (r['source'],r['query_index'],r['ids'],r['winners'],r['raw'])==(q['source'],q['query_index'],q['ids'],q['winners'],q['raw'])
        save()
    for arm in ARMS:
        if arm in result['arms']:continue
        phases={}
        for phase in ('old','new'):
            wt=c['arms'][arm][phase]['weights'];phases[phase]=dict(weights=wt,read=read(wt));print(seed,arm,phase,flush=True)
        result['arms'][arm]=phases;save()
    restore();result.update(physical_ticks=672,initial_bitwise=True,rollback_exact=True,training_ticks=0)
    return result

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    d=json.loads(a.capture.read_text());seed=d['capture']['manifest']['seed'];assert seed in SEEDS
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    checkpoint=a.out.with_suffix('.partial.json')
    try:c=native(core,d,torch,checkpoint)
    finally:core.close()
    out=dict(scope='disposable native weight-only cue-read counterfactual, no learning or activation',assets=ASSETS,torch=torch.__version__,capture=c)
    tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(a.out)
    if checkpoint.exists():checkpoint.unlink()
if __name__=='__main__':main()
