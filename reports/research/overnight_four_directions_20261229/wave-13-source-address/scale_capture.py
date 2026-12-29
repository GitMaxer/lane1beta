"""Actual lifelong geometry stress: cross native DG neurogenesis tick 500."""
import argparse,copy,json,random
from pathlib import Path
import numpy as np
import torch
from ziwago.organism_core import ZiwagoOrganism
from ziwago.organism.integrated import IntegrationConfig
from ziwago.app.data import TokenizedDialogPair
from drift import reference,generation
from shadow import frozen_index
from probe import clock,sha,wt,PIN
from competition import *
from local_rules import storkey,variant

SUBJECTS=('amber lamp','silver cup','blue notebook','wooden chair','small boat','brass key','green plant','paper map',
          'glass jar','old clock','stone bridge','red coat','iron gate','wool scarf','white bowl','brown box',
          'blue bicycle','copper bell','empty bottle','garden lantern','yellow kite','oak table','black umbrella','linen bag',
          'porcelain plate','silver spoon','canvas tent','ceramic pot','leather glove','green vase','wicker basket','red book',
          'brass compass','white candle','iron ladder','round mirror','blue curtain','soft pillow','brown shoe','wooden frame',
          'glass bead','paper envelope','red pencil','copper wire','silver ring','stone bowl','green tile','cotton towel',
          'yellow ribbon','brass hinge','blue folder','black pen','wooden shelf','small needle','white scarf','orange cup')
VERBS=('rests beside','stands under','lies near','sits behind','hangs above','waits beside','remains near','appears behind')
OBJECTS=('the window','the cabinet','the doorway','the bench','the garden','the clock','the basket','the shelf')
def fixture(seed):
    rng=random.Random(seed)
    n=list(SUBJECTS);rng.shuffle(n)
    return [(f'{sub} {VERBS[i%8]} {OBJECTS[(i*3+seed)%8]}','ready') for i,sub in enumerate(n)]
def geom(h):return {k:sha(getattr(h,k)) for k in ('w_in_ec','w_ec_dg','w_dg_ca3','dg_thresh','grid_phase','grid_freq')}
def evaluate(c,h,hf,rows,seed):
    labels=[r['prompt'] for r in rows];x=torch.tensor([r['frozen_cue'] for r in rows]).unsqueeze(1);live=torch.tensor([r['live_cue'] for r in rows]).unsqueeze(1)
    summary={}
    for name,xx,owner in [('frozen',x,hf),('mixed_live',live,h)]:
        b=build(h.w_ca3,h.w_ca3_seq,h.w_ca3_assoc,xx,xx,labels);st=variant(b,w=storkey(xx))
        metrics={}
        exact_hash=0
        for noise in (0.,.20,.50):
            vals_=[]
            for i,label in enumerate(labels):
                _,ref=reference(c,owner,label,'raw');cue=ref['cue'];exact_hash+=int(noise==0. and sha(cue)==rows[i]['frozen_sha' if name=='frozen' else 'live_sha'])
                z=noisy(cue,noise,seed*10000+i)
                p,_,_=retrieve(b,z,6,'source_proj');s,_,_=retrieve(st,z,6,'source_proj')
                vals_.append(dict(pre=pre_score(z,b.anchors,i),projector=score(p,b.anchors,i),storkey=score(s,b.anchors,i)))
            metrics[str(noise)]={k:dict(n=len(vals_),unique=sum(v[k]['unique'] for v in vals_),target=sum(v[k]['target'] for v in vals_)/len(vals_),
                                        margin=sum(v[k]['margin'] for v in vals_)/len(vals_)) for k in ('pre','projector','storkey')}
        codes=[h.vsa_dht.vector_to_block_code((a>0).float(),2) for a in b.anchors]
        summary[name]=dict(source_cue_exact=exact_hash,unique_patterns=len(torch.unique(b.anchors,dim=0)),unique_shard_codes=len(set(codes)),stats=metrics)
    return summary

def run(a,seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    o=ZiwagoOrganism(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',
                     auto_load_checkpoint=False,integration_config=IntegrationConfig(language_full_window=True))
    c=o.core_organism;h=c.life.hippo.episodic;hf=copy.deepcopy(h)
    initial=geom(h);frozen=geom(hf);births=[];rows=[];checkpoints=[]
    orig=h.neurogenesis
    def birth(*args,**kwargs):
        w=h.w_ec_dg.clone();before=geom(h);n=orig(*args,**kwargs)
        births.append(dict(tick=h.tick_n,count=n,changed_rows=int((w!=h.w_ec_dg).any(dim=1).sum()),before=before,after=geom(h)));return n
    h.neurogenesis=birth
    for i,(p,r) in enumerate(fixture(seed)):
        _,live=reference(c,h,p,'raw');_,fixed=reference(c,hf,p,'raw')
        n0=len(h.episodes);t0=clock(c);sll=int(c.spiking_language_loop.total_updates)
        pair=TokenizedDialogPair('wave12-scale-'+str(i),c.encode_text(p),c.encode_text(r))
        result=o.train_wave_with_neuromodulator_reward([pair],i+1,training_modules='joint',query_preparation_mode='consistent')
        st=result['pair_training_statuses'][0]
        if st['module_updates']['hippocampus']:
            assert len(h.episodes)==n0+1
            ep=h.episodes[-1];eid=ep[5]['dht_episode_id'];idx=len(h.episodes)-1
            assert h.check_language_owner_addresses([(idx,ep,eid)])[idx]
            rows.append(dict(i=i,prompt=p,answer=r,eid=eid,before=t0,after=clock(c),sll=int(c.spiking_language_loop.total_updates)-sll,
                             status=st['training_status'],live_cue=live['cue'].flatten().tolist(),frozen_cue=fixed['cue'].flatten().tolist(),
                             live_sha=sha(live['cue']),frozen_sha=sha(fixed['cue']),geometry=geom(h)))
        if len(rows) in (16,32,56) and not any(x['owners']==len(rows) for x in checkpoints):
            checkpoints.append(dict(owners=len(rows),tick=clock(c),births=len(births),geometry=geom(h),metrics=evaluate(c,h,hf,rows,seed)))
        print('scale train',seed,i,clock(c),len(rows),len(births),flush=True)
    h.neurogenesis=orig
    assert len(rows)==len(SUBJECTS) and births and geom(hf)==frozen
    t=clock(c);sll=int(c.spiking_language_loop.total_updates);weights=wt(h)
    ids=[r['eid'] for r in rows];dht=h.vsa_dht
    x=torch.tensor([r['frozen_cue'] for r in rows]).unsqueeze(1);b=build(h.w_ca3,h.w_ca3_seq,h.w_ca3_assoc,x,x,[r['prompt'] for r in rows]);st=variant(b,w=storkey(x))
    codes={eid:dht.vector_to_block_code((b.anchors[i]>0).float(),2) for i,eid in enumerate(ids)}
    aux=frozen_index(dht,ids,codes);native_copy=frozen_index(dht,ids)
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    qrows=[]
    chosen=list(range(0,len(rows),4))+[len(rows)-1]
    for i in chosen:
        p=rows[i]['prompt']
        with c.evaluation_context():r=generation(o,p)
        assert clock(c)==t and wt(h)==weights
        final=r['prep']['frames'][-1];qs=[tuple(v) for v in final['codes']]
        assert native_copy.retrieve_multiprobe(qs,ca1_mismatch=final['mismatch'],top_k=5)==final['direct_dht']
        _,ref=reference(c,hf,p,'raw');z=noisy(ref['cue'],.2,seed*10000+i);y,_,_=retrieve(st,z,6,'source_proj')
        qs[2]=dht.vector_to_block_code(y,2)
        qrows.append(dict(i=i,eid=ids[i],query_codes_native=final['codes'],query_codes_aux=[list(v) for v in qs],mismatch=final['mismatch'],native=final['direct_dht'],aux=aux.retrieve_multiprobe(qs,ca1_mismatch=final['mismatch'],top_k=5),
                          source_score=score(y,b.anchors,i),ticks=r['ticks']))
        print('scale query',seed,i,flush=True)
    return dict(seed=seed,owners=len(rows),training_ticks=t,sll=sll,births=births,initial=initial,final=geom(h),frozen=frozen,
                physical_ticks=t+sum(r['ticks'] for r in qrows),checkpoints=checkpoints,rows=rows,queries=qrows,
                index=dict(n_shards=dht.n_shards,n_blocks=dht.n_blocks,block_len=dht.block_len,shard_capacity=dht.shard_capacity,n_lsh_buckets=dht.n_lsh_buckets,role_codes=dht.role_codes,owners=[dict(eid=eid,salience=dht.episodes_vsa[eid][1],native=dht.episode_slot_codes[eid],aux=aux.episode_slot_codes[eid]) for eid in ids]))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--seeds',nargs='+',type=int,default=[153,154]);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    for seed in a.seeds:
        r=run(a,seed);(a.dir/f'address_scale_{seed}.json').write_text(json.dumps(dict(source=PIN,result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
