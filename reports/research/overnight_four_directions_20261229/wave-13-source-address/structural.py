"""Actual joint owners with byte-exact ingress and frozen structural reference."""
import argparse,copy,json,random,hashlib
from pathlib import Path
import numpy as np
import torch
from ziwago.organism_core import ZiwagoOrganism
from ziwago.organism.integrated import IntegrationConfig
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import runtime_source_sha256
from layout import exact,raw
from detail import detail_residual
from ziwago.cognition.language.query_preparation import build_ordered_residual
from drift import local,generation
from shadow import frozen_index
from competition import *
from local_rules import storkey,variant
from probe import clock,sha,wt,PIN,ASSETS
from router import budgeted,rank_ref
from oracle import raw_scan,buckets

BASE=[
 ('leading','    item = blue','item = blue'),('trailing','archive red  ','archive red'),
 ('line','row alpha\nrow beta','row alpha row beta'),('tab','record\talpha beta','record alpha beta'),
 ('short','archive marker 猫','archive marker 狗'),('short_symbol','record signal +7','record signal -7'),
 ('role','the doctor follows the pilot','the pilot follows the doctor'),('negation','the switch is open','the switch is not open'),
 ('unicode','résultat noir\u00a0','résultat noir'),('punct','record alpha||beta','record alpha|beta'),
 ('prefix','common introductory phrase '+('archive '*8)+'猫','common introductory phrase '+('archive '*8)+'狗'),
 ('case','Record ID Alpha','record ID Alpha'),('arabic','سجل\tألف باء','سجل ألف باء'),('composition','record café','record cafe\u0301'),
 ('order','red blue green','green blue red'),('spaces','record  alpha beta','record alpha  beta')]
HELD=[
 ('leading','\tpacket ready','packet ready'),('trailing','file result\n','file result'),
 ('line','log east\r\nlog west','log east\nlog west'),('tab','document\u2003red value','document red value'),
 ('short','capture icon 山','capture icon 川'),('short_symbol','count marker <9','count marker >9'),
 ('role','the nurse helps the sailor','the sailor helps the nurse'),('negation','the valve is closed','the valve is not closed'),
 ('unicode','\u3000項目 青','項目 青'),('punct','archive item:beta','archive item;beta'),
 ('prefix','begin archive common '+('marker '*8)+'山','begin archive common '+('marker '*8)+'川'),
 ('case','Folder CODE A','folder CODE A'),('greek','γράψε\tνέο κύμα','γράψε νέο κύμα'),
 ('composition','archive naïve','archive nai\u0308ve'),('order','mercury silver gold','gold silver mercury'),('spaces','save  alpha beta','save alpha  beta')]
UNKNOWN=['record marker 鳥','archive blue green','packet result unknown','the teacher follows the pupil','the valve is not locked','log north\nlog south','unseen café','red green blue gold']
MODES=('stock','literal','ordered','detail')
def ref(c,h,txt,mode):
    ids=exact(' '+txt);assert raw(c._id_to_token_raw,ids)==b' '+txt.encode()
    stock=c.encode_text(txt);q=c.compute_stimulus_vec64(stock)
    if mode=='literal':q=c.compute_stimulus_vec64(ids)
    elif mode=='ordered':q,_=build_ordered_residual(c,txt,q,token_ids=stock)
    elif mode=='detail':q,_=detail_residual(c,ids,q)
    return local(h,q,.5,0.,0.)['cue'],sha(q),ids
def geometry(h):return {k:sha(getattr(h,k)) for k in ('w_in_ec','w_ec_dg','w_dg_ca3','dg_thresh','grid_phase','grid_freq')}
def train(a,seed,group):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    o=ZiwagoOrganism(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',
                     auto_load_checkpoint=False,integration_config=IntegrationConfig(language_full_window=True))
    c=o.core_organism;h=c.life.hippo.episodic;hf=copy.deepcopy(h);geom=geometry(hf)
    dat=[];rows={m:[] for m in MODES}
    fixture=BASE if group=='base' else HELD
    for i,(fam,txt) in enumerate([(fam,v) for fam,l,r in fixture for v in (l,r)]):
        ss={m:ref(c,hf,txt,m) for m in MODES}
        p=TokenizedDialogPair('wave13-'+str(i),ss['literal'][2],c.encode_text('ready'))
        n0=len(h.episodes);t0=clock(c);s0=int(c.spiking_language_loop.total_updates)
        result=o.train_wave_with_neuromodulator_reward([p],i+1,training_modules='joint',query_preparation_mode='consistent')
        st=result['pair_training_statuses'][0]
        assert st['module_updates']['hippocampus']==1 and len(h.episodes)==n0+1
        ep=h.episodes[-1];eid=ep[5]['dht_episode_id'];assert h.check_language_owner_addresses([(n0,ep,eid)])[n0]
        assert ep[5]['key']==':'.join(map(str,[*p.stimulus_ids,-1,*p.response_ids,c.eos_token_id]))
        for m in MODES:rows[m].append(ss[m][0].clone())
        dat.append(dict(i=i,family=fam,source=txt,eid=eid,ids=p.stimulus_ids,source_sha=hashlib.sha256(txt.encode()).hexdigest(),
                        before=t0,after=clock(c),sll=int(c.spiking_language_loop.total_updates)-s0,status=st['training_status'],
                        refs={m:dict(cue=ss[m][0].flatten().tolist(),cue_sha=sha(ss[m][0]),q_sha=ss[m][1]) for m in MODES}))
        print('struct train',seed,i,clock(c),flush=True)
    assert geometry(hf)==geom and len(dat)==32
    return o,hf,dat,rows
def run(a,seed,group):
    o,hf,dat,refs=train(a,seed,group);c=o.core_organism;h=c.life.hippo.episodic;dht=h.vsa_dht
    labels=[r['source'] for r in dat];ids=[r['eid'] for r in dat]
    owners={r['eid']:tuple(r['ids']) for r in dat}
    models={}
    for m in MODES:
        x=torch.stack(refs[m]);b=build(h.w_ca3,h.w_ca3_seq,h.w_ca3_assoc,x,x,labels)
        st=variant(b,w=storkey(x));code={eid:dht.vector_to_block_code((b.anchors[i]>0).float(),2) for i,eid in enumerate(ids)}
        models[m]=(b,st,code,frozen_index(dht,ids,code),{eid:(b.anchors[i]>0).float() for i,eid in enumerate(ids)})
    stockcopy=frozen_index(dht,ids);native_codes=copy.deepcopy(dht.episode_slot_codes)
    t0=clock(c);sll=int(c.spiking_language_loop.total_updates);weights=wt(h)
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    qrows=[]
    for i,txt in enumerate(labels+UNKNOWN):
        with c.evaluation_context():r=generation(o,txt)
        assert clock(c)==t0 and wt(h)==weights and dht.episode_slot_codes==native_codes
        p=r['prep']['frames'][-1];q=[tuple(v) for v in p['codes']]
        assert stockcopy.retrieve_multiprobe(q,p['mismatch'],5)==p['direct_dht']
        source_ids=tuple(exact(' '+txt));target=ids[i] if i<len(ids) else None
        row=dict(seed=seed,i=i,source=txt,owner=target,ticks=r['ticks'],native=p['direct_dht'],decoder=r['decoder'],arms=[],fusion=[])
        for noise in (0.,.20,.50):
            vals_={}
            for m,(b,st,code,index,source) in models.items():
                cue,qsha,exact_ids=ref(c,hf,txt,m)
                if target is not None:assert sha(cue)==dat[i]['refs'][m]['cue_sha']
                z=noisy(cue,noise,seed*10000+i);y,_,_=retrieve(st,z,6,'source_proj')
                query=list(q);query[2]=dht.vector_to_block_code(y,2)
                b0=buckets(index,query,p['mismatch']);b1=budgeted(index,query,p['mismatch'])
                s0,_,_,n0=raw_scan(index,query,b0);s1,_,_,n1=raw_scan(index,query,b1);assert n1<=n0
                t0_,_=rank_ref(s0,source,y);t1_,_=rank_ref(s1,source,y)
                rr=index.retrieve_multiprobe(query,p['mismatch'],5)
                def admit(top):
                    matches=[eid for eid in top if code[eid]==query[2]]
                    verified=[eid for eid in matches if owners[eid]==source_ids]
                    return verified[0] if len(verified)==len(matches)==1 else None
                row['arms'].append(dict(mode=m,noise=noise,native_result=rr,ref_top=t0_,aware_ref_top=t1_,
                         budget_native=n0,budget_aware=n1,reachable=target in s0,aware=target in s1,
                         receipt=admit(t1_),score=score(y,b.anchors,i if target is not None else None),pre=pre_score(z,b.anchors,i if target is not None else None),
                         source_tie=len([eid for eid in source if torch.equal(source[eid],y.flatten())])))
                vals_[m]=(s1,y,source,query,n1,code)
            # Union of two genuinely proposed native candidate sets. Ranking uses
            # two continuous population Hamming readouts, never source text/owner ID.
            for left,right in [('stock','detail'),('literal','detail'),('ordered','detail')]:
                a0,b0=vals_[left],vals_[right]
                union=set(a0[0])|set(b0[0])
                def score2(eid):
                    return sum(int(((x[2][eid]>0)==(x[1].flatten()>0)).sum()) for x in (a0,b0))
                top=sorted(union,key=lambda eid:(-score2(eid),-(a0[0].get(eid,0)+b0[0].get(eid,0)),eid))[:5]
                matches=[eid for eid in top if all(x[5][eid]==x[3][2] for x in (a0,b0))]
                verified=[eid for eid in matches if owners[eid]==source_ids]
                row['fusion'].append(dict(mode=left+'+'+right,noise=noise,top=top,cost=a0[4]+b0[4],receipt=verified[0] if len(verified)==len(matches)==1 else None,reachable=target in union))
        qrows.append(row);print('struct query',seed,i,flush=True)
    return dict(seed=seed,group=group,training_ticks=t0,physical_ticks=t0+sum(r['ticks'] for r in qrows),sll=sll,owners=len(dat),
        rows=dat,queries=qrows,geometry=geometry(hf),distinct={m:dict(population=len(torch.unique(v[0].anchors,dim=0)),sampled=len(set(v[2].values()))) for m,v in models.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    for seed,group in ((155,'base'),(156,'heldout')):
        r=run(a,seed,group);(a.dir/f'struct_{seed}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
