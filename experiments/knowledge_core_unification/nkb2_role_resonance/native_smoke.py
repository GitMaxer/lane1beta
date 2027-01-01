"""Actual NKB1 page acquisition followed by read-only NKB2 lease transport.
Small full-vocabulary Flat; not a positive receiver/lexical acquisition claim.
No manually manufactured Event, no new memory authority or teacher at read.
"""
from __future__ import annotations
import argparse,json,random,time
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y450.run import read
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView,coordinate_session
from ..nkb2_coordinate.receiver import named_vector
from ziwago.memory.native_role_resonance import role_session
SEEDS=(28461,28463)
LESSONS=(('Copper rests above the north marker.','marble',('copper','above','north')),('Velvet rests below the south marker.','amber',('velvet','below','south')))


def run(seed,assets,out):
    assert not out.exists();torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    d=dict(seed=seed,status='running',scope='actual acquisition and coordinate transport, not lexical qualification',training=[],reads=[],physical_ticks=0)
    def save():
        temp=out.with_suffix('.partial');temp.write_text(json.dumps(d,allow_nan=False,separators=(',',':')));temp.replace(out)
    save()
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False)
        bank=NativeKnowledgeCore(2,Layout(),capacity=2);v=CoordinateView(core,bank)
        for i,(prompt,answer,source) in enumerate(LESSONS):
            h=HarmonicCode.from_fields(bank.layout,[named_vector([role,label],n) for role,label,n in zip(ROLES,source,bank.layout.roles)])
            assert not set(core.encode_text(answer))&set(core.encode_text(prompt))
            begin=clocks(core);start=time.perf_counter()
            with core.native_knowledge_session(bank,h,mode='observe',budget=2) as session:
                stats=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('nkb2-typed-observation',core.encode_text(prompt),core.encode_text(answer))],wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode='native')
            update=int(stats.get('spiking_token_updates',0));status=session.learn_observed(f'fact-{i}') if update else 'no_native_update'
            used=clocks(core)[0]-begin[0];assert used>0 and clocks(core)[1]-begin[1]==used
            d['physical_ticks']+=used;d['training'].append(dict(status=status,ticks=used,updates=update,source=h.fingerprint,windows=session.windows,elapsed_seconds=time.perf_counter()-start));save()
        d['pages']=len(bank.pages);d['bank_before']=bank.fingerprint()
        if not bank.pages:d['status']='no_physically_acquired_page';save();return
        page=bank.pages[0];same=v.compose(*(v.address(page.key,r) for r in ROLES));leases={'observe':same,'CB':same,'flat':same,'role_CB':same}
        if len(bank.pages)==2:
            other=bank.pages[1];leases['mixed_CB']=v.compose(v.address(page.key,'object'),v.address(other.key,'relation'),v.address(page.key,'context'))
            assert leases['mixed_CB'].h.fingerprint not in {p.code.fingerprint for p in bank.pages}
            leases['mixed_role_CB']=leases['mixed_CB']
        i=int(page.key[-1]);prompt,answer,_=LESSONS[i];case=dict(id='transport',phase='A',train=prompt,test=prompt,answer=answer)
        parent=state_hash(core);rp=rng_pin();clock=clocks(core)
        stock=read(core,[case]);d['physical_ticks']+=stock['report']['physical_ticks'];d['stock']=stock;save()
        for mode,lease in leases.items():
            assert state_hash(core)==parent and rng_pin()==rp and clocks(core)==clock
            start=time.perf_counter()
            is_role='role_CB' in mode
            cm=role_session(core,bank,view=v,lease=lease,budget=2) if is_role else coordinate_session(core,bank,v,lease,mode='CB' if mode=='mixed_CB' else mode,budget=2)
            with cm as receipts:
                rr=read(core,[case])
            ticks=rr['report']['physical_ticks'];d['physical_ticks']+=ticks
            windows=receipts if is_role else receipts[0].windows
            if is_role:
                for w in windows:
                    assert w['operator_calls']==0 and w['acquired'] and w['role_addressed']
                    planned={(r['record'],r['role'],r['zone']):r['geometry'] for r in w['resonances']}
                    for r in w['deliveries']:
                        assert (r['record'],r['kind'],r['zone']) in planned
                        assert r['geometry']==planned[r['record'],r['kind'],r['zone']]
                    assert all((r['record'],r['role']) not in {(q['record'],q['kind']) for q in w['deliveries']} for r in w['deferred'])
            exact=[r['scores_sha'] for r in rr['rows']]==[r['scores_sha'] for r in stock['rows']]
            if mode=='observe':assert exact
            assert state_hash(core)==parent and rng_pin()==rp and clocks(core)==clock and bank.fingerprint()==d['bank_before']
            d['reads'].append(dict(mode=mode,source=lease.h.fingerprint,lineage=lease.lineage,ticks=ticks,windows=windows,score_parity=exact,result=rr,elapsed_seconds=time.perf_counter()-start));save()
        d['status']='complete';d['bank_after']=bank.fingerprint();save()
    except BaseException as ex:
        d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
    finally:core.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args();run(a.seed,a.assets,a.out)
