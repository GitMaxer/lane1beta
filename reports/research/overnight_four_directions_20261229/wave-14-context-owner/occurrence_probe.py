import argparse,copy,json
from pathlib import Path
import torch
from context_live import setup,observe,ref_code,BASE,HELD,DUMMY,NOVEL,exact
from witness import seal
from occurrence import OccurrenceIndex
from literal_ledger import row_fingerprint
from probe import clock,sha,wt,PIN
from ziwago.app.data import TokenizedDialogPair

def run(a,seed,fixture):
    o,c,h,hf=setup(a,seed);txt,A,B=fixture
    tasks=[(txt,(A,B),'ready'),(txt,(B,A),'ready'),(txt,(A,B),'ready'),(txt,(B,A),'done'),(txt,(A,B),'ready'),
           ('other source',(DUMMY,NOVEL),'ready')]
    data=[]
    for j,(src,hist,response) in enumerate(tasks):
        t0=clock(c);n0=len(h.episodes);s0=int(c.spiking_language_loop.total_updates);obs=[seal(observe(c,hf,t)) for t in hist];onset=clock(c)+1
        original=h.store_episode;seen=[]
        ids=exact(' '+src);rids=c.encode_text(response);key=':'.join(map(str,[*ids,-1,*rids,c.eos_token_id]))
        old=[(i,ep) for i,ep in enumerate(h.episodes) if ep[5]['key']==key]
        assert len(old)<=1
        fp=row_fingerprint(old[0][1]) if old else None;dht0=copy.deepcopy(h.vsa_dht.episode_slot_codes)
        def store(*args,**kwargs):
            payload=kwargs.get('language_payload');assert payload and payload['key']==key
            assert list(payload['target_ids'])==[*rids,c.eos_token_id]
            start=clock(c);result=original(*args,**kwargs)
            seen.append(dict(tick=start,accepted=bool(result),key=payload['key'],query_sha=sha(payload['query']),target_ids=payload['target_ids'],
                             prior_owner=old[0][1][5]['dht_episode_id'] if old else None,context_sha=sha(kwargs['context'])))
            return result
        h.store_episode=store
        try:res=o.train_wave_with_neuromodulator_reward([TokenizedDialogPair('wave14-occurrence-'+str(j),ids,rids)],j+1,training_modules='joint',query_preparation_mode='consistent')
        finally:h.store_episode=original
        status=res['pair_training_statuses'][0];assert len(seen)==1
        st=seen[0];assert st['accepted']==bool(status['module_updates']['hippocampus'])
        if st['accepted']:
            assert len(h.episodes)==n0+1 and not old;ep=h.episodes[-1];i=len(h.episodes)-1;classification='accepted'
        else:
            assert len(h.episodes)==n0 and len(old)==1 and h.vsa_dht.episode_slot_codes==dht0;i,ep=old[0];assert row_fingerprint(ep)==fp;classification='exact_duplicate_refused'
        eid=ep[5]['dht_episode_id'];assert h.check_language_owner_addresses([(i,ep,eid)])[i]
        data.append(dict(source=src,source_code=ref_code(c,hf,src),history=obs,history_codes=[r['source_code'] for r in obs],onset=onset,eid=eid,key=key,
                         fingerprint=row_fingerprint(ep),classification=classification,terminal_store_observed=True,store=st,training_status=status['training_status'],
                         before=t0,after=clock(c),sll=int(c.spiking_language_loop.total_updates)-s0))
        print('occurrence',seed,j,classification,eid,clock(c),flush=True)
    index=OccurrenceIndex(h,c._id_to_token_raw,data);checks=[]
    def check(name,src,rows,onset,expected,H=h):
        hist=[x['source_code'] for x in rows[-2:]];r=index.rank(ref_code(c,hf,src),hist)
        result=index.admit(H,src,rows,onset,[x[1] for x in r]);assert result==expected,(name,result,expected)
        checks.append(dict(name=name,rank=r,result=result))
    first,second,repeat,conflict=data[:4]
    check('repeated same-context same-owner',txt,first['history'],first['onset'],(first['eid'],'admitted_observed_association'))
    check('same source other history different responses',txt,second['history'],second['onset'],(None,'ambiguous'))
    check('other source',data[-1]['source'],data[-1]['history'],data[-1]['onset'],(data[-1]['eid'],'admitted_observed_association'))
    check('unknown history',txt,data[-1]['history'],data[-1]['onset'],(None,'unknown'))
    check('missing',txt,first['history'][1:],first['onset'],(None,'invalid_observation'))
    assert index.admit(h,txt,first['history'],first['onset'],[])==(None,'not_returned')
    dh=copy.deepcopy(h);dh.episodes.pop(0)
    check('stale resident',txt,first['history'],first['onset'],(None,'stale'),dh)
    # Before contradictory response was added, both observed contexts would license
    # a single owner; reproduce on a coherent copy excluding the later response owner.
    dh=copy.deepcopy(h);ci=next(i for i,ep in enumerate(dh.episodes) if ep[5]['dht_episode_id']==conflict['eid']);dh.episodes.pop(ci);dh.vsa_dht._evict_episode(conflict['eid'])
    idx=OccurrenceIndex(dh,c._id_to_token_raw,[x for x in data if x['eid']!=conflict['eid']])
    shortlist=[v[1] for v in idx.rank(second['source_code'],second['history_codes'])]
    v=idx.admit(dh,txt,second['history'],second['onset'],shortlist);assert v==(first['eid'],'admitted_observed_association')
    checks.append(dict(name='same response both contexts after coherent owner removal',rank=shortlist,result=v))
    return dict(seed=seed,physical_ticks=clock(c),sll=int(c.spiking_language_loop.total_updates),owners=len(h.episodes),attempts=len(data),data=data,checks=checks)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    runs=[run(a,171,BASE[0]),run(a,172,HELD[0])];(a.dir/'occurrences.json').write_text(json.dumps(dict(source=PIN,runs=runs),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
