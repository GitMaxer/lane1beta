"""Exhaustive fixed G12-inventory adversarial component receipts; no Flat owner."""
import collections,json
import torch
from pathlib import Path
from test_strict_occurrences_v15b import T
from strict_occurrences_v15b import *
from g12_source_panel import category,key

def run():
    T.setUpClass();obj=T();out=[];refused=[];accepted=[];missing=[]
    for s in obj.ss:
        c=obj.core();w=witness(c,s);o=actual_stock(c,w);p=protected_plan(w,o,True)
        idx=next(i for i,t in enumerate(o.ids)if o.ids.count(t)>1);other=next(i for i,t in enumerate(o.ids)if i!=idx and t==o.ids[idx]);different=next(i for i,t in enumerate(o.ids)if t!=o.ids[idx]);attacks=[]
        x=list(o.ids);x[idx],x[different]=x[different],x[idx];attacks.append((o.sites,tuple(x),'distinct_id_reorder'))
        attacks.append((o.sites+(o.sites[-1],),o.ids+(o.ids[-1],),'insert_repeat'));attacks.append((o.sites[:idx]+o.sites[idx+1:],o.ids[:idx]+o.ids[idx+1:],'drop_repeat'))
        x=list(o.sites);x[idx],x[other]=x[other],x[idx];attacks.append((tuple(x),o.ids,'equal_id_site_reorder'))
        x=list(o.sites);x[other]=x[idx];attacks.append((tuple(x),o.ids,'equal_id_site_substitute'))
        for sites,ids,label in attacks:
            bad=False
            try:stock_occurrence(c,w,ids,sites)
            except (ValueError,RuntimeError):bad=True
            out.append(dict(source=s.source_id,source_sha=s.digest,attack=label,full_ids=w.bpe.token_ids,stock_ids=o.ids,stock_sites=o.sites,attack_ids=ids,attack_sites=sites,old_membership_only_pass=all(t in w.bpe.token_ids for t in ids),strict_occurrence_refused=bad));assert bad
        foreign=next(x for x in obj.ss if x.split=='train'and key(x)!=key(s));rows=[{key(foreign)}]
        if s.split!='train':
            bare=bare_stock_unknown_baseline(c,c.q);before=bank_snapshot(c)
            with StrictFixture(obj.reg,Policy('composed'),fixture=True).request(c,s,rows)as r:assert type(r)is Refusal;assert bank_snapshot(c)==before
            refused.append(dict(source=s.source_id,category=category(s),bare_equal_cue_control=bare,strict_refusal=r.__dict__));assert bare['actual_row']==0 and bare['trace_status']=='unique'and bare['actual_cue_sha']==bare['actual_selected_pole_sha']and r.native_cleanup_calls==0
        else:
            with StrictFixture(obj.reg,Policy('composed'),fixture=True).request(c,s,rows,training=True)as r:
                pl=r.begin(o.sites,o.ids);r.delivery('stimulus',pl.sites,pl.ids);r.delivery('sdr',pl.sites,pl.ids);q=c.compute_stimulus_vec64(list(pl.ids));sdr=c.dendritic_plateau_readout._compute_cortical_sdr2048(list(pl.ids));z,row=r.cleanup(q,sdr);assert row is None
                accepted.append(dict(source=s.source_id,stock=o.__dict__,protected=p.__dict__,log=r.t.log))
            d=obj.core();w2=witness(d,s);st=actual_stock(d,w2)
            with StrictFixture(obj.reg,Policy('cue'),fixture=True).request(d,s,rows,training=True)as r:
                pl=r.begin(st.sites,st.ids);r.delivery('stimulus',pl.sites,pl.ids);r.delivery('sdr',pl.sites,pl.ids);z=r.cleanup(d.q,torch.zeros(2048));assert type(z)is Refusal
                missing.append(dict(source=s.source_id,reason=z.status,refusal=z.__dict__))
    summary=dict(scope='component isolated actual pinned Flat BPE/clause and ReadoutMath old cue controls; no native owner, no natural-language effect',sources=len(obj.ss),attack_counts=dict(collections.Counter(r['attack']for r in out)),all_old_membership_pass=sum(r['old_membership_only_pass']for r in out),all_strict_refused=sum(r['strict_occurrence_refused']for r in out),held_equal_cue_old_rows=sum(r['bare_equal_cue_control']['actual_row']==0 for r in refused),held_scoped_zero_cleanup=sum(r['strict_refusal']['native_cleanup_calls']==0 for r in refused),held_refusal_types=dict(collections.Counter(r['strict_refusal']['status']for r in refused)),enrolled_empty_actual_native_no_match=len(accepted),cue_only_missing_refusal=len(missing),native_activation=False)
    return dict(summary=summary,attacks=out,held_scope=refused,known_empty_training=accepted,missing_cue=missing)
if __name__=='__main__':
    p=Path(__file__).with_name('results_v15b');r=run();(p/'adversarial_receipts.json').write_text(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n');(p/'summary.json').write_text(json.dumps(r['summary'],indent=2,sort_keys=True)+'\n');print(json.dumps(r['summary'],indent=2,sort_keys=True))
