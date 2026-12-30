#!/usr/bin/env python3
"""Independent actual physical row alias audit for G12 native results.

This compact witness complements frozen full-bank/physical audit. It counts
real native distinct row vector bytes, never treats source-key row count as
physical distinction. No hypothetical acquisition or output authority.
"""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from audit_native_v3 import iter_receipts,req,unpack
from audit_phase_admission import digest_bank

def run(path):
    groups={};terms=set();restored=set();total=0;terminal=None;panels=collections.defaultdict(dict)
    for r in iter_receipts(path):
        st=r['stage'];g=(r.get('order'),r.get('arm'))
        if st=='arm_start':groups[g]=dict(bank=np.empty((0,64),np.float32),row_sources=collections.defaultdict(set),row_routes=collections.defaultdict(set),traces={},first=None,last=None,phase_waves=[],writes=collections.Counter(),admissions=collections.Counter())
        elif st=='relation_write'and g in groups:groups[g]['row_routes'][r['row']].add(r['source_key'])
        elif st=='relation_trace'and g in groups:groups[g]['traces'][r['row']]=r['status']
        elif st=='ca3_write'and g in groups:
            total+=1;o=groups[g];a=o['bank'];i=r['selected'];req(digest_bank(a)==r['bank_before'],'exact physical bank before actual write');v=unpack(r['pole_after']).astype(np.float32)
            if r['n_after']>r['n_before']:req(i==len(a),'actual append index');a=np.concatenate((a,v.reshape(1,64)),axis=0);o['bank']=a
            else:a[i]=v
            req(digest_bank(a)==r['bank_after'],'exact physical bank after actual write');o['row_sources'][i].add(r['key']);o['writes'][(r['key'].split('-')[1],'append'if r['n_after']>r['n_before']else'merge')]+=1
        elif st=='g12_admission_writer_join'and g in groups:groups[g]['admissions'][('new'if r['new']else'merged')]+=1
        elif st=='dose_summary'and g in groups:
            o=groups[g];a=o['bank'];hs=collections.defaultdict(list)
            for i,v in enumerate(a):hs[hashlib.sha256(v.tobytes()).hexdigest()].append(i)
            d=dict(wave=r['wave'],rows=len(a),unique_physical_poles=len(hs),alias_groups=[dict(vector_sha=h,rows=ix,sources=[sorted(o['row_sources'][i])for i in ix],route_keys=[sorted(o['row_routes'][i])for i in ix],trace_statuses=[o['traces'].get(i)for i in ix])for h,ix in hs.items()if len(ix)>1],trace_statuses=dict(collections.Counter(o['traces'].values())))
            o['phase_waves'].append(d)
        elif st=='panel'and g in groups and r['tag']in('retention-first','post-second'):
            selected=[x for x in r['events']if x['stage']=='selected_query'];read=[x for x in r['events']if x['stage']=='decoder_component'and x['pos']==0]
            req(len(selected)==1 and len(read)>=1 and r['ranks'],'actual paired free cue/read/score receipt')
            v=selected[0];unpack(v['q']);unpack(read[0]['read']);panels[(*g,r['tag'])][r['key'].split('-',2)[2]]=dict(source=r['key'],category=r['category'],q=v['q']['sha256'],row=v['indices'],read=read[0]['read']['sha256'],score=r['ranks'][0]['score_f32_sha256'],eventful=r['ranks'][0]['eventful'],exact=r['exact'])
        elif st=='arm_terminal'and g in groups:terms.add(g)
        elif st=='arm_restored'and g in groups:restored.add(g)
        elif st=='terminal':terminal=r
    req(terminal is not None and terminal['status']in ('MECHANICAL_COMPLETE','COMPLETE'),'complete actual run')
    out={}
    for g,o in groups.items():
        req(g in terms and g in restored and len(o['phase_waves'])%2==0,'complete restored two-phase arm');a=o['phase_waves'];first=panels[(*g,'retention-first')];second=panels[(*g,'post-second')];req(set(first)==set(second),'same role/template/source counterpart across hidden facets')
        prs=[dict(first=first[k],second=second[k],same_q=first[k]['q']==second[k]['q'],same_row=first[k]['row']==second[k]['row'],same_read=first[k]['read']==second[k]['read'],same_score=first[k]['score']==second[k]['score'])for k in sorted(first)]
        out['/'.join(g)]=dict(post_first=a[len(a)//2-1],post_second=a[-1],waves=a,writes={'/'.join(k):v for k,v in o['writes'].items()},admission_writes=dict(o['admissions']),paired_free=dict(n=len(prs),same_q=sum(x['same_q']for x in prs),same_row=sum(x['same_row']for x in prs),same_read=sum(x['same_read']for x in prs),same_score=sum(x['same_score']for x in prs),rows=prs))
    return dict(scope='exact physical native bank before/after each writer; row address byte aliases not autonomous knowledge',actual_writes=total,arms=out)

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print({k:{'post_first':(v['post_first']['rows'],v['post_first']['unique_physical_poles']),'post_second':(v['post_second']['rows'],v['post_second']['unique_physical_poles']),'admission_writes':v['admission_writes'],'paired_free':{x:y for x,y in v['paired_free'].items()if x!='rows'}}for k,v in d['arms'].items()})
if __name__=='__main__':main()
