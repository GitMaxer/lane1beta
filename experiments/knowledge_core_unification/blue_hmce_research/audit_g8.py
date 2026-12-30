#!/usr/bin/env python3
"""R9 independent G8 actual native filter preservation audit. No owner, no labels."""
from __future__ import annotations
import argparse,base64,gzip,hashlib,json,sys
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from benchmark import require,sha,to_json,gzip_lines
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'blue_hmce_engineering'))
import crossed_panel as cp
VOCAB_SHA='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
MERGES_SHA='1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'
ARMS=('stock','preserve','sham');TH=.985

def bytes_decoder():
    byte_values=list(range(33,127))+list(range(161,173))+list(range(174,256));codepoints=byte_values.copy();extra=0
    for v in range(256):
        if v not in byte_values:byte_values.append(v);codepoints.append(256+extra);extra+=1
    return dict(zip(map(chr,codepoints),byte_values))
def load_vocab(vocab,merges):
    b=Path(vocab).read_bytes();require(sha(b)==VOCAB_SHA and sha(Path(merges).read_bytes())==MERGES_SHA,'pinned public GPT2 assets')
    d=json.loads(b);require(len(d)==50257 and set(d.values())==set(range(50257)),'complete public GPT2 vocabulary');rev={v:k for k,v in d.items()};dec=bytes_decoder()
    return {i:bytes(dec[c]for c in t)for i,t in rev.items()}
def arr(r,n=None):
    b=base64.b64decode(r['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(r['dtype'])).reshape(r['shape']);require(sha(b)==r['sha256']and np.isfinite(a).all()and(n is None or a.size==n),'exact native tensor receipt')
    return a.copy()
def inner_q(r):
    b=base64.b64decode(r['vector64_b64'],validate=True);a=np.frombuffer(b,dtype='<f4');require(a.shape==(64,)and np.isfinite(a).all()and sha(b)==r['vector_sha'],'exact actual inner stimulus vector64');return a.copy()
def unit(x):
    v=np.asarray(x,float).ravel();n=float(np.linalg.norm(v));return v/n if n>1e-12 else None
def distance(x,y):
    if x is None or y is None:return None
    require(x.shape==y.shape,'same observed shape');a,b=unit(x),unit(y);raw=float(np.linalg.norm(x.astype(float)-y.astype(float)))
    return dict(exact=bool(np.array_equal(x,y)),raw_l2=raw,unit_l2=float(np.linalg.norm(a-b))if a is not None and b is not None else None,cos=float(a@b)if a is not None and b is not None else None)

def literal_witness(case,pieces):
    raw=case['raw'].encode();require(sha(raw)==case['raw_sha'],'actual source raw SHA');f=cp.parse(raw);require(f is not None and len(f.participants)==2,'exact V4 literal source witness')
    spans=[];span_named=[]
    for i,p in enumerate(f.participants):
        for kind,s in [('ref',p.identity),('mass',p.measurement)]:
            spans.append([s.start,s.end]);span_named.append(dict(participant=i,role=p.grammatical_role,kind=kind,span=[s.start,s.end],literal=s.text(raw)))
    ids=case['prompt_ids'];chunks=[pieces[i]for i in ids];require(b''.join(chunks)==b' '+raw,'actual vocabulary pieces reconstruct exact leading-space source')
    bounds=[];n=0
    for t in chunks:bounds.append((n,n+len(t)));n+=len(t)
    protected=sorted({i for a,b in spans for i,(l,r)in enumerate(bounds)if l<b+1 and r>a+1});require(all(any(l<b+1 and r>a+1 for l,r in bounds)for a,b in spans),'all four witnessed literal fields have BPE evidence')
    for s in span_named:
        a,b=s['span'];s['sites']=[i for i,(l,r)in enumerate(bounds)if l<b+1 and r>a+1];s['ids']=[ids[i]for i in s['sites']]
    return dict(spans=spans,protected=protected,fields=span_named,pieces=[base64.b64encode(t).decode()for t in chunks])
def validate_inventory(cases,pieces):
    require(len(cases)==32 and len({c['key']for c in cases})==32 and len({c['raw_sha']for c in cases})==32 and len({tuple(c['prompt_ids'])for c in cases})==32,'32 distinct source and BPE receipts')
    groups=defaultdict(list);witness={c['key']:literal_witness(c,pieces)for c in cases}
    for c in cases:groups[c['pair']].append(c)
    require(len(groups)==16 and Counter(c['category']for c in cases)=={'ref':16,'mass':16}and len({c['ref_group']for c in cases})==6,'16 paired sources across six ref groups')
    P={}
    for pair,z in sorted(groups.items()):
        require(len(z)==2 and {c['side']for c in z}=={'base','altered'},'base/altered literal pair');a,b=sorted(z,key=lambda c:c['side'],reverse=True);require(a['side']=='base','pair order')
        raw=a['raw'].encode();altered=b['raw'].encode();l,r=a['changed_span'];old=a['old'].encode();new=a['replacement'].encode()
        require(raw[l:r]==old and new!=old and raw[:l]+new+raw[r:]==altered and all(a[k]==b[k]for k in ('category','changed_span','old','replacement','source_family','ref_group')),'only exact observed span replaced')
        matches=[f for f in witness[a['key']]['fields']if f['span']==[l,r]and f['kind']==a['category']];require(len(matches)==1,'changed span is one actual participant ref/mass')
        m=matches[0];bm=[f for f in witness[b['key']]['fields']if f['participant']==m['participant']and f['kind']==m['kind']];require(len(bm)==1 and bm[0]['literal']==b['replacement']and bm[0]['span']==[l,l+len(new)],'altered exact corresponding participant witness')
        require(all(a['literal']==b['literal']for a,b in zip(witness[a['key']]['fields'],witness[b['key']]['fields'])if (a['participant'],a['kind'])!=(m['participant'],m['kind'])),'other three observed fields unchanged')
        P[pair]=dict(base=a['key'],altered=b['key'],kind=a['category'],participant=m['participant'],group=a['ref_group'],span=[l,r],old=a['old'],new=a['replacement'])
    return witness,P

def selection(case,w,r,arm):
    ids=case['prompt_ids'];stock=r['stock_ids'];S=[i for i,t in enumerate(ids)if t in set(stock)];require([ids[i]for i in S]==stock,'exact ordered stock source positions')
    protected=w['protected'];missing=[i for i in protected if i not in S];candidates=set(range(len(ids)))-set(S)-set(protected);sham=[]
    for i in missing:
        if not candidates:break
        j=min(candidates,key=lambda j:(abs(j-i),j));sham.append(j);candidates.remove(j)
    qualified=bool(missing)and len(sham)==len(missing);extra=[]if not qualified or arm=='stock'else missing if arm=='preserve'else sham;sites=sorted(set(S)|set(extra));actual=[ids[i]for i in sites]
    ref=dict(status='qualified'if qualified else'no_missing_or_matched_source_budget',mode=arm,source_sha=case['raw_sha'],stock_sites=S,protected_sites=protected,missing=missing,matched_sham_sites=sham,added_sites=extra,actual_sites=sites,stock_ids=stock,actual_ids=actual,stock_count=len(S),actual_count=len(sites))
    require(all(r[k]==v for k,v in ref.items()),'independent exact selection/cardinality/positions replay')
    return ref

def event_hashes(e,keys):
    out={}
    for k in keys:
        v=e.get(k)
        if isinstance(v,dict)and'b64'in v:arr(v);out[k]=v['sha256']
        else:out[k]=v
    return out

def audit_panel(case,w,r,start,line_no,line_sha):
    arm=r['arm'];require(r['owner_after']==start['owner']and r['W_after']==start['W'],'same exact pristine owner/W')
    # Original parity signature includes all observed records, but no correctness is read for analysis.
    signature=sha(json.dumps(dict(actual=r['actual'],ranks=r['ranks'],receipts=r['receipts'],events=r['events']),sort_keys=True,separators=(',',':'),allow_nan=False).encode())
    require(signature==r['parity_sha'],'actual native parity signature replay')
    ev=r['events'];raw=next((x for x in ev if x['stage']=='raw_query'),None);require(raw is not None and raw['prompt']==case['raw'],'actual query source')
    rawv=arr(raw['vector'],64);cleanup=[x for x in ev if x['stage']=='ca3_cleanup'];cleans=[]
    for x in cleanup:cleans.append((arr(x['q'],64),arr(x['sdr']),x))
    require(cleans,'actual CA3 cleanup evidence')
    selected=next((x for x in ev if x['stage']=='selected_query'),None);require(selected is not None,'actual selected native q')
    sv=arr(selected['q'],64);prep=next((x for x in ev if x['stage']=='preparation'),None)
    dec=next((x for x in ev if x['stage']=='decoder_component'and x['pos']==0),None);read=arr(dec['read'])if dec else None
    physical=[]
    for x in ev:
        if x['stage']=='physical':
            physical.append(dict(tick=x['tick'],position=x['position'],prep=x['prep'],**event_hashes(x,('input','mesh','router','spikes','active','winner','weights','before','final'))))
    require([e['tick']for e in physical]==list(range(start['tick']+1,start['tick']+1+r['actual']['physical_ticks'])),'actual physical tick capture exact')
    ranks=r['ranks'];score=[]
    for x in ranks:
        bb=base64.b64decode(x['score_f32_b64'],validate=True);a=np.frombuffer(bb,dtype='<f4')
        require(x['full_vocabulary_count']==50257 and a.shape==(50257,)and np.isfinite(a).all()and sha(bb)==x['score_f32_sha256'],'actual full-vocabulary score bytes')
        score.append((a,dict(position=x['position'],eventful=x['eventful'],score_sha=x['score_f32_sha256'],feature_sha=x['feature_sha256'],winner=x['winner'])))
    first=next(((a,x)for a,x in score if x['position']==0),None)
    # Source geometry scope; no claim based solely on wrapper intention.
    geometry=r['geometry'];points=[];inner=[];sdr=[]
    if arm!='stock_bare':
        begins=[x for x in geometry if x['stage']=='source_begin'];require(len(begins)==1,'one actual source begin')
        b=begins[0];require(b['source_sha']==case['raw_sha']and b['raw']==case['raw']and b['ids']==case['prompt_ids']and b['spans']==w['spans']and b['protected']==w['protected']and b['mode']==arm,'exact literal source and protected positions')
        for gi,g in enumerate(geometry):
            if g['stage']=='typed_filter':points.append((gi,g['point'],selection(case,w,g,arm)))
            elif g['stage']=='actual_native_stimulus':inner.append((gi,g,inner_q(g)))
            elif g['stage']=='actual_native_sdr':sdr.append((gi,g))
        require(len(inner)==len(sdr)==len(cleans),'all actual native stimulus/SDR linked to cleanup')
        calls=[];pointvec=defaultdict(list);pointinfo=defaultdict(list)
        for i,((gi,st,v),(si,sd),(q,q_sdr,x))in enumerate(zip(inner,sdr,cleans)):
            require(gi<si and st['vector_sha']==x['q']['sha256']and np.array_equal(v,q) and sd['sdr_sha']==x['sdr']['sha256']and st['delivered_ids']==sd['delivered_ids'],'actual inner q/SDR/cleanup bytes and delivered IDs')
            prev=inner[i-1][0]if i else -1
            related=[(pos,pt,z)for pos,pt,z in points if prev<pos<si]
            # Filter point governing full source stimulus: primary before stimulus, fallback_stimulus before stimulus; fallback_sdr between stimulus/SDR.
            pp=[(pos,pt,z)for pos,pt,z in related if pos<gi and pt in ('primary_clause','fallback_stimulus') and z['actual_ids']==st['delivered_ids']]
            rec=pp[-1]if pp else None;label='other_subclause'
            if rec:
                _,pt,z=rec;label='primary'if pt=='primary_clause'else'fallback'
                require(z['actual_ids']==st['delivered_ids'],'actual filter output delivered to stimulus')
                if label=='fallback':
                    fb=[(pos,t,u)for pos,t,u in related if gi<pos<si and t=='fallback_sdr']
                    require(len(fb)==1 and fb[0][2]['actual_ids']==sd['delivered_ids'] and fb[0][2]['actual_sites']==z['actual_sites'],'actual fallback q/SDR same source positions')
                pinfo=dict(point=label,selection=z,cleanup_index=i,actual_delivered_ids=st['delivered_ids'],q_sha=x['q']['sha256'],sdr_sha=x['sdr']['sha256'],all_protected=all(k in z['actual_sites']for k in w['protected']),q=x['q'])
                pointinfo[label].append(pinfo);pointvec[label].append(q)
            calls.append(dict(cleanup_index=i,label=label,geometry_stimulus_index=gi,geometry_sdr_index=si,input_ids=st['input_ids'],delivered_ids=st['delivered_ids'],q_sha=x['q']['sha256'],sdr_sha=x['sdr']['sha256'],top_index=x.get('top_index'),no_match=x.get('no_match')))
        require(pointinfo['primary'],'actual full-source primary cleanup provenance')
        # Fallback if observed: all explicit fallback records must map to actual cleanup.
        require(sum(pt=='fallback_stimulus'for _,pt,_ in points)==len(pointinfo.get('fallback',[]))==sum(pt=='fallback_sdr'for _,pt,_ in points),'every fallback record linked to actual cleanup')
    else:
        require(not geometry,'scope-free stock parity');calls=[];pointvec={};pointinfo={}
    compact=dict(key=case['key'],arm=arm,pair=case['pair'],category=case['category'],line=line_no,line_sha=line_sha,owner=r['owner_after'],W=r['W_after'],parity_sha=signature,source_sha=case['raw_sha'],raw_query=raw['vector'],selected_q=selected['q'],prep_q=prep['q']if prep else None,filter_points=[dict(index=i,point=p,**q)for i,p,q in points],actual_cleanup_calls=calls,physical=physical,first_read=dec['read']if dec else None,first_read_tick=dec['tick']if dec else None,scores=[d for _,d in score],actual=dict(physical_ticks=r['actual']['physical_ticks'],decision_count=r['actual']['decision_count'],eventless_decisions=r['actual']['eventless_decisions'],decision_ids=r['actual']['decision_ids'],finish_reason=r['actual']['finish_reason']),point_evidence=dict(pointinfo))
    vec={'raw_query':rawv,'selected_q':sv,'prep_q':arr(prep['q'],64)if prep else None,'first_read':read,'first_score':first[0]if first else None,'primary':pointvec.get('primary',[None])[0],'fallback':pointvec.get('fallback',[None])[0]}
    return compact,vec

def compare_panels(a,b):
    ca,va=a;cb,vb=b
    m={k:distance(va[k],vb[k])for k in va};m['same_physical_ticks']=ca['actual']['physical_ticks']==cb['actual']['physical_ticks'];m['same_observed_decisions']=ca['actual']['decision_ids']==cb['actual']['decision_ids'];m['same_physical']=ca['physical']==cb['physical'];m['eventful_first']=[bool(c['scores']and c['scores'][0]['eventful'])for c in (ca,cb)];m['first_winner_same']=bool(ca['scores']and cb['scores']and ca['scores'][0]['winner']==cb['scores'][0]['winner'])
    return m

def main():
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--vocab',type=Path,required=True);p.add_argument('--merges',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    pieces=load_vocab(a.vocab,a.merges);H=hashlib.sha256();panels={};terminals=[]
    with a.archive.open('rb')as f:
        line=f.readline();H.update(line);start=json.loads(line);require(start['stage']=='start'and start['seed']==3527 and start['teacher_targets']==0 and tuple(start['arms'])==ARMS,'frozen G8 source-only arm design')
        cases={c['key']:c for c in start['cases']};w,pairs=validate_inventory(start['cases'],pieces)
        for n,line in enumerate(f,2):
            H.update(line)
            if b'"stage":"panel"'in line:
                r=json.loads(line);pkey=(r['arm'],r['key']);require(pkey not in panels and r['key']in cases,'unique actual arm/source');panels[pkey]=audit_panel(cases[r['key']],w[r['key']],r,start,n,sha(line))
            else:
                r=json.loads(line)
                if r['stage']in ('arm_terminal','terminal'):terminals.append(r)
    require(len(panels)==98 and all((arm,k)in panels for arm in ARMS for k in cases),'complete 96 actual source-arm observations +2 bare parity')
    require(all(any(t['stage']=='arm_terminal'and t['arm']==arm and t['owner']==start['owner']and t['W']==start['W']and t['tick']==start['tick']for t in terminals)for arm in ('stock_bare',*ARMS))and any(t['stage']=='terminal'and t['status']=='COMPLETE'and t['train_ticks']==0 and t['owner']==start['owner']and t['W']==start['W']for t in terminals),'actual complete terminal/no train/exact restore')
    bare=[k for arm,k in panels if arm=='stock_bare'];require(len(bare)==2 and all(panels['stock_bare',k][0]['parity_sha']==panels['stock',k][0]['parity_sha']for k in bare),'2/2 independent stock-bare parity')
    matched=[]
    for k in cases:
        for pt in ('primary','fallback'):
            u=panels['preserve',k][0]['point_evidence'].get(pt,[]);v=panels['sham',k][0]['point_evidence'].get(pt,[]);stock=panels['stock',k][0]['point_evidence'].get(pt,[])
            if not u and not v:continue
            require(len(u)==len(v)or pt=='fallback','matched primary coverage')
            for x,y in zip(u,v):
                z=x['selection'];s=y['selection'];require(z['actual_count']==s['actual_count']and z['stock_sites']==s['stock_sites']and z['protected_sites']==s['protected_sites'],'preserve/sham identical per-source cardinality and stock sites')
                matched.append(dict(key=k,point=pt,preserve_count=z['actual_count'],sham_count=s['actual_count'],stock_count=z['stock_count'],missing=len(z['missing']),preserve_all_protected=x['all_protected'],sham_all_protected=y['all_protected'],stock_point_present=bool(stock)))
    pair_out=[]
    for pair,z in sorted(pairs.items()):
        for arm in ARMS:
            a0=panels[arm,z['base']];b0=panels[arm,z['altered']];pair_out.append(dict(pair=pair,kind=z['kind'],arm=arm,metric=compare_panels(a0,b0)))
    arm_out=[]
    for k in cases:
        for arm in ('preserve','sham'):arm_out.append(dict(key=k,reference='stock',arm=arm,metric=compare_panels(panels['stock',k],panels[arm,k])))
        arm_out.append(dict(key=k,reference='sham',arm='preserve',metric=compare_panels(panels['sham',k],panels['preserve',k])))
    aggregate={}
    for kind in ('ref','mass'):
        aggregate[kind]={}
        for arm in ARMS:
            pp=[r['metric']for r in pair_out if r['kind']==kind and r['arm']==arm];res={}
            for point in ('raw_query','primary','fallback','selected_q','prep_q','first_read','first_score'):
                v=[r[point]for r in pp if r[point]is not None];n=[x['unit_l2']for x in v if x['unit_l2']is not None];res[point]=dict(n=len(v),exact=sum(x['exact']for x in v),distinct=sum(not x['exact']for x in v),median_unit_delta=float(np.median(n))if n else None,min_unit_delta=min(n)if n else None,max_unit_delta=max(n)if n else None,merge_above_985=sum(x['cos'] is not None and x['cos']>=TH for x in v)if point in ('raw_query','primary','fallback','selected_q','prep_q')else None)
            res['pair_same_physical_ticks']=sum(x['same_physical_ticks']for x in pp);res['pair_same_observed_decisions']=sum(x['same_observed_decisions']for x in pp);res['pair_same_physical']=sum(x['same_physical']for x in pp);res['pair_first_winner_same']=sum(x['first_winner_same']for x in pp);res['pair_both_eventful_first']=sum(all(x['eventful_first'])for x in pp)
            aggregate[kind][arm]=res
    arm_totals={}
    for arm in ('stock_bare',*ARMS):
        vv=[v[0]for k,v in panels.items()if k[0]==arm];arm_totals[arm]=dict(n=len(vv),physical_ticks=sum(v['actual']['physical_ticks']for v in vv),decision_count=sum(v['actual']['decision_count']for v in vv),eventful_first=sum(bool(v['scores']and v['scores'][0]['eventful'])for v in vv),full_score_arrays=sum(len(v['scores'])for v in vv),primary_cleanup_count=sum(len(v['point_evidence'].get('primary',[]))for v in vv),fallback_cleanup_count=sum(len(v['point_evidence'].get('fallback',[]))for v in vv))
    out=dict(archive_name=a.archive.name,archive_sha=H.hexdigest(),vocab_sha=VOCAB_SHA,merges_sha=MERGES_SHA,seed=start['seed'],source_pairs=pairs,source_witness=w,owner=start['owner'],W=start['W'],terminals=terminals,stock_bare_parity=2,arm_totals=arm_totals,matched_site_cardinality=matched,pairs=pair_out,same_source_arm=arm_out,aggregate=aggregate,claim_boundary='acute source survival only; no accuracy, learning, EOS, or independent semantic inference')
    gzip_lines(a.out/'compact_receipts.jsonl.gz',[x[0]for x in panels.values()]);(a.out/'report.json').write_text(to_json(out)+'\n');print('98 panels, 16 pairs, matched cardinality',len(matched),'full scores',sum(v['full_score_arrays']for v in arm_totals.values()),flush=True)
if __name__=='__main__':main()
