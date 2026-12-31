"""Wave9 exact authorized G11 observed source cue standalone codec discriminator."""
import argparse,collections,hashlib,itertools,json,math,resource,statistics,time
from dataclasses import replace
from pathlib import Path
import torch
from source_codec import require,sha,raw,same,source_packet,witness,check_source,angle,cos,encode,compare,counterfactual,ANGLES,ROLE
PIN='4cb1e33ed41aadd8de60d481f996e5f0b992cfddc28feb974877a9bddfdbad98';SIZE=66838372
ARMS=('key_only','source_cue','common_cue_sham');TAGS=('pre','post')

def inventory(path):
    require(path.stat().st_size==SIZE,'exact authorized G11 byte size');h=hashlib.sha256();cases=None;terminal=None;rows={};prepared={}
    with path.open('rb')as f:
        for l in f:
            require(len(l)<=8000000,'bounded exact prior receipt line');h.update(l);d=json.loads(l)
            if d['stage']=='start':
                require(d['seed']==4013 and d['angle']==.35,'fixed exact G11 source panel');cases={c['key']:{k:c[k]for k in ('key','prompt','prompt_ids','split') }for c in d['cases']}
            elif d['stage']=='terminal':terminal=d
            elif d['stage']=='panel'and d.get('arm')in ARMS and d.get('tag')in TAGS:
                require(cases is not None,'actual source declaration first');k=(d['arm'],d['tag'],d['key']);require(k not in prepared,'unique fixed panel');orig=cases[d['key']];g=d['geometry'];bs=[z for z in g if z['stage']=='hmce_begin'];ts=[z for z in g if z['stage']=='source_transport'];ps=[z for z in g if z['stage']=='prepared_native_cue'];require(len(bs)==len(ps)==1 and len(ts)==(2 if d['tag']=='pre'else 1),'complete exact source transport/preparation inventory');b=bs[0];require(b['source']==d['key']and b['prompt_ids']==orig['prompt_ids']and d['split']==orig['split']==b['split'],'actual input source case join');w=witness(d['key'],orig['prompt'],orig['prompt_ids'],b['raw_sha'],b['source_witness']);require(w.role==ROLE,'observed source role, no unknown in measured cohort')
                for i,z in enumerate(ts):
                    require(z['source']==d['key']and z['mode']==d['arm'],'actual same-source transport receipt');x=source_packet(z['input']);y=source_packet(z['delivered'])
                    if d['arm']=='key_only':require(z['status']=='stock_or_key_only'and z['angle']==0 and same(x,y),'observed key-only exact identity')
                    else:require(z['status']=='transported'and abs(float(z['angle'])-.35)<2e-6 and abs(angle(x,y)-.35)<2e-6 and abs(float(x.double().norm()-y.double().norm()))<2e-6*max(1.,float(x.double().norm()))and abs(float(x.double().norm())-float(z['norm_before']))<2e-6 and abs(float(y.double().norm())-float(z['norm_after']))<2e-6,'observed native source/common cue matched angle/norm')
                    rows[(*k,i)]=dict(arm=k[0],tag=k[1],key=k[2],occurrence=i,split=d['split'],witness=w,input=x,delivered=y)
                q=source_packet(ps[0]['actual']);sq=[z for z in d['events']if z['stage']=='selected_query'];require(len(sq)==1 and ps[0]['source']==d['key']and same(source_packet(sq[0]['q']),q),'actual final prepared cue/selected query bytes');prepared[k]=dict(arm=k[0],tag=k[1],key=k[2],occurrence='prepared',split=d['split'],witness=w,prepared=q,selected_row=ps[0]['selected_row'])
    require(h.hexdigest()==PIN and terminal is not None and terminal['status']=='COMPLETE'and terminal['release_permitted']is False,'exact completed prior source pin, no release');require(len(prepared)==48 and len(rows)==72,'fixed full 3-arm 2-tag 8-case inventory')
    for arm in ARMS:
        for tag in TAGS:
            require(sum(k[:2]==(arm,tag)for k in prepared)==8,'exact eight cases per arm/tag')
    return rows,prepared

def stat_group(entries):
    # Query geometry only: evaluation source group from the actual original input witness.
    require(len(entries)==8 and sum(z['split']=='train'for z in entries)==sum(z['split']=='heldout'for z in entries)==4 and len({z['group']for z in entries})==4,'fixed source group gallery balance')
    out={};bt=[];wt=[]
    for a,b in itertools.combinations(entries,2):
        same_group=a['group']==b['group'];(wt if same_group else bt).append((a,b))
    for name,pairs in [('between',bt),('within',wt)]:
        pre=[angle(a['vec'],b['vec'])for a,b in pairs];post=[angle(a['codec'].token,b['codec'].token)for a,b in pairs]
        out[name]=dict(n=len(pairs),raw_equal=sum(a['codec'].input_sha==b['codec'].input_sha for a,b in pairs),raster_equal=sum(a['codec'].raster_sha==b['codec'].raster_sha for a,b in pairs),token_equal=sum(a['codec'].token_sha==b['codec'].token_sha for a,b in pairs),distinct_raw_to_same_raster=sum(a['codec'].input_sha!=b['codec'].input_sha and a['codec'].raster_sha==b['codec'].raster_sha for a,b in pairs),pre_angle_mean=statistics.mean(pre),post_angle_mean=statistics.mean(post),pre_angle_min=min(pre),post_angle_min=min(post))
    gallery=[z for z in entries if z['split']=='train'];query=[z for z in entries if z['split']=='heldout'];g=[]
    for space in ('raw','token'):
        def vec(z):return z['vec']if space=='raw'else z['codec'].token
        correct=ties=0;margins=[]
        for x in query:
            scores=[cos(vec(x),vec(y))for y in gallery];best=max(scores);w=[i for i,s in enumerate(scores)if abs(s-best)<=1e-12];ties+=len(w)>1;correct+=len(w)==1 and gallery[w[0]]['group']==x['group'];margins.append(max(s for s,y in zip(scores,gallery)if y['group']==x['group'])-max(s for s,y in zip(scores,gallery)if y['group']!=x['group']))
        out['gallery_'+space]=dict(n=4,correct=correct,ties=ties,margin_min=min(margins),margin_mean=statistics.mean(margins))
    return out

def entry(z,x,co):return dict(key=z['key'],split=z['split'],group=z['witness'].group,vec=x,codec=co)
def info(z):return {k:z[k]for k in ('arm','tag','key','occurrence','split')}|dict(group=z['witness'].group,role=z['witness'].role)
def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);check_source(a.repo);start=time.perf_counter();rows,prepared=inventory(a.raw);complete={};obs=[];groups=collections.defaultdict(list);prep=[]
    for k,z in rows.items():
        x,y=z['input'],z['delivered'];cx=encode(x);cy=encode(y);complete[k]=(cx,cy);obs.append(info(z)|compare(x,y,cx,cy)|dict(input_sha=cx.input_sha,delivered_sha=cy.input_sha,input_raster_sha=cx.raster_sha,delivered_raster_sha=cy.raster_sha,input_token_sha=cx.token_sha,delivered_token_sha=cy.token_sha));groups[(z['arm'],z['tag'],z['occurrence'],'input')].append(entry(z,x,cx));groups[(z['arm'],z['tag'],z['occurrence'],'delivered')].append(entry(z,y,cy))
    for k,z in prepared.items():
        q=z['prepared'];cq=encode(q);groups[(z['arm'],z['tag'],'prepared','prepared')].append(entry(z,q,cq));prep.append(info(z)|dict(observed_selected_row=z['selected_row'],input_sha=cq.input_sha,raster_sha=cq.raster_sha,token_sha=cq.token_sha))
    group_rows=[dict(arm=k[0],tag=k[1],occurrence=k[2],stage=k[3],**stat_group(v))for k,v in groups.items()]
    matched=[];counter=[];unknown=[]
    for k,z in rows.items():
        if z['arm']!='source_cue':continue
        x,y=z['input'],z['delivered'];cx,cy=complete[k];sham_key=('common_cue_sham',*k[1:]);s=rows[sham_key];sx,sy=s['input'],s['delivered'];csx,csy=complete[sham_key];samebase=same(x,sx);matched.append(info(z)|dict(same_exact_base=samebase,source_to_sham_delivered=compare(y,sy,cy,csy)if samebase else None,observed_base_difference=compare(x,sx,cx,csx)))
        for theta in ANGLES:
            u,st=counterfactual(x,y,z['witness'],z['key'],theta);v,ss=counterfactual(x,y,z['witness'],z['key'],theta,True);cu,cv=encode(u),encode(v);counter.append(info(z)|dict(theta=theta,source_status=st,sham_status=ss,base_source=compare(x,u,cx,cu),base_sham=compare(x,v,cx,cv),source_sham=compare(u,v,cu,cv),actual_archived_delivery_vs_counterfactual=compare(y,u,cy,cu)if theta==.35 else None))
        for reason,w in [('missing',None),('unknown_role',replace(z['witness'],role='unknown')),('foreign_source',replace(z['witness'],key='foreign'))]:
            v,st=counterfactual(x,y,w,z['key'],.35);cv=encode(v);d=compare(x,v,cx,cv);require(v is x and d['raw_equal']and d['raster_equal']and d['token_equal'],'unknown/foreign exact base fallback');unknown.append(info(z)|dict(reason=reason,status=st,**d))
    a.out.write_text(json.dumps(dict(source_sha=PIN,source_bytes=SIZE,source_codec_sha='9ff09f502e555c5cd8117fccaa45fda9d3a9b8becf254ef27e26d339766b478d',observed_transport=obs,observed_prepared=prep,groups=group_rows,matched_archived=matched,counterfactual=counter,unknown_controls=unknown,wall_s=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_claim=False,execution_permitted=False),indent=2,allow_nan=False))
if __name__=='__main__':main()
