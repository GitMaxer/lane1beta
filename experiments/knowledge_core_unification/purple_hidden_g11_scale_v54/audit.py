"""Offline role×orientation checkerboard and width diagnostic; no native execution."""
import argparse, base64, gzip, hashlib, json, math, statistics, struct, subprocess, sys
from pathlib import Path
C=(1,-1,-1,1)
ARMS=('stock','key_only','source_cue','common_cue_sham')
STRATA=('train','pair_only','grammar_only','both')
DATA={
 '4051-256':('wave10-hidden-g11-4051','3ac5671ef5048b765526cddf328e6d25ec20b204c07383d2e0552af54afbe8f0'),
 '4057-256':('wave10-hidden-g11-replication-4057','c1008f8788cd5ccac2d89f729309329dd374412837cbb1e5e31eb1f9fd4af89b'),
 '4057-512':('wave10-hidden-g11-scale-4057-4x512','ed84948327ddd503b1a27f33a8c254bfa216de2d4e42467283e6ee01d2029574')}
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(x):return hashlib.sha256(x).hexdigest()
def one(xs,msg):
    need(len(xs)==1,msg);return xs[0]
def norm(v):return math.sqrt(math.fsum(x*x for x in v))
def dec(r):
    if r is None:return None
    b=base64.b64decode(r['b64'],validate=True)
    need(r['dtype']=='float32' and len(b)%4==0 and sha(b)==r['sha256'],'exact vector bytes')
    v=struct.unpack('<'+'f'*(len(b)//4),b);need(all(map(math.isfinite,v)),'finite vector')
    return v
def geometry(v):
    if any(x is None for x in v):return None
    n=len(v[0]);need(n and all(len(x)==n for x in v),'common seam dimension')
    d=[math.fsum(c*x[i] for c,x in zip(C,v))for i in range(n)]
    dn=norm(d);den=math.sqrt(math.fsum(norm(x)**2 for x in v))
    return {'dimension':n,'delta':dn,'relative':dn/den if den else None,'exact_annihilator':dn==0,'distinct_pairs':sum(v[i]!=v[j]for i in range(4)for j in range(i))}
def score(r):
    b=base64.b64decode(r['score_f32_b64'],validate=True)
    need(len(b)==50257*4 and sha(b)==r['score_f32_sha256'],'score bytes')
    s=struct.unpack('<50257f',b);need(all(map(math.isfinite,s)),'finite scores')
    need(r['eventful'] and max(range(len(s)),key=s.__getitem__)==r['winner'],'actual winner')
    return s
def hash_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def audit(root, label):
    folder,rawsha=DATA[label];d=root/folder
    manifest=one(list(d.glob('RAW-PARTS*.sha256')),'one part manifest')
    parts=[]
    for j,line in enumerate(manifest.read_text().splitlines()):
        h,name=line.split();p=d/name
        need(p.parent==d and name.endswith(f'.part-{j:02d}') and hash_file(p)==h,'ordered compressed SHA')
        parts.append(p)
    proc=subprocess.Popen(['cat',*map(str,parts)],stdout=subprocess.PIPE)
    h=hashlib.sha256();n=0;pan={};start=None;end=None
    with gzip.GzipFile(fileobj=proc.stdout) as f:
        for l in f:
            n+=1;h.update(l);r=json.loads(l)
            if n==1:start=r;cases={c['key']:c for c in r['cases']};wit={w['source']:w for w in r['source_witnesses']};need(len(cases)==len(wit)==34 and tuple(r['arms'])==ARMS,'source inventory')
            if r['stage']=='terminal':end=r
            if r['stage']!='panel' or r['tag'] not in ('pre','post') or r['key'].startswith('unknown'):continue
            k=r['key'];c=cases[k];z=one([z for z in r['ranks']if z['position']==0],'first score')
            target=c['response_ids'][0]
            need(z['target']==target and r['expected']==[target,50256],'teacher-independent eval target join')
            sv=score(z);a=r['actual'];exact=a['decision_ids']==r['expected']and a['learned_eos']and a['eventless_decisions']==0
            need(bool(exact)==r['exact'],'native exact/EOS receipt')
            group=(r['arm'],r['tag'],k);need(group not in pan,'duplicate source panel')
            rows=[v for v in r['geometry']if v['stage']=='hmce_begin'];source=one(rows,'literal source witness')
            need(source['raw_sha']==sha(c['prompt'].encode())==wit[k]['source_witness']['raw_sha'] and source['prompt_ids']==c['prompt_ids']==wit[k]['prompt_ids'],'literal source/hash/BPE')
            p={'source_sha':source['raw_sha'],'owner':(r['owner_after'],r['W_after'],r['sidecar_after']),'target':target,'winner':z['winner'],'exact':bool(exact),'eos':a['learned_eos'],'first_eventful':z['eventful'],'scores_sha':z['score_f32_sha256'],'target_eos':sv[target]-sv[50256],'target_global_margin':sv[target]-max(v for i,v in enumerate(sv)if i!=target),'badge_scores':{str(i):sv[i]for i in {v['response_ids'][0]for v in cases.values()if v['response'] is not None}}}
            if r['tag']=='post':
                events=r['events'];ca=[e for e in events if e['stage']=='ca3_cleanup'];selected=[e for e in r['geometry']if e['stage']=='selected_provenance'and e['actual_selected'] is not None and e['actual_selected']>=0]
                chosen=ca[-1]
                for e in selected:
                    hits=[v for v in ca if v['top_index']==e['actual_selected'] and v['pole']['sha256']==e['pole_sha']]
                    need(bool(hits),'actual CA3 selected-row join');chosen=hits[-1]
                q=next(e for e in events if e['stage']=='raw_query')
                rd=one([e for e in events if e['stage']=='decoder_component' and e['pos']==0],'actual first read')
                need(rd['prefix']==z['prefix']==[],'first native read and score prefix')
                f0=[e for e in events if e['stage']=='physical'and e['position']==0 and not e['prep']][-1]
                tensors={'query':q['vector'],'ca3_q':chosen['q'],'pole':chosen['pole'],'presented':rd['presented'],'physical_input':f0['input'],'mesh':f0['mesh'],'read':rd['read']}
                p['vectors']={name:dec(v)for name,v in tensors.items()};p['sha']={name:v['sha256']for name,v in tensors.items()}
            pan[group]=p
    proc.stdout.close();need(proc.wait()==0 and h.hexdigest()==rawsha and n==5005,'complete pinned raw stream')
    need(end and end['status']=='COMPLETE' and end['same_owner'],'native owner completion')
    need(len(pan)==4*2*32,'all known pre/post panels')
    out={'run':label,'raw_sha':rawsha,'rectangles':[],'cells':{}}
    for arm in ARMS:
        need(len({p['owner']for (a,t,k),p in pan.items()if a==arm and t=='post'})==1,'one post snapshot')
        for s in STRATA:
            for g in (0,1):
                keys=[f'{s}-{g}-{i}-{role}'for i in (0,1)for role in ('sender','recipient')]
                rr=[pan[arm,'post',k]for k in keys];pre=[pan[arm,'pre',k]for k in keys]
                need(len({r['source_sha']for r in rr})==4,'unique literal cells')
                # Source witness itself certifies swapping participants and chosen role.
                refs=[wit[k]['source_witness']['key'][2] for k in keys]
                need(refs[0]==refs[3] and refs[1]==refs[2] and refs[0]!=refs[1],'crossed orientation×role reference')
                ts=[r['target']for r in rr];need(ts[0]==ts[3] and ts[1]==ts[2] and ts[0]!=ts[1],'same rivals checkerboard')
                rivals=ts[:2];m=[r['badge_scores'][str(rivals[0])]-r['badge_scores'][str(rivals[1])]for r in rr]
                signed=[a*b for a,b in zip(C,m)]
                geom={name:geometry([r['vectors'][name]for r in rr])for name in rr[0]['vectors']}
                out['rectangles'].append(dict(arm=arm,stratum=s,group=g,geometry=geom,all_rival_positive=all(m>0 for m in signed),all_native_exact=all(r['exact']for r in rr),signed_sum=math.fsum(signed),min_signed=min(signed),signed_margins=signed,correct_cells=sum(r['exact']for r in rr),all_pre_wrong=not any(r['exact']for r in pre)))
                for k,r,old,sm in zip(keys,rr,pre,signed):
                    out['cells'][arm+'/'+k]={a:b for a,b in r.items()if a not in ('vectors','owner','badge_scores')};out['cells'][arm+'/'+k].update(signed_rival_margin=sm,pre_exact=old['exact'],stratum=s)
    return out
def compare(s,l):
    need(s['run']=='4057-256'and l['run']=='4057-512','same-seed only');out={}
    for arm in ARMS:
        pairs=[(k,s['cells'][k],l['cells'][k])for k in s['cells']if k.startswith(arm+'/')]
        need(all(a['source_sha']==b['source_sha'] and a['target']==b['target']for k,a,b in pairs),'same cohort source/target')
        rows=[]
        for k,a,b in pairs:
            rows.append(dict(key=k,small_exact=a['exact'],large_exact=b['exact'],small_winner=a['winner'],large_winner=b['winner'],small_rival=a['signed_rival_margin'],large_rival=b['signed_rival_margin'],small_global=a['target_global_margin'],large_global=b['target_global_margin'],seam_equal={q:a['sha'][q]==b['sha'][q]for q in a['sha']}))
        out[arm]={'same_width_pairs':32,'same_seam_counts':{q:sum(r['seam_equal'][q]for r in rows)for q in rows[0]['seam_equal']},'gain':sum(not r['small_exact']and r['large_exact']for r in rows),'loss':sum(r['small_exact']and not r['large_exact']for r in rows),'rows':rows}
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    o=[audit(a.archive,k)for k in DATA];a.out.write_text(json.dumps({'runs':o,'same4057':compare(o[1],o[2])},indent=2,allow_nan=False)+'\n')
