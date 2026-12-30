#!/usr/bin/env python3
"""Independent actual V7 native receipt audit. Pure NumPy, no native owner."""
from __future__ import annotations
import argparse,base64,collections,gzip,hashlib,importlib.util,json,math,statistics,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
P4=ROOT/'blue_hmce_performance/P4/audit_p4.py';P4_PIN='b81ba5e2b0cbc8c40a007d0c624d341a7cbc65e9d470143415a182b1f5e40e2c'
RUN=ROOT/'blue_hmce_v7_native/run_v7_native.py';RUN_PIN='b865f879405208e7bde0688effecf66fe7ee9cb93307af529c80d2e10a33d9f0'
PINS=json.loads((RUN.parent/'SOURCE_PINS.json').read_text())
ARMS=(('stock','stock',None),('keyed','keyed',None),('global','stock','adaptive'),('combined','keyed','adaptive'),('combined_sham','keyed','sham'),('route_sham','route_sham',None));ARM_MAP={a:(m,t)for a,m,t in ARMS};EOS=50256
CATS={'train':48,'known_relation_paraphrase':8,'new_fact_composition':8,'new_ordered_role_pair':8,'new_verified_attribute_kind':4,'unknown_ref_geometry':4}
def req(c,m):
    if not c:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
req(sha(P4.read_bytes())==P4_PIN and sha(RUN.read_bytes())==RUN_PIN,'pinned independent helper and native runner')
req(all(sha((ROOT/k).read_bytes())==v for k,v in PINS.items()),'frozen V7 source pins')
sys.path[:0]=[str(ROOT/'blue_hmce_native'),str(ROOT/'blue_hmce_engineering')]
spec=importlib.util.spec_from_file_location('p4_exact_frame',P4);p4=importlib.util.module_from_spec(spec);spec.loader.exec_module(p4)
import compact_v7 as v7
import crossed_v7 as cross
arr=p4.arr;vec=p4.vec;cos=p4.cos

def jround(x):return json.loads(json.dumps(x))
def flat_hash(x):return sha(np.ascontiguousarray(x,dtype='<f4').tobytes())
def noarm(x):return {k:v for k,v in x.items()if k!='arm'}
def unique(rs,k):
    d={r[k]:r for r in rs};req(len(d)==len(rs),'unique '+k);return d
def prefix_read(path,limit=None):
    size=path.stat().st_size if limit is None else limit;req(0<size<=path.stat().st_size,'exact requested source prefix within actual file');consumed=0;h=hashlib.sha256();count=0
    with path.open('rb')as f:
        while consumed<size:
            line=f.readline(size-consumed)
            if not line.endswith(b'\n'):break
            consumed+=len(line);h.update(line);count+=1
            yield json.loads(line),None
    yield None,dict(initial_size=size,complete_prefix_bytes=consumed,complete_prefix_sha256=h.hexdigest(),complete_lines=count,trailing_partial_bytes=size-consumed)
def span(s,raw):return s.text(raw)

def source_inventory(start):
    """Independent category/teacher semantics; donor parser only for exact spans."""
    req(start['seed']==3479 and tuple(tuple(x)for x in start['arms'])==ARMS and start['pins']==PINS,'frozen V7 launch')
    expected=v7.compact_inventory('kind');by=unique(list(start['cases']),'key');req(len(by)==80 and collections.Counter(x['category']for x in by.values())==CATS,'preregister exact category counts')
    req([s.source_id for s in expected]==list(by),'exact ordered source cohort')
    tr=[];metadata={};known_refs=set();train_components=set();train_pairs=set();train_rel=set();train_keys=set();train_families=set();split_refs=collections.defaultdict(set);vocab=set()
    for s in expected:
        r=by[s.source_id];raw=r['prompt'].encode();f=cross.parse(raw);req(raw==s.raw and sha(raw)==r['raw_sha']==s.digest and f is not None,'actual source bytes and exact literal grammar')
        istrain=s.split in ('fit','cal');req(r['split']==('train'if istrain else'heldout')and r['category']==s.category and r['source_split']==s.split and r['template']==f.template and r['phase']=='B','exact source category/split')
        ps=tuple((span(p.identity,raw),span(p.measurement,raw),span(p.kind,raw),span(p.texture,raw))for p in f.participants);pair=tuple(sorted(p[0]for p in ps));ctx=span(f.situation,raw);q=span(f.query_marker,raw);facet=span(f.property_marker,raw)
        req(q in ('sender','recipient')and facet=='kind','visible property task only')
        # Independent literal schema; no target in route key. Compare donor exact repr.
        rel=(ctx,('parcel_transfer',ps));key=('V7.core+query.v1',rel,q,facet);req(repr(key)==r['source_key']==repr(v7.gate_key(raw)),'source-only route key')
        p=f.participants[0 if q=='sender'else 1];ref=span(p.identity,raw);t=r['teacher'];unknown=s.category=='unknown_ref_geometry'
        if unknown:
            req(t['provenance']=='unknown_ref_geometry_only'and t['source_span']is None and r['response']is None and t['response']is None and r['response_ids']==[] and t['queried_ref']==ref and not t['requires_learned_rule']and not t['requires_independent_component'],'unknown refs have no target')
            target=None
        else:
            st=(p.kind.start,p.kind.end);target=raw[st[0]:st[1]].decode();req(t['provenance']=='exact_literal_span_transferable_query_rule'and tuple(t['source_span'])==st and target==r['response']==t['response']and t['queried_ref']==ref and t['requires_learned_rule']and not t['requires_independent_component']and t['component_receipt']is None,'exact teacher queried literal kind span, not hidden label')
            req(len(r['response_ids'])==1 and type(r['response_ids'][0])is int and 0<=r['response_ids'][0]<50257 and r['response_ids'][0]!=EOS and r['response_ids'][0]in r['prompt_ids'],'single visible native target BPE present in source')
        req(r['prompt_ids']and EOS not in r['prompt_ids'],'exact source prompt token witness')
        comps=tuple((ctx,*z)for z in ps);family=(rel,f.template);m=dict(key=s.source_id,split=r['split'],category=s.category,source_split=s.split,template=f.template,raw_sha=s.digest,route_key=repr(key),query=q,facet=facet,relation=rel,pair=pair,participants=ps,context=ctx,components=comps,family=family,
            target=target,target_id=None if unknown else r['response_ids'][0],target_ref=ref,target_span=t['source_span'],prompt_ids=r['prompt_ids'],visible_target=not unknown)
        metadata[s.source_id]=m
        if istrain:
            tr.append(s.source_id);known_refs.update(pair);train_components.update(comps);train_pairs.add(pair);train_rel.add(rel);train_keys.add(repr(key));train_families.add(family);split_refs[s.split].update(pair);vocab.update(p[2]for p in ps)
    req(len(tr)==len(train_keys)==48 and not split_refs['fit']&split_refs['cal'] and all(len(x)==4 for x in split_refs.values()),'unique train source keys; separate FIT/CAL refs')
    req(len({tuple(z['prompt_ids'])for z in metadata.values()})==80,'native BPE distinct source inventory')
    categories=collections.defaultdict(list)
    for k,m in metadata.items():
        cat=m['category'];refs=set(m['pair']);local=all(c in train_components for c in m['components']);known=refs<=known_refs;route=m['route_key']in train_keys;rel=m['relation']in train_rel;pair=m['pair']in train_pairs;newkind={p[2]for p in m['participants']}-vocab
        flags=dict(known_refs=known,known_local_facts=local,known_pair=pair,known_ordered_relation=rel,known_query_key=route,new_surface_family=m['family']not in train_families,new_kind_values=sorted(newkind),queried_value_novel=m['target']is not None and m['target']not in vocab)
        if cat=='train':req(known and local and pair and rel and route,'train membership')
        elif cat=='known_relation_paraphrase':req(known and local and pair and rel and route and flags['new_surface_family']and m['template']!=0,'known relation new template')
        elif cat=='new_fact_composition':req(known and local and pair and not rel and not route,'new composed known local facts')
        elif cat=='new_ordered_role_pair':req(known and local and not pair and not rel and not route,'novel unordered pair of known refs and facts')
        elif cat=='new_verified_attribute_kind':req(known and pair and newkind=={'stone'}and not local and not rel and not route,'new observed visible kind')
        else:req(not refs&known_refs and not route and m['target']is None,'unknown ref no acquired target')
        m['novelty']=flags;categories[cat].append(m)
    rep=[k for i,k in enumerate(tr)if i%12>=8];held=[k for k,m in metadata.items()if m['split']=='heldout'];preheld=[k for k in held if metadata[k]['category']=='known_relation_paraphrase']
    req(start['pre_inventory']==rep+preheld and start['post_inventory']==rep+held,'fixed prior 24 / post48 representative groups')
    # Fixed independent pure direction enrollment, no native owner or teacher input.
    d=v7.DirectionV7(enabled=True,seed=3479);cad=d.enroll([s for s in expected if s.split in ('fit','cal')]);req(cad['qualified']and jround(cad)==start['direction_gate'],'exact source-only qualified enrollment receipt')
    direc={s.source_id:d.direction(s.raw)for s in expected}
    for k,x in direc.items():req((x.direction is None)==(metadata[k]['category']=='unknown_ref_geometry'),'source direction unknown geometry abstention')
    # Fixed coverage-matched derangement, based solely on 48 source key order.
    order=np.random.default_rng(76349).permutation(len(tr));rot=np.roll(order,1);derange={tr[int(i)]:metadata[tr[int(j)]]['route_key']for i,j in zip(order,rot)}
    req(len(set(derange.values()))==48 and set(derange.values())==train_keys and all(derange[k]!=metadata[k]['route_key']for k in tr),'actual fixed source key derangement')
    info={cat:dict(n=len(rs),unique_route_keys=len({m['route_key']for m in rs}),known_query_key=sum(m['novelty']['known_query_key']for m in rs),visible_target=sum(m['visible_target']for m in rs),queried_value_novel=sum(m['novelty']['queried_value_novel']for m in rs),teacher_balance=dict(collections.Counter(m['target']or '<no_target>'for m in rs)))for cat,rs in categories.items()}
    return dict(metadata=metadata,train=tr,held=held,pre=start['pre_inventory'],post=start['post_inventory'],directions=direc,train_keys=train_keys,derange=derange,category_summary=info,split_refs={k:sorted(v)for k,v in split_refs.items()},train_visible_vocabulary=sorted(vocab),direction_gate=d._gate)

def side_digest(rows):return sha(json.dumps([sorted(row)for row in rows],sort_keys=True).encode())
def route_key(inv,k,gmode):
    m=inv['metadata'][k];key=m['route_key']
    if gmode!='route_sham':return key
    return inv['derange'][k]if m['split']=='train'else (key if key in inv['train_keys']else None)
def eligible(rows,key,gmode):return list(range(len(rows)))if gmode=='stock'else [i for i,row in enumerate(rows)if key is not None and key in row]

def score(rank):
    b=base64.b64decode(rank['score_f32_b64'],validate=True);req(sha(b)==rank['score_f32_sha256'],'actual full score hash');x=np.frombuffer(b,dtype='<f4');req(x.shape==(50257,)and rank['full_vocabulary_count']==50257 and np.isfinite(x).all(),'actual 50257-score inventory')
    if rank['eventful']:req(int(x.argmax())==rank['winner'],'actual native argmax')
    return x.astype(np.float64)
def exact_array(x,y,m):req(x['sha256']==y['sha256']and np.array_equal(arr(x),arr(y)),m)
def one(es,st):
    z=[x for x in es if x['stage']==st];req(len(z)==1,'one actual '+st);return z[0]
def transport_audit(begin,selected,mode,actual_q,actual_poles,events,dr):
    post=selected['post_transport'];cl=[f for f in events if f['stage']=='ca3_cleanup'];rawq=None
    if cl:rawq=arr(cl[0]['q'])
    for x in cl:arr(x['q']);arr(x['pole']);req(x['top_index']>=-1,'actual cleanup row index')
    if post is None:
        req(mode is None or dr.direction is None or len(actual_poles)!=1,'qualified one-pole source unexpected transport abstention')
        return dict(qualified=False,status='not_requested'if mode is None else 'source_abstained_or_multi_pole',base=vec(arr(actual_q)),actual=vec(arr(actual_q)),base_sha=actual_q['sha256'],actual_sha=actual_q['sha256'],cleanup_raw=vec(rawq)if rawq is not None else None,angle=0.)
    req(mode in ('adaptive','sham')and dr.direction is not None and len(actual_poles)==1,'only qualified scope one pole')
    exact_array(post['actual'],actual_q,'actual transported q native prepare');exact_array(post['actual'],actual_poles[0],'actual transported singleton native pole');req(post['native_selected_indices']==selected['indices'],'actual stock selected index receipt')
    x=arr(post['base']);y=arr(post['actual']);req(x.shape==y.shape==(64,),'actual post 64D cue');n=float(np.linalg.norm(x));nn=float(np.linalg.norm(y));z=x/n;u=y/nn;ang=math.acos(np.clip(float(z@u),-1,1));ctl=post['control']
    req(abs(nn/n-1)<2e-6 and abs(ang-.25)<2e-6 and abs(ctl['actual_angle']-ang)<1e-8 and abs(ctl['norm_before']-n)<1e-8 and abs(ctl['norm_after']-nn)<1e-8,'matched .25 native angle/norm actual receipt')
    d=dr.direction.astype(float);td=d-float(d@z)*z;ta=u-float(u@z)*z;req(np.linalg.norm(td)>1e-8 and np.linalg.norm(ta)>1e-8,'nondegenerate actual source/control tangent');dot=cos(td,ta);req(dot is not None and (dot>1-2e-6 if mode=='adaptive'else abs(dot)<2e-6),'actual canonical or source-orthogonal sham tangent')
    # Underlying cleanup pole is observed before post cue; do not pretend unmatched base is independently proven.
    base_match=any(post['base']['sha256']==x['pole']['sha256']for x in cl)
    return dict(qualified=True,status='qualified',mode=mode,base=vec(x),actual=vec(y),base_sha=post['base']['sha256'],actual_sha=post['actual']['sha256'],cleanup_raw=vec(rawq)if rawq is not None else None,angle=ang,norm_ratio=nn/n,tangent_cos=dot,base_matches_cleanup_pole=base_match)

def check_begin(r,inv):
    m=inv['metadata'][r['source']];d=inv['directions'][r['source']]
    req(r['raw_sha']==m['raw_sha']and r['split']==m['split']and r['prompt_ids']==m['prompt_ids']and r['grammar_parsed']and r['relation_key']==m['route_key'],'actual source begin BPE/route/witness')
    req(r['direction_receipt']==d.digest and r['direction_status']==d.status and tuple(r['anchor_sha'])==d.anchor_sha,'actual exact frozen V7 detached direction receipt')
    if d.direction is None:req(r['direction']is None,'unknown source no direction')
    else:req(r['direction']['sha256']==sha(d.direction_bytes)and np.array_equal(arr(r['direction']),d.direction.astype(float)),'actual direction bytes exact')
    if r['train']:req(m['split']=='train','no held source training')

def check_read(r,active,rows,inv,gmode):
    req(gmode!='stock'and r['source']==active['begin']['source'],'read in actual active keyed scope')
    k=route_key(inv,r['source'],gmode);ix=eligible(rows,k,gmode)
    req(r['eligible']==len(ix)and bool(r['fallback'])==(not ix)and r['authority']is False,'source-only actual eligible/fallback, never acquired authority')
    if ix:req(r['selected']==-1 or r['selected']in ix,'actual eligible read selected off-route')
    else:req(-1<=r['selected']<len(rows)or (not rows and r['selected']==-1),'actual unrestricted fallback row')
    return dict(eligible_rows=ix,eligible=r['eligible'],fallback=r['fallback'],selected=r['selected'],authority=r['authority'],route_key=k)
def join_reads(prep,events,gmode):
    cl=[r for r in events if r['stage']=='ca3_cleanup'];rd=prep['reads']
    if gmode=='stock':req(not rd,'stock no source gate read override')
    else:req(len(rd)==len(cl)and all(a['selected']==b['top_index']for a,b in zip(rd,cl)),'actual source-read to native cleanup index join')
    return rd

def physical_prepared(events,returned):
    phys=[p4.frame(f)for f in events if f['stage']=='physical'];req(len(phys)==2,'two actual physical training prep ticks')
    q=np.asarray(returned);nq=q/np.linalg.norm(q);inp=[arr(f['input'])for f in events if f['stage']=='physical'];e0=float(abs(inp[0]-nq).max());e1=float(abs(inp[1]-np.roll(nq,1)).max());req(e0<2e-6 and e1<2e-6,'physical train returned q/roll join')
    return dict(ticks=[f['tick']for f in phys],input_sha=[f['sha']['input']for f in phys],input_max_error=[e0,e1],spikes_by_zone=np.sum([f['spikes']for f in phys],axis=0).tolist())
def free_panel(r,prep,inv,gmode,transport):
    key=r['key'];m=inv['metadata'][key];req(r['category']==m['category']and r['split']==m['split']and not prep['begin']['train'],'actual free source category')
    req(r['geometry']==[noarm(prep['begin']),noarm(prep['selected'])],'top-level source geometry equals actual free panel receipt')
    events=r['events'];sel=one(events,'selected_query');pr=one(events,'preparation');raw=one(events,'raw_query');req(sha(raw['prompt'].encode())==m['raw_sha'],'actual free raw source join')
    req(sel['indices']==prep['selected']['indices'],'actual returned source indices');exact_array(sel['q'],pr['q'],'actual free preparation q')
    reads=join_reads(prep,events,gmode);trans=transport_audit(prep['begin'],prep['selected'],transport,sel['q'],sel['poles'],events,inv['directions'][key]);trans['raw_query']=vec(arr(raw['vector']))
    fs=[p4.frame(f)for f in events if f['stage']=='physical'];req(bool(fs),'actual free physical frames');ticks=[x['tick']for x in fs];req(ticks==list(range(ticks[0],ticks[0]+len(ticks)))and r['actual']['physical_ticks']==len(fs),'actual free contiguous physical clock')
    pre=[f for f in fs if f['prep']];praw=[f for f in events if f['stage']=='physical'and f['prep']];req(len(pre)==2,'actual free two physical prep ticks');q=np.asarray(trans['actual']);q=q/np.linalg.norm(q);inp=[arr(f['input'])for f in praw];mx=[float(abs(inp[0]-q).max()),float(abs(inp[1]-np.roll(q,1)).max())];req(max(mx)<2e-6,'actual free first q and rolled q physical input')
    trans['physical_first']=vec(inp[0]);trans['physical_pre_max_error']=mx
    scores=[];receipts=unique(r['receipts'],'position');ranks=unique(r['ranks'],'position');req(set(receipts)==set(ranks)and 0 in ranks,'actual rank+native receipt positions')
    expected=[]if m['target_id']is None else [m['target_id'],EOS];req(r['expected']==(expected if expected else None),'actual supervised expectation from exact literal teacher')
    for pos,rk in ranks.items():
        rc=receipts[pos];x=score(rk);req(bool(rk['eventful'])==bool(rc['eventful']),'actual score/native decision availability')
        # Free rank prefixes are actual generated prefixes, not necessarily expected.
        next_target=(expected[pos]if expected and pos<len(expected)and rk['prefix']==expected[:pos]else None)
        req(rk['target']==next_target,'actual target only on correct native-generated prefix; absent for unknown')
        ph=[f for f in fs if not f['prep']and f['position']==pos];req([f['tick']for f in ph]==rc['physical_frame_ticks'],'actual first/continuation decoder physical frames')
        req(bool(rc['windows'])and all(t in rc['physical_frame_ticks']for win in rc['windows']for t in win['frame_ticks']),'actual decoder window joins')
        cc=[z for z in events if z['stage']=='decoder_component'and z['pos']==pos];read=None;present=None
        if cc:
            req(len(cc)==1,'one actual decoder read receipt');rd=arr(cc[0]['read']);read=dict(sha=cc[0]['read']['sha256'],norm=float(np.linalg.norm(rd)));present=dict(sha=cc[0]['presented']['sha256'],vec=vec(arr(cc[0]['presented'])))
        scores.append(dict(position=pos,score_sha=rk['score_f32_sha256'],feature_sha=rk['feature_sha256'],winner=rk['winner']if rk['eventful']else None,eventful=bool(rk['eventful']),target=next_target,rank=rk.get('rank')if next_target is not None else None,score_norm=float(np.linalg.norm(x)),target_score=float(x[next_target])if next_target is not None else None,eos_score=float(x[EOS]),actual_argmax=int(np.argmax(x)),read=read,presented=present,status=rc['status'],ticks=[f['tick']for f in ph]))
    first=scores[0];req(first['position']==0,'ordered actual first score');actual=r['actual'];exact=(actual['decision_ids']==expected and actual['learned_eos']and actual['eventless_decisions']==0 and actual['observed_output'].strip()==m['target'])if expected else None
    req(exact==r['exact'],'recomputed exact native output plus EOS')
    dec=[f for f in fs if not f['prep']and f['position']==0];initial=[f for f in dec if f['tick']in receipts[0]['windows'][0]['frame_ticks']];req(bool(dec)and bool(initial),'actual first decoder frames')
    return dict(key=key,split=r['split'],category=r['category'],teacher=m['target'],teacher_novel_value=m['novelty']['queried_value_novel'],expected=expected,first_correct=bool(expected and first['eventful']and first['winner']==expected[0]),first_eventful=first['eventful'],immediate_eos=bool(actual['immediate_eos']),learned_eos_native_flag=bool(actual['learned_eos']),exact=exact,decision_ids=actual['decision_ids'],eventless_decisions=actual['eventless_decisions'],ticks=len(fs),clock_before=ticks[0]-1,clock_after=ticks[-1],owner_after=r['owner_after'],W_after=r['W_after'],sidecar_after=r['sidecar_after'],
                direction_status=prep['begin']['direction_status'],direction_receipt=prep['begin']['direction_receipt'],direction_sha=None if prep['begin']['direction']is None else prep['begin']['direction']['sha256'],indices=sel['indices'],resonances=sel['resonances'],transport=trans,reads=reads,frames=fs,prep=p4.agg(pre),decoder_initial=p4.agg(initial),decoder_all=p4.agg(dec),scores=scores)

class Arm:
    def __init__(self,name,start,inv):
        self.name=name;self.start=start;self.inv=inv;self.gmode,self.transport=ARM_MAP[name];self.rows=[];self.row_teachers=[];self.row_sources=[];self.active=None;self.pending=None;self.pre=[];self.post=[];self.preps={};self.writers=[];self.writes=[];self.ca3=[];self.traces=[];self.training=[];self.wave_summaries=[];self.terminal=None;self.restored=None;self.bank_discontinuities=[];self.w_discontinuities=[]
    def schedule(self,wave):return [self.inv['train'][(i*13+7*wave)%48]for i in range(48)]
    def begin(self,r):
        req(self.active is None and self.pending is None,'unjoined source preparation at next begin');check_begin(r,self.inv);self.active=dict(begin=r,reads=[])
    def read(self,r):
        req(self.active is not None,'source route read outside actual begin');self.active['reads'].append(check_read(r,self.active,self.rows,self.inv,self.gmode))
    def selected(self,r):
        req(self.active is not None and r['source']==self.active['begin']['source'],'source selected actual same source');self.active['selected']=r;self.pending=self.active;self.active=None
    def take(self,key,training):
        req(self.pending is not None and self.pending['begin']['source']==key and self.pending['begin']['train']==training,'join actual completed source preparation');p=self.pending;self.pending=None;return p
    def panel(self,r):
        p=self.take(r['key'],False);tag=r['tag'];req(tag in ('pre','post'),'actual pre/post stage');dest=self.pre if tag=='pre'else self.post
        req(len(dest)<len(self.inv[tag])and r['key']==self.inv[tag][len(dest)],'exact ordered pre/post inventory')
        if tag=='pre':req(not self.rows and not self.training,'pre pristine row state')
        else:req(len(self.training)==2 and len(self.writes)==96,'post complete two native waves')
        z=free_panel(r,p,self.inv,self.gmode,self.transport);req(z['sidecar_after']==side_digest(self.rows),'exact reconstructed sidecar read rollback')
        if tag=='pre':req(z['owner_after']==self.start['owner']and z['W_after']==self.start['W']and z['clock_before']==0,'pristine pre actual owner/W/clock')
        else:
            req(z['clock_before']==960,'post same actual 960 trained tick state')
            if dest:req(z['owner_after']==dest[0]['owner_after']and z['W_after']==dest[0]['W_after'],'post every read restores same learned owner/W')
        dest.append(z)
    def train_query(self,r):
        p=self.take(r['key'],True);w=r['wave'];i=r['lesson'];req(w in (1,2)and len(self.pre)==24 and i==len([k for k in self.preps if k[0]==w])and r['key']==self.schedule(w)[i],'actual trained source order schedule')
        m=self.inv['metadata'][r['key']];req(r['source_ids']==m['prompt_ids']and r['indices']==p['selected']['indices'],'actual train source/row observer join')
        reads=join_reads(p,r['events'],self.gmode);trans=transport_audit(p['begin'],p['selected'],self.transport,r['q'],r['poles'],r['events'],self.inv['directions'][r['key']]);phys=physical_prepared(r['events'],trans['actual']);req(phys['ticks']==[(w-1)*480+i*10+1,(w-1)*480+i*10+2],'actual train physical prep ticks')
        self.preps[w,i]=dict(key=r['key'],wave=w,lesson=i,query_sha=r['q']['sha256'],raw_sha=r['q_raw']['sha256'],indices=r['indices'],resonances=r['resonances'],direction_receipt=p['begin']['direction_receipt'],transport=trans,reads=reads,physical=phys)
    def writer(self,r):
        n=len(self.writers);w=n//96+1;i=(n%96)//2;pos=n%2;k=self.schedule(w)[i];x=r['receipt'];m=self.inv['metadata'][k]
        req(r['wave']==w and r['lesson_id']==x['lesson_id']==f'wave{w}-{i}-{k}'and x['position']==pos and (w,i)in self.preps,'actual native teacher lesson/position join')
        req(x['target']==(m['target_id']if pos==0 else EOS),'native teacher visible content or EOS')
        req(x['ticks']==list(range((w-1)*480+i*10+3+pos*4,(w-1)*480+i*10+7+pos*4)),'actual native writer physical dose')
        if self.writers and self.writers[-1]['w_after']!=x['w_before']:self.w_discontinuities.append(dict(wave=w,lesson=i,position=pos,previous=self.writers[-1]['w_after'],current=x['w_before']))
        flds=('w_applied','actual_applied_norm','temporal_applied','mesh_applied','w_before','w_after','matrix_before','matrix_after','scored','ticks','target','loss_status');z={j:x[j]for j in flds};req(all(math.isfinite(z[j])and z[j]>=0 for j in ('w_applied','actual_applied_norm','temporal_applied','mesh_applied')),'actual finite update norms')
        self.writers.append(dict(wave=w,lesson=i,position=pos,key=k,**z))
    def write(self,r):
        i=len(self.writes);w=i//48+1;j=i%48;k=self.schedule(w)[j];m=self.inv['metadata'][k];key=route_key(self.inv,k,self.gmode);ix=eligible(self.rows,key,self.gmode);n=len(self.rows)
        req(r['source']==k and (w,j)in self.preps and r['source_key']==m['route_key']and r['route_key']==key and r['raw_sha']==m['raw_sha'],'actual sealed training write source/route before teacher')
        req(r['eligible']==ix and all(t in m['prompt_ids']for t in r['actual_stimulus_ids']),'source-only exact actual eligible list and native stimulus BPE subset')
        req(r['side_before']==side_digest(self.rows)and 0<=r['row']<=n and bool(r['new'])==(r['row']==n),'actual sidecar before append/merge')
        req(r['new']or r['row']in ix,'actual source-constrained merge eligibility')
        old=set()if r['new']else self.rows[r['row']].copy();new_cross=bool(old and key not in old)
        if r['new']:self.rows.append({key});self.row_teachers.append(set());self.row_sources.append(set())
        else:self.rows[r['row']].add(key)
        self.row_sources[r['row']].add(k)
        req(r['cross_route_merge']==(len(self.rows[r['row']])>1)and (self.gmode=='stock'or len(self.rows[r['row']])==1),'actual cross-route conflict receipt')
        req(r['side_after']==side_digest(self.rows),'exact reconstructed sidecar after write')
        if self.writes and self.writes[-1]['bank_after']!=r['bank_before']:self.bank_discontinuities.append(dict(wave=w,lesson=j,previous=self.writes[-1]['bank_after'],current=r['bank_before']))
        self.writes.append(dict(r,wave=w,lesson=j,n_before=n,n_after=len(self.rows),new_cross_route_conflict=new_cross))
    def ca3_write(self,r):
        n=len(self.ca3);w=n//48+1;i=n%48;k=self.schedule(w)[i];req(n<len(self.writes),'actual native CA3 observer matched prior gate write');g=self.writes[n];m=self.inv['metadata'][k];q=arr(r['q']);arr(r['pole_after']);arr(r['sdr_after']);
        req(r['wave']==w and r['lesson']==i and r['key']==g['source']==k and r['q']['sha256']==g['query_sha']and r['selected']==g['row']and r['n_before']==g['n_before']and r['n_after']==g['n_after'],'actual native CA3 write q/row/count joins gate receipt')
        req(r['stimulus_ids']==g['actual_stimulus_ids']and r['response_content_ids']==[m['target_id']],'actual native response label enters only after source eligibility; visible teacher')
        row=r['selected'];prior=self.row_teachers[row].copy();self.row_teachers[row].add(m['target_id']);self.ca3.append(dict(wave=w,lesson=i,key=k,row=row,query_sha=r['q']['sha256'],same_prepared_q=r['q']['sha256']==self.preps[w,i]['query_sha'],pole_after_sha=r['pole_after']['sha256'],sdr_after_sha=r['sdr_after']['sha256'],bank_before=r['bank_before'],bank_after=r['bank_after'],gain=r['gain'],teacher_id=m['target_id'],new_cross_teacher_conflict=bool(prior and m['target_id']not in prior)))
    def trace(self,r):
        n=len(self.traces);req(n<len(self.writes)and r['source']==self.writes[n]['source']and r['row']==self.writes[n]['row'],'actual native registered trace row/source');self.traces.append(dict(source=r['source'],row=r['row'],status=r['status']))
    def train_done(self,r):
        w=len(self.training)+1;req(r['wave']==w and r['lessons']==self.schedule(w)and r['physical_ticks']==480 and r['start_tick']==(w-1)*480 and r['end_tick']==w*480,'exact actual native train wave schedule/physical dose')
        wr=[x for x in self.writers if x['wave']==w];req(len(wr)==96 and sum(x['scored']for x in wr)==r['scored']and len([a for a in self.preps if a[0]==w])==48,'actual train writer score counts');req(r['eventless']==96-r['scored'],'actual eventless/scored arithmetic')
        self.training.append(dict(wave=w,lessons=len(r['lessons']),physical_ticks=r['physical_ticks'],scored=r['scored'],eventless=r['eventless'],start_tick=r['start_tick'],end_tick=r['end_tick'],W_applied=sum(x['w_applied']for x in wr),mesh_encoder_applied=sum(x['actual_applied_norm']for x in wr),temporal_applied=sum(x['temporal_applied']for x in wr),mesh_applied=sum(x['mesh_applied']for x in wr),writer_first_W_sha=wr[0]['w_before'],writer_last_W_sha=wr[-1]['w_after']))
    def wave_summary(self,r):
        w=len(self.wave_summaries)+1;wr=[x for x in self.writes if x['wave']==w];req(r['wave']==w and r['preps']==r['memory']==r['writes']==48 and len(wr)==48 and len(self.ca3)>=48*w and len(self.traces)>=48*w,'actual native joined preparation/memory/CA3/trace complete')
        req(r['new']==sum(x['new']for x in wr)and r['merged']==48-r['new']and r['final_poles']==len(self.rows),'actual native pole inventory summary');self.wave_summaries.append(dict(wave=w,new=r['new'],merged=r['merged'],final_poles=r['final_poles'],trace_statuses=r['trace_statuses']))
    def arm_terminal(self,r):
        req(r['status']=='COMPLETE'and self.active is None and self.pending is None and len(self.pre)==24 and len(self.post)==48 and len(self.preps)==96 and len(self.writers)==192 and len(self.writes)==len(self.ca3)==len(self.traces)==96 and len(self.training)==len(self.wave_summaries)==2,'completed native full arm inventory')
        req(r['clock']==960 and r['owner']==self.post[0]['owner_after']and r['rows']==len(self.rows)and r['sidecar']==side_digest(self.rows),'actual terminal owner/row/clock sidecar')
        req(r['pre']==summarise(self.pre)and r['post']==summarise(self.post),'recomputed exact runner category summary')
        self.terminal=dict(owner=r['owner'],clock=r['clock'],rows=r['rows'],sidecar=r['sidecar'],W_post=self.post[0]['W_after'])
    def arm_restored(self,r):
        req(self.terminal is not None and r['owner']==self.start['owner']and r['clock']==0,'actual same pristine owner clock arm restore');self.restored=dict(owner=r['owner'],clock=r['clock'])

def summarise(rows):
    groups=collections.defaultdict(list)
    for r in rows:groups[r['category']].append(r)
    return {k:dict(n=len(v),exact=sum(z['exact']is True for z in v),first_correct=sum(z['first_correct']for z in v),eventful=sum(z['first_eventful']for z in v),ticks=sum(z['ticks']for z in v))for k,v in groups.items()}
def cohort(rows):
    groups=collections.defaultdict(list)
    for r in rows:
        groups[r['category']].append(r)
        if r['category']=='new_verified_attribute_kind':groups['new_kind_queried_stone'if r['teacher_novel_value']else 'new_kind_queried_wood'].append(r)
    out={}
    for k,rs in groups.items():
        target=[z for z in rs if z['teacher']is not None];qualified=[z for z in rs if z['transport']['qualified']]
        reads=[x for z in rs for x in z['reads']]
        out[k]=dict(n=len(rs),target_n=len(target),exact=sum(z['exact']is True for z in target),first_correct=sum(z['first_correct']for z in target),first_eventful=sum(z['first_eventful']for z in rs),immediate_eos=sum(z['immediate_eos']for z in rs),learned_eos_native_flag=sum(z['learned_eos_native_flag']for z in rs),ticks=sum(z['ticks']for z in rs),
                    transport_qualified=len(qualified),known_direction=sum(z['direction_status']=='qualified_source_direction_sidecar'for z in rs),
                    source_eligible_rows=sum(any(not r['fallback']for r in z['reads'])for z in rs),source_fallback_rows=sum(bool(z['reads'])and all(r['fallback']for r in z['reads'])for z in rs),cleanup_read_calls=len(reads),eligible_counts=collections.Counter(str(x['eligible'])for x in reads))
    return out

def contrasts(rows,inv):
    by={z['key']:z for z in rows};out={}
    for kind in ('role_reversal','query_contrast'):
        groups=collections.defaultdict(list)
        for k,r in by.items():
            m=inv['metadata'][k]
            # Keep same facts/canonical identities/context/template/facet; only ordered participants OR literal question changes.
            group=(m['category'],m['context'],m['template'],m['facet'],tuple(sorted(m['participants'])),m['query'])if kind=='role_reversal'else (m['category'],m['context'],m['template'],m['facet'],m['participants'])
            groups[group].append(k)
        pairs=[]
        for ks in groups.values():
            if len(ks)!=2:continue
            k,l=ks;a,b=by[k],by[l];m,n=inv['metadata'][k],inv['metadata'][l]
            if kind=='role_reversal':req(tuple(reversed(m['participants']))==tuple(n['participants'])and m['query']==n['query'],'genuine ordered participant swap')
            else:req(m['participants']==n['participants']and m['query']!=n['query'],'genuine literal query swap')
            qs={};
            for field in ('raw_query','cleanup_raw','base','actual','physical_first'):
                x=a['transport'].get(field);y=b['transport'].get(field);qs[field+'_cos']=cos(np.asarray(x),np.asarray(y))if x is not None and y is not None else None
            differs=both_target=m['target_id']is not None and n['target_id']is not None
            differs=bool(both_target and m['target_id']!=n['target_id']);aw=a['scores'][0]['winner'];bw=b['scores'][0]['winner'];pairs.append(dict(keys=ks,category=a['category'],both_target=both_target,target_differs=differs,both_first_eventful=a['first_eventful']and b['first_eventful'],both_first_correct=a['first_correct']and b['first_correct'],both_exact=a['exact']is True and b['exact']is True,distinct_eventful_output=aw is not None and bw is not None and aw!=bw,**qs))
        g=collections.defaultdict(list)
        for p in pairs:g[p['category']].append(p)
        out[kind]=dict(pairs=pairs,summary={c:dict(n=len(ps),target_different=sum(x['target_differs']for x in ps),both_eventful=sum(x['both_first_eventful']for x in ps),both_correct_on_different_targets=sum(x['target_differs']and x['both_first_correct']for x in ps),both_exact_on_different_targets=sum(x['target_differs']and x['both_exact']for x in ps),distinct_eventful_output=sum(x['distinct_eventful_output']for x in ps),geometry={k:dict(n=sum(x[k]is not None for x in ps),below_985=sum(x[k]is not None and x[k]<.985 for x in ps))for k in ('raw_query_cos','cleanup_raw_cos','base_cos','actual_cos','physical_first_cos')})for c,ps in g.items()})
    return out

def arm_summary(a):
    p=[z['transport']for z in a.pre+a.post]+[z['transport']for z in a.preps.values()];qu=[x for x in p if x['qualified']];qangles=[x['angle']for x in qu];tcos=[x['tangent_cos']for x in qu]
    return dict(pre=cohort(a.pre),post=cohort(a.post),role_query_pre=contrasts(a.pre,a.inv),role_query_post=contrasts(a.post,a.inv),training=a.training,wave_summary=a.wave_summaries,
                terminal=a.terminal,restored=a.restored,transport=dict(total_source_calls=len(p),qualified=len(qu),angle_range=[min(qangles),max(qangles)]if qu else None,tangent_cos_range=[min(tcos),max(tcos)]if qu else None,base_matches_actual_cleanup_pole=sum(x['base_matches_cleanup_pole']for x in qu),max_relative_norm_error=max([abs(x['norm_ratio']-1)for x in qu],default=0.)),
                row_conflict=dict(rows=len(a.rows),cross_route_rows=sum(len(r)>1 for r in a.rows),cross_teacher_rows=sum(len(r)>1 for r in a.row_teachers),multi_source_rows=sum(len(r)>1 for r in a.row_sources),cross_route_merge_flags=sum(x['cross_route_merge']for x in a.writes),new_cross_route_merges=sum(x['new_cross_route_conflict']for x in a.writes),new_cross_teacher_merges=sum(x['new_cross_teacher_conflict']for x in a.ca3),
                                  row_route_key_counts=collections.Counter(str(len(r))for r in a.rows),row_teacher_count=collections.Counter(str(len(r))for r in a.row_teachers),same_prepared_q_joins=sum(x['same_prepared_q']for x in a.ca3),bank_chain_discontinuities=a.bank_discontinuities,writer_W_chain_discontinuities=a.w_discontinuities))

def paired(stock,candidate,tag):
    s={r['key']:r for r in getattr(stock,tag)};a={r['key']:r for r in getattr(candidate,tag)};req(set(s)==set(a),'actual same source panel paired arms');out={}
    for k,x in s.items():
        y=a[k];cat=x['category'];z=out.setdefault(cat,dict(n=0,both_eventful=0,lost_eventful=0,gained_eventful=0,exact_stock=0,exact_candidate=0,first_correct_stock=0,first_correct_candidate=0,same_score=0,same_base=0,same_returned=0,same_selected_indices=0,tick_delta=0,rows=[]));z['n']+=1;z['both_eventful']+=x['first_eventful']and y['first_eventful'];z['lost_eventful']+=x['first_eventful']and not y['first_eventful'];z['gained_eventful']+=not x['first_eventful']and y['first_eventful'];z['exact_stock']+=x['exact']is True;z['exact_candidate']+=y['exact']is True;z['first_correct_stock']+=x['first_correct'];z['first_correct_candidate']+=y['first_correct'];z['same_score']+=x['scores'][0]['score_sha']==y['scores'][0]['score_sha'];z['same_base']+=x['transport']['base_sha']==y['transport']['base_sha'];z['same_returned']+=x['transport']['actual_sha']==y['transport']['actual_sha'];z['same_selected_indices']+=x['indices']==y['indices'];z['tick_delta']+=y['ticks']-x['ticks'];z['rows'].append(dict(key=k,stock_eventful=x['first_eventful'],candidate_eventful=y['first_eventful'],stock_exact=x['exact'],candidate_exact=y['exact'],stock_first_correct=x['first_correct'],candidate_first_correct=y['first_correct'],same_score=x['scores'][0]['score_sha']==y['scores'][0]['score_sha'],same_base=x['transport']['base_sha']==y['transport']['base_sha'],same_returned=x['transport']['actual_sha']==y['transport']['actual_sha'],same_selected_indices=x['indices']==y['indices'],returned_cos=cos(np.asarray(x['transport']['actual']),np.asarray(y['transport']['actual'])),tick_delta=y['ticks']-x['ticks']))
    return out

def load(path,prefix_bytes=None):
    start=None;inv=None;active=None;complete=[];arms={};prefix=None;terminal=None;counts=collections.Counter()
    for r,info in prefix_read(path,prefix_bytes):
        if r is None:prefix=info;break
        st=r['stage'];counts[st]+=1
        if st=='start':req(start is None,'single run start');start=r;inv=source_inventory(start);continue
        if st=='arm_start':
            req(start is not None and active is None and r['arm']==ARMS[len(complete)][0]and r['owner']==start['owner']and r['clock']==0,'arm start same pristine owner clock, fixed order');active=Arm(r['arm'],start,inv);continue
        if st=='terminal':req(active is None and complete==[a[0]for a in ARMS]and r['status']=='COMPLETE'and r['owner']==start['owner'],'terminal actual all arms restored');terminal=dict(status=r['status'],owner=r['owner'],wall=r['wall']);continue
        req(active is not None and r['arm']==active.name,'actual arm state')
        dispatch={'hmce_begin':'begin','relation_read':'read','hmce_selected':'selected','panel':'panel','train_query':'train_query','writer':'writer','relation_write':'write','ca3_write':'ca3_write','relation_trace':'trace','training':'train_done','wave_source_summary':'wave_summary','arm_terminal':'arm_terminal','arm_restored':'arm_restored'}
        if st in dispatch:getattr(active,dispatch[st])(r)
        elif st=='native_pair_credit':pass # Native pair writer receipt independently verified per position above; preserve stage count.
        else:raise RuntimeError('unrecognized actual native stage '+st)
        if st=='arm_restored':arms[active.name]=active;complete.append(active.name);active=None
    req(start is not None and inv is not None and prefix is not None,'actual source prefix')
    incomplete=None if active is None else dict(arm=active.name,pre_panels=len(active.pre),post_panels=len(active.post),train_preps=len(active.preps),writer_positions=len(active.writers),relation_writes=len(active.writes),native_ca3_writes=len(active.ca3),traces=len(active.traces),completed_training_waves=len(active.training),verified_actual_row_count=len(active.rows),verified_cross_route_rows=sum(len(r)>1 for r in active.rows),verified_cross_teacher_rows=sum(len(r)>1 for r in active.row_teachers),source_begin_pending=active.active is not None,source_selected_pending=active.pending is not None)
    return dict(start=start,inv=inv,prefix=prefix,complete=complete,arms=arms,incomplete=incomplete,terminal=terminal,stage_counts=dict(counts))

def summarize(d):
    inv=d['inv'];arms=d['arms'];result=dict(scope='independent actual V7 native receipts, visible literal target not hidden knowledge, complete arms only; no new native owner/ticks/GPU/energy',prefix=d['prefix'],complete_arms=d['complete'],incomplete_arm_excluded=d['incomplete'],terminal=d['terminal'],stage_counts=d['stage_counts'],
                     pristine_owner=d['start']['owner'],pristine_W=d['start']['W'],source_inventory=inv['category_summary'],fit_cal_refs=inv['split_refs'],visible_training_value_vocabulary=inv['train_visible_vocabulary'],route_sham_derangement_n=len(inv['derange']),route_sham_all_train_different=True,route_sham_held_design_coverage=8,
                     direction_gate=inv['direction_gate'],arms={k:arm_summary(a)for k,a in arms.items()},paired_stock={},coverage_match=None,matched_combined_sham=None,rows={})
    if 'stock'in arms:
        for m,a in arms.items():
            if m!='stock':result['paired_stock'][m]={tag:paired(arms['stock'],a,tag)for tag in ('pre','post')}
    if 'keyed'in arms and 'route_sham'in arms:
        # Same actual known key coverage, not necessarily same number of native rows per route.
        x={z['key']:z for z in arms['keyed'].post};y={z['key']:z for z in arms['route_sham'].post};z=[]
        for k,a in x.items():
            b=y[k];z.append(dict(key=k,category=a['category'],keyed_eligible=any(not r['fallback']for r in a['reads']),sham_eligible=any(not r['fallback']for r in b['reads']),keyed_counts=[r['eligible']for r in a['reads']],sham_counts=[r['eligible']for r in b['reads']]))
        result['coverage_match']=dict(rows=z,known8_keyed=sum(r['category']=='known_relation_paraphrase'and r['keyed_eligible']for r in z),known8_sham=sum(r['category']=='known_relation_paraphrase'and r['sham_eligible']for r in z),all_source_coverage_equal=sum(r['keyed_eligible']==r['sham_eligible']for r in z))
    if 'combined'in arms and 'combined_sham'in arms:
        matched={}
        for tag in ('pre','post'):
            x={r['key']:r for r in getattr(arms['combined'],tag)};y={r['key']:r for r in getattr(arms['combined_sham'],tag)};values=[];same=0
            for k,a in x.items():
                b=y[k];u=a['transport'];v=b['transport'];bs=u['base_sha']==v['base_sha'];same+=bs
                if not(bs and u['qualified'] and v['qualified']):continue
                q=np.asarray(u['base']);q=q/np.linalg.norm(q);ta=np.asarray(u['actual']);tb=np.asarray(v['actual']);ta=ta-q*float(ta@q);tb=tb-q*float(tb@q);dot=cos(ta,tb);req(dot is not None and abs(dot)<2e-6,'matched combined/sham same-base actual tangents orthogonal');values.append(dict(key=k,cos=dot))
            matched[tag]=dict(n=len(x),same_base= same,qualified_same_base_pairs=len(values),orthogonal_actual=values)
        result['matched_combined_sham']=matched
    for m,a in arms.items():
        result['rows'][m]=dict(pre=a.pre,post=a.post,train_preparation=list(a.preps.values()),writer_positions=a.writers,relation_writes=a.writes,ca3_writes=a.ca3,traces=a.traces,
                               final_row_sidecar=[dict(routes=sorted(r),sources=sorted(s),actual_teacher_ids=sorted(t))for r,s,t in zip(a.rows,a.row_sources,a.row_teachers)])
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--prefix-bytes',type=int);args=p.parse_args();d=load(args.input,args.prefix_bytes);r=summarize(d);raw=json.dumps(r,separators=(',',':'),allow_nan=False).encode()
    if args.out.suffix=='.gz':
        with open(args.out,'wb')as f:
            with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0)as g:g.write(raw)
    else:args.out.write_bytes(raw)
    s={k:v for k,v in r.items()if k!='rows'};args.out.with_name('summary.json').write_text(json.dumps(s,indent=2,allow_nan=False)+'\n')
    print('complete',r['complete_arms'],'prefix',r['prefix'],'excluded partial',r['incomplete_arm_excluded']);print('visible source categories',r['source_inventory'])
    for m,a in r['arms'].items():print(m,'post',{k:(v['exact'],v['first_correct'],v['first_eventful'],v['target_n'])for k,v in a['post'].items()},'rows/conflicts',a['row_conflict']['rows'],a['row_conflict']['cross_route_rows'],a['row_conflict']['cross_teacher_rows'])
if __name__=='__main__':main()
