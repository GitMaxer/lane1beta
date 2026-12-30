"""P86 archive-only interoperability; never exports live source/fact/writer grant."""
from __future__ import annotations
import argparse,base64,collections,dataclasses,gzip,hashlib,json,re,sys
from pathlib import Path
import numpy as np
PINS={3669:('1fd45e0e6d7eef5f20e68e82050bf17589500aaa3a9e6e485c19ede91ba8492e','4c762aa17919e070b5a4b95408faf25dbae3f090bba4b90e45e9870a455be6dd'),6101:('d83d6e7e65d0673e3d89efceca0d8d09cc519b5d39a8d554bf05d01df05e3d8d','1a94c9d02c61eefca36d018419f3eb1174b8602ce29e2880d1e8e4e7f5e7ace4')}
CATALOG_SHA='d91e55daa12ce6a1efa465442e554975a6454e389947da29910cd925ae4cccdd'
HEX=re.compile(r'^[0-9a-f]{64}$')
def require(c,m):
    if not c:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def b(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def h(x):return sha(b(x))
def exact(x):return type(x)is str and HEX.fullmatch(x) is not None
def vector(t):
    z=base64.b64decode(t['b64'],validate=True); require(sha(z)==t['sha256'],'typed physical bytes')
    v=np.frombuffer(z,dtype=np.dtype(t['dtype'])).reshape(t['shape']);require(np.isfinite(v).all(),'finite actual typed bytes')
    return v
def load(path,seed):
    raw=(path/'SHA256SUMS').read_bytes();require(sha(raw)==PINS[seed][0],'exact published packet manifest pin')
    for s in raw.decode().splitlines():
        p,n=s.split('  ',1);q=(path/n).resolve()
        require(q.is_relative_to(path.resolve()) and sha(q.read_bytes())==p,'exact packet file SHA')
    out=json.loads(gzip.decompress(b''.join(p.read_bytes()for p in sorted(path.glob('compact.json.gz.part*')))))
    a=json.loads(gzip.decompress((path/'native_audit.json.gz').read_bytes()))['native']
    require(out['raw_sha']==PINS[seed][1]==a['raw_sha']and a['seed']==seed and a['baseline_exact']==6 and a['native_writes']==12 and a['language_training_ticks']==0 and a['release']is False,'qualified source-only native owner')
    require(out['owner']==a['observed_owner']and len(out['panels'])==84,'exact archived owner/panel inventory')
    return out

def extract_raw(path,seed):
    rows_raw=path.read_bytes();require(sha(rows_raw)==PINS[seed][1],'exact immutable recorded native stream')
    rows=[json.loads(s)for s in rows_raw.splitlines()];st=next(r for r in rows if r['stage']=='start');owner=next(r for r in rows if r['stage']=='common_observed_owner')
    require(st['seed']==seed and owner['actual_rows']==owner['writes']==12,'observed owner and source row count')
    parents={r['key']:dict(r) for r in st['sources']}
    for p in (q for q in rows if q['stage']=='panel'):
        src=parents[p['key']];raw=[q['prompt']for q in p['events']if q['stage']=='raw_query'];ids=[q['actual_ids']for q in p['chronology']if q['stage']=='chronology_full_bpe'and q['exact'] is True]
        require(len(raw)==1 and len(ids)>0 and all(x==ids[0]for x in ids)and sha(raw[0].encode())==src['raw_sha']==p['source_sha'],'actual full parent source bytes and ordered BPE')
        if 'raw' in src:require(src['raw']==raw[0] and src['actual_ids']==ids[0],'exact repeated source across physical panels')
        else:src.update(raw=raw[0],actual_ids=ids[0])
    require(len(parents)==6 and all('raw'in x for x in parents.values()),'actual parent source cohort')
    defs={r['source']:r for r in st['event_sources']}
    obs={r['source']:r for r in rows if r['stage']=='event_observation'}
    writes=[r for r in rows if r['stage']=='event_admission_write']
    require(len(defs)==len(obs)==len(writes)==12,'exact independent source observations and writes')
    led={};ex=[];events=[]
    for i,w in enumerate(writes):
        s=defs[w['source']]; o=obs[w['source']];r=o['receipt']; raw=s['raw'].encode()
        require(sha(raw)==w['source_sha']==s['raw_sha']==r['raw_sha']and r['actual_canonical']==s['raw'] and h(r)==o['receipt_sha']==w['observation_sha'],'exact raw source and original observation receipt')
        require(s['event_key']==r['event_key']==w['event_key'] and w['row']==w['n_before']==i and w['n_after']==i+1 and w['merged']is False and w['authority']is True and not w['response_content_ids'],'actual distinct source-only append')
        require(r['actual_ids']==s['standalone_bpe']['ids'] and r['actual_retained_ids']==w['stimulus_ids'] and r['owner_before']==r['owner_after'] and r['W_before']==r['W_after'],'exact ordered BPE/protected source and historical observation restoration')
        phys=[q for q in r['actual_events']if q['stage']=='physical'];require(r['end_tick']-r['start_tick']==len(phys)==2 and [q['tick']for q in phys]==list(range(r['start_tick']+1,r['end_tick']+1)),'historical observed clock')
        require(r['actual_q_sha']==r['actual_q']['sha256']==w['actual_q']['sha256']==w['actual_pole_after']['sha256']==phys[0]['input']['sha256'],'actual admission pole provenance')
        for t in (r['actual_q'],w['actual_q'],w['actual_pole_after'],phys[0]['input'],phys[1]['input']):vector(t)
        led[str(i)]=[r['event_key']];ex.append([s['source'],i,o['receipt_sha']]);require(h(dict(rows=led,exposures=ex))==w['ledger_sha'],'replay exact historical event ledger epoch proxy')
        parent=parents[s['parent_source']];span=s['source_event']['span'];require(parent['group']==s['group'] and parent['raw'].encode()[span['start']:span['end']]==raw and [parent['actual_ids'][k]for k in span['sites']]==span['ids'],'exact observed parent source literal interval and token sites')
        events.append(dict(parent_raw_sha=parent['raw_sha'],parent_byte_start=span['start'],parent_byte_end=span['end'],parent_token_sites=span['sites'],parent_selected_ids=span['ids'],key_sha=sha(r['event_key'].encode()),event_key=r['event_key'],source=s['source'],source_raw=s['raw'],raw_sha=s['raw_sha'],group=s['group'],position=s['position'],parent_source=s['parent_source'],actual_ids=r['actual_ids'],retained_ids=r['actual_retained_ids'],observation_sha=o['receipt_sha'],original_observation_owner=r['owner_before'],original_observation_W=r['W_before'],observation_start=r['start_tick'],observation_end=r['end_tick'],row=i,pole_sha=w['actual_pole_after']['sha256'],admission_ledger_sha=w['ledger_sha']))
    require(h(dict(rows=led,exposures=ex))==owner['ledger'],'exact final admitted ledger replay')
    return dict(seed=seed,native_raw_sha=PINS[seed][1],owner=owner['owner'],W=owner['W'],ledger=owner['ledger'],observed_boundary_tick=owner['tick'],events=events,parents=list(parents.values()),registry_epoch=None,scope='historical native source observation/admission projection; no live authority')

def verify_catalog(c,p,seed):
    require(c['seed']==seed and c['native_raw_sha']==p['raw_sha']==PINS[seed][1]and all(c[k]==p[k]for k in ('owner','W','ledger','observed_boundary_tick')) and c['registry_epoch'] is None,'archived catalog owner/W/ledger/boundary, no registry epoch')
    require(len(c['events'])==12,'source catalog extent')
    parents={x['key']:x for x in c['parents']};require(len(parents)==6 and all(sha(x['raw'].encode())==x['raw_sha']and x['key']=='chronology-'+x['raw_sha'][:32]for x in parents.values()),'exact parent source catalog')
    rows={};ex=[];events={}
    for i,e in enumerate(c['events']):
        require(e['row']==i and e['key_sha']==sha(e['event_key'].encode())and e['raw_sha']==sha(e['source_raw'].encode())and e['source']=='event-'+e['raw_sha'][:32] and e['observation_end']-e['observation_start']==2 and exact(e['observation_sha'])and exact(e['pole_sha'])and e['key_sha']not in events,'historical event content/receipt/row')
        src=parents[e['parent_source']];require(src['raw_sha']==e['parent_raw_sha']and src['group']==e['group']and src['raw'].encode()[e['parent_byte_start']:e['parent_byte_end']]==e['source_raw'].encode()and [src['actual_ids'][k]for k in e['parent_token_sites']]==e['parent_selected_ids'],'exact parent literal byte and observed BPE span')
        require(all(type(j)is int and 0<=j<50256 for j in e['actual_ids']+e['retained_ids']),'ordered lexical token IDs only')
        rows[str(i)]=[e['event_key']];ex.append([e['source'],i,e['observation_sha']]);require(h(dict(rows=rows,exposures=ex))==e['admission_ledger_sha'],'replayed historical ledger prefix')
        events[e['key_sha']]=e
    require(h(dict(rows=rows,exposures=ex))==p['ledger'],'historical final ledger complete')
    return events

@dataclasses.dataclass(frozen=True)
class ArchiveBoundary:
    native_raw_sha:str;owner:str;W:str;ledger:str;clock:int;panel_key:str;group:int;arm:str;phase:str;parity_sha:str;panel_sha:str
    registry_epoch:None=None
    def __post_init__(self):
        require(self.registry_epoch is None,'no registry epoch in historical P61/P72')
        require(all(exact(k)for k in (self.native_raw_sha,self.owner,self.W,self.ledger,self.parity_sha,self.panel_sha))and type(self.clock)is int and self.clock>=0,'exact historical boundary fields')
    @property
    def pin(self):return h(dataclasses.asdict(self))
def boundary(c,p):
    return ArchiveBoundary(c['native_raw_sha'],c['owner'],c['W'],c['ledger'],c['observed_boundary_tick'],p['key'],p['group'],p['arm'],p['phase'],p['parity_sha'],h(p))
def live_grant(*args,**kwargs):raise ValueError('archival witness is not a current Registry event, ReadLease or writer authorization')
def occurrence(c,e):
    return h([c['native_raw_sha'], c['owner'],e['row'],e['observation_sha'],e['key_sha'],e['admission_ledger_sha'],e['observation_start'],e['observation_end']])
def evidence_key(c,e):
    return dict(occurrence_pin=occurrence(c,e),raw_sha=e['raw_sha'],key_sha=e['key_sha'],parent_raw_sha=e['parent_raw_sha'],parent_byte_span=[e['parent_byte_start'],e['parent_byte_end']],parent_token_sites=e['parent_token_sites'],parent_selected_ids_sha=h(e['parent_selected_ids']),original_bpe_sha=h(e['actual_ids']),retained_bpe_sha=h(e['retained_ids']),observed_owner=c['owner'],observation_sha=e['observation_sha'],row=e['row'],original_observation_owner=e['original_observation_owner'],admission_ledger_sha=e['admission_ledger_sha'],registry_epoch=None)
def deduplicate_evidence(c,evidence):
    unique={}
    for e in evidence:
        k=occurrence(c,e);data=b(e)
        require(k not in unique or unique[k]==data,'conflicting copy of same historical occurrence')
        unique[k]=data
    return len(unique)
def bind(c,p,expected,events,relative):
    require(type(expected)is ArchiveBoundary and expected==boundary(c,p),'foreign/stale/crossed archived physical panel boundary')
    require(p['owner_after']==expected.owner and p['W_after']==expected.W and p['ledger_after']==expected.ledger and p['proof']['qualified'] is True,'actual archived read-only owner/ledger/W proof')
    f=tuple(relative.Frame(**x)for x in p['frames']);d=relative.descriptors(f,expected.clock,source_sha=p['source_sha'],authority=True)
    require(d==p['path'],'all exact physical descriptors; qualified archive evidence only')
    require(len(p['events'])==len(f) and all(f0.tick==r['tick'] and f0.input_sha==r['input']['sha256']and r['prep']is True and r['position']is None for f0,r in zip(f,p['events'])),'actual physical frame/input/tick joins')
    out=[];source_seen=set();allframes=set()
    for q,r in zip(f,p['events']):
        v=vector(r['input']);require(v.shape==(64,)and v.dtype==np.float32,'physical 64D input')
        for k in ('router','spikes','mesh','weights','final','winner'):vector(r[k])
        pin=h([expected.pin,q.tick,q.kind,q.input_sha]);require(pin not in allframes,'duplicate physical presentation');allframes.add(pin)
        o=None
        if q.kind=='zero_control':require(not np.count_nonzero(v),'actual zero input frame cannot be lexical source')
        else:
            require(q.identity in events,'missing historical occurrence')
            e=events[q.identity];require(e['group']==p['group'] and e['parent_source']==p['key']and e['parent_raw_sha']==p['source_sha'],'crossed source-group/event scope')
            o=occurrence(c,e)
            if q.kind=='source':
                require(q.input_sha==e['pole_sha'],'actual source frame matches admitted immutable pole');source_seen.add(q.identity)
            else:require(q.kind=='motor'and q.input_sha==p['proof']['motor'] and q.identity in source_seen,'actual derived motor not extra occurrence')
        out.append(dict(frame_pin=pin,tick=q.tick,kind=q.kind,role=q.role,input_sha=q.input_sha,source_occurrence=o,spikes_nonzero=bool(np.count_nonzero(vector(r['spikes']))),mesh_nonzero=bool(np.count_nonzero(vector(r['mesh']))),router_nonzero=bool(np.count_nonzero(vector(r['router'])))))
    require(len(source_seen)==2 and {events[x]['row']for x in source_seen}==set(p['proof']['source_rows'])and sorted(source_seen)==[next(q.identity for q in f if q.kind=='source'and q.role==r)for r in 'AB'],'exact previously admitted native row pair and stable diagnostic role identity')
    return dict(boundary_pin=expected.pin,phase=expected.phase,group=expected.group,arm=expected.arm,source_sha=p['source_sha'],descriptors=d,frames=out,observed_source_occurrences=[evidence_key(c,events[k])for k in sorted(source_seen)],source_presentations=sum(q.kind=='source'for q in f),distinct_existing_occurrences=2,new_lexical_occurrences=0,new_writer_grants=0,live_authority=False,registry_epoch=None)

def main():
    a=argparse.ArgumentParser();a.add_argument('p61',type=Path);a.add_argument('p72',type=Path);a.add_argument('--catalog',type=Path,required=True);a.add_argument('--native61',type=Path);a.add_argument('--native72',type=Path);a.add_argument('--out',type=Path,required=True);z=a.parse_args()
    require(bool(z.native61)==bool(z.native72),'both immutable native streams required for fresh extraction')
    if z.native61:
        cs=[extract_raw(z.native61,3669),extract_raw(z.native72,6101)];z.catalog.write_text(json.dumps(cs,sort_keys=True,indent=2,allow_nan=False)+'\n')
    else:cs=json.loads(z.catalog.read_text())
    require(sha(z.catalog.read_bytes())==CATALOG_SHA,'exact finalized native source catalog pin')
    require(len(cs)==2,'two independent source catalogs')
    sys.path.insert(0,str(z.p61.resolve()));import relative_path
    reports=[];owners=[]
    for path,seed,c in zip((z.p61,z.p72),(3669,6101),cs):
        p=load(path,seed);events=verify_catalog(c,p,seed);owners.append((c,events));panels=[]
        for q in p['panels']:panels.append(bind(c,q,boundary(c,q),events,relative_path))
        require(len({x['boundary_pin']for x in panels})==84,'exact historical panel scope, no duplicate panel')
        reports.append(dict(seed=seed,owner=c['owner'],archived_panels=panels,unique_event_occurrences=len(events),duplicate_evidence_unique_count=deduplicate_evidence(c,list(events.values())*2)))
    c,d=owners;pair=[]
    require(c[0]['owner']!=d[0]['owner'] and c[1].keys()==d[1].keys(),'independent owners with same exact source content keys')
    for key in sorted(c[1]):
        u,v=evidence_key(c[0],c[1][key]),evidence_key(d[0],d[1][key]);same_content=all(u[k]==v[k]for k in ('raw_sha','key_sha','parent_raw_sha','parent_byte_span','parent_token_sites','parent_selected_ids_sha','original_bpe_sha','retained_bpe_sha'))
        require(same_content and u['occurrence_pin']!=v['occurrence_pin'],'same content across owners must not collapse distinct recorded occurrence')
        pair.append(dict(key=key,same_content=same_content,recorded_occurrences=[u['occurrence_pin'],v['occurrence_pin']],duplicate=False))
    result=dict(scope='archive-only typed join; no actual new event, live registry authority, fact or write',source_catalog_sha=sha(z.catalog.read_bytes()),owners=reports,cross_owner_same_content=pair,release=False)
    z.out.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
