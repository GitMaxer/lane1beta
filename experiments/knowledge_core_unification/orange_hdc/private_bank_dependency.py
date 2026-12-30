"""Historical exact private bank dependencies; current detached requalification only."""
from dataclasses import dataclass
import hashlib,json
from native_flat_scope import require
def sha(x):return hashlib.sha256(x).hexdigest()
def hexd(x):return type(x)is str and len(x)==64 and all(c in '0123456789abcdef'for c in x)
@dataclass(frozen=True)
class Dependency:
    key:str;source:str;revision:int;raw_sha:str;fact_digest:str
@dataclass(frozen=True)
class Snapshot:
    report_sha:str;ledger_sha:str;phase:str;W_sha:str;dependencies:tuple
def build(raw,ledger_manifest):
    h=sha(raw);x=json.loads(raw);require(h==ledger_manifest['source_sha'] and x['status']=='complete'and x['root_restored']and not x.get('failure'),'exact completed archived native report and credit ledger')
    a=x['B_arms']['source_synaptic_bank'];require(a['ticks_matched'] and a['repeat_exact'] and a['fork_restored']==x['fork_root'],'exact actual private fork')
    require([(l['wave'],l['sid'])for l in a['lessons']]==[(w,s)for w in range(1,x['b_waves']+1)for s in x['B']],'complete declared B source teacher lessons')
    dependencies={};snaps=[]
    for i,l in enumerate(a['lessons']):
      w=l['bank_write'];d=Dependency(w['key'],w['source'],w['revision'],w['raw_sha'],w['fact_digest'])
      require(d.key==x['new_identity'] and d.source==l['sid'] and type(d.revision)is int and d.revision>=0 and hexd(d.raw_sha)and hexd(d.fact_digest)and l['base_W']==a['base_W'],'exact private source identifier and evidence')
      require(d.source not in dependencies or dependencies[d.source]==d,'source dependency changed during archived bank generation')
      dependencies[d.source]=d
      if i in (len(x['B'])-1,len(a['lessons'])-1):
        phase='B1'if i==len(x['B'])-1 else'B3';p=a['observed_score_crossover'][phase+'_W_pins']['new']
        require(p==w['after_W']==ledger_manifest[phase+'_sha'],'exact private phase W commitment')
        snaps.append(Snapshot(h,ledger_manifest['archive_sha'],phase,p,tuple(dependencies[s]for s in sorted(dependencies))))
    require(len(snaps)==2,'complete two private archived phases');return tuple(snaps)
def snapshot_pin(snap):
    require(type(snap)is Snapshot and all(type(d)is Dependency for d in snap.dependencies)and bool(snap.dependencies)and len({d.source for d in snap.dependencies})==len(snap.dependencies)and tuple(d.source for d in snap.dependencies)==tuple(sorted(d.source for d in snap.dependencies)),'canonical complete ordered dependency set')
    data=[snap.report_sha,snap.ledger_sha,snap.phase,snap.W_sha,[[d.key,d.source,d.revision,d.raw_sha,d.fact_digest]for d in snap.dependencies]]
    return sha(b'orange.private-bank-dependencies.v1\0'+json.dumps(data,ensure_ascii=True,separators=(',',':')).encode())
def requalify(snap,qreg,facts,queries,expected_pin):
    require(hexd(expected_pin)and snapshot_pin(snap)==expected_pin,'externally pinned complete private dependency set')
    require(type(snap)is Snapshot and all(type(d)is Dependency for d in snap.dependencies) and bool(snap.dependencies)and len({d.source for d in snap.dependencies})==len(snap.dependencies),'canonical private dependency set')
    rows=[]
    for d in snap.dependencies:
      z=queries.get(d.source)
      status='unknown_source'
      if z is not None:
        a,b,op=z;f=None
        if a.source_id!=d.source or a.revision!=d.revision or sha(a.raw)!=d.raw_sha:status='changed_source'
        else:
          try:
            status,f=facts.qualify(qreg,a,b,op)
            if status=='QUALIFIED' and f is not None:
              status='current_exact' if f.evidence_digest==d.fact_digest and facts.current(f,qreg,a,b,op) else'changed_evidence'
          except (ValueError,RuntimeError,LookupError,AttributeError):status='refused_source'
          finally:
            if f is not None:facts.release(f)
      rows.append(dict(source=d.source,status=status))
    return dict(phase=snap.phase,W_sha=snap.W_sha,snapshot_pin=expected_pin,all_current=all(z['status']=='current_exact'for z in rows),rows=rows,no_native_restore=True,shared_A_not_qualified=True)
