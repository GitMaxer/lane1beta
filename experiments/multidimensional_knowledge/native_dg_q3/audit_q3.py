"""Independent streaming actual native Q3 receipt audit, no runtime writes."""
import argparse,base64,gzip,hashlib,json,collections
from pathlib import Path
import numpy as np
def sha(x):return hashlib.sha256(x).hexdigest()
def decode(x):
 b=base64.b64decode(x['b64'],validate=True);assert sha(b)==x['sha256'];a=np.frombuffer(b,dtype=np.float32).reshape(x['shape'])
 assert x['dtype']=='torch.float32' and np.all(np.isfinite(a));return a.ravel()
def digest_path(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def run(raw,summary):
 s=json.loads(summary.read_text());assert digest_path(raw)==s['raw_sha256'];expected={(m['seed'],m['device']):m for m in s['components']}
 stages=collections.Counter();cpu={};current=None;counts={};targets={};pair=[0,0.,0];comps=[];last=None
 decoded=rankchecks=projectionchecks=0;rows=0;decomp=hashlib.sha256();raw_conf=collections.defaultdict(set)
 with gzip.open(raw,'rb')as f:
  for l in f:
   decomp.update(l);r=json.loads(l);rows+=1;st=r['stage'];stages[st]+=1;last=r
   if 'seed'in r:
    k=(r['seed'],r['device'])
    if k!=current:
     assert current is None or prev=='terminal_component';current=k;counts=collections.defaultdict(lambda:[0]*9);targets={};pair=[0,0.,0];raw_conf=collections.defaultdict(set)
   prev=st
   if 'actual' in r:
    a=r['actual'];v={name:decode(a[name])for name in ('raw','actual_grid','ec','drive','projection')};decoded+=5
    assert np.count_nonzero(v['raw'])==5;idx=np.argsort(-v['drive'],kind='stable')
    assert set(idx[:5])==set(a['dg']);assert abs(float(v['drive'][idx[4]]-v['drive'][idx[5]])-a['margin5_6'])<=1e-7;rankchecks+=1
    assert abs(float(np.linalg.norm(v['ec']))-a['reference_ec_norm'])<=2e-5
    ck=(r['seed'],st,r['id'],r['route'],r.get('kind',''),r.get('method',''))
    if r['device']=='cpu':cpu[ck]=(tuple(a['dg']),v['projection'].copy())
    else:
     x,p=cpu.pop(ck);eq=tuple(a['dg'])==x;d=float(np.max(np.abs(v['projection']-p)))
     pair[0]+=int(eq);pair[1]=max(pair[1],d);pair[2]+=1
    if st=='target':targets[(r['id'],r['route'])]=(v['raw'].copy(),tuple(a['dg']),v['projection'].copy())
    if st=='eval':
     cr,cd,cp=targets[r['id'],r['route']];re=np.array_equal(v['raw'],cr);de=tuple(a['dg'])==cd
     assert re==r['raw_exact'] and de==r['dg_exact']
     assert abs(float(np.linalg.norm(v['projection']-cp))-r['projection_l2'])<=1e-6;projectionchecks+=1
     if de:assert np.array_equal(v['projection'],cp)
     kind=r['kind'];group=r['group'];route=r['route'];method=r['method'];ident=r['identity'];accept=ident['accept'];winner=ident['winner'];ct=counts['|'.join((group,kind,route,method))]
     ct[0]+=1;ct[1]+=int(re);ct[2]+=int(de);ct[3]+=len(set(a['dg'])&set(cd));ct[4]+=int(accept and winner==r['id']);ct[5]+=int(accept and group=='held');ct[6]+=int(kind=='clean'and re);ct[7]+=int(kind=='clean'and de);ct[8]+=int(re and not accept and group=='held')
     if group=='held' and kind!='clean' and route=='grid' and method=='observed':raw_conf[tuple(r['observed_raw'])].add(tuple(np.flatnonzero(cr)))
   if st=='terminal_component':
    assert r==expected[current] and r['component_exact'] and r['counts']==dict(counts)
    assert sum(len(v)>1 for v in raw_conf.values())==r['held_raw_conflicts']
    if r['device']=='cuda':assert pair[0]==r['paired_cpu']['same'] and pair[2]==r['paired_cpu']['n'] and abs(pair[1]-r['max_projection_abs'])<1e-8
    comps.append({'seed':r['seed'],'device':r['device'],'pair':pair,'signals':dict(r['detached_signal']),'component_exact':r['component_exact']})
 assert last['status']=='PASS' and last['components']==len(comps)==8 and last['rows_before_terminal']==rows-1 and not cpu
 return {'raw_sha256':s['raw_sha256'],'decompressed_sha256':decomp.hexdigest(),'rows':rows,'stages':dict(stages),'actual_response_receipts':rankchecks,'decoded_tensor_sha_verified':decoded,'projection_checks':projectionchecks,
 'components':len(comps),'gpu_paired_dg_equal':sum(m['pair'][0]for m in comps),'gpu_paired_rows':sum(m['pair'][2]for m in comps),'max_pair_projection_abs':max(m['pair'][1]for m in comps),
 'all_component_exact':all(m['component_exact']for m in comps),'detached_signal_gates':dict(collections.Counter(v['gate']for m in comps for v in m['signals'].values())),'terminal':last}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('summary',type=Path);a=p.parse_args();print(json.dumps(run(a.raw,a.summary),sort_keys=True,indent=2))
