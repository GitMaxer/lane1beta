import sys,json,hashlib,zipfile,importlib,pathlib,math,collections
n=int(sys.argv[1]);W=pathlib.Path(__file__).resolve().parents[3];dirs={28:'reachability_rank_transport',29:'paired_microprobe_navigation',30:'target_relative_evidence',31:'evidence_conditioned_residual'};D=W/'experiments/knowledge_core_unification'/dirs[n];sys.path.insert(0,str(D));mod=importlib.import_module('experiment'+str(n));artifact={28:(18237800328,52741077011,'19d967599a5292b2d60b2f2fd95be22edec8767160589367787349b92d7fc18c'),29:(18238920371,52743811138,'b42fffdec9d7d17f07b58159f6599fbaf871750b51c59fd5cec87d44ef9a8967'),30:(18239107774,52746432379,'23e6447819ef34f9aad2f4436761e4cff9a1044fd3a5021ab9f3b17616d2d346'),31:(18241110980,52749024723,'d85469a77967abafedb10dcd105e0596f6329d03421a6f39cd1ecd31157ecb94')}[n];p=pathlib.Path(sys.argv[2]);assert hashlib.sha256(p.read_bytes()).hexdigest()==artifact[2];
with zipfile.ZipFile(p)as z:raw=json.loads(z.read(f'rfc{n}-native.json'));expected=json.loads(z.read(f'rfc{n}-native-verified.json'))
a=mod.verify(raw);del raw
out=dict(scope='independent actual archived native receipt verification; no new native run, no promotion',rfc=n,artifact_id=artifact[0],workflow_run=artifact[1],archive_sha256=artifact[2],arms=a['arms'],ticks=a['ticks'],decision=a.get('decision'),summary=a.get('summary'),exact_report=a==expected,exact_summary=a.get('summary')==expected.get('summary'),exact_decision=a.get('decision')==expected.get('decision'),shadow=a.get('shadow'))
counts=collections.Counter();max_abs=0.;examples=[]
def diff(a,b,p=''):
 global max_abs
 if type(a)==dict and type(b)==dict:
  for k in sorted(set(a)|set(b)):
   if k not in a or k not in b:counts['key_diff']+=1
   else:diff(a[k],b[k],p+'/'+k)
 elif type(a)==list and type(b)==list and len(a)==len(b):
  for i,(x,y)in enumerate(zip(a,b)):diff(x,y,p+'/'+str(i))
 elif a!=b:
  kind='numeric' if type(a)in (float,int)and type(b)in (float,int)else 'derived_hash' if type(a)==str and type(b)==str and len(a)==len(b)==64 and all(c in '0123456789abcdef'for c in a+b)else 'other';counts[kind]+=1
  if kind=='numeric':max_abs=max(max_abs,abs(a-b))
  elif kind=='other'and len(examples)<10:examples.append([p,str(a)[:200],str(b)[:200]])
diff(a,expected);out.update(differences=dict(counts),max_numeric_abs=max_abs,other_examples=examples)
# Compact result only; full raw and reports remain pinned in original artifacts. Decision gate never silently upgraded.
pathlib.Path(sys.argv[3]).write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n');print({k:v for k,v in out.items()if k not in ('summary','shadow')},flush=True)
