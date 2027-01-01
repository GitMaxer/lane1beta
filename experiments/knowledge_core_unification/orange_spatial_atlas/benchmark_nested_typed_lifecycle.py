"""A81: source-staged category activation, width growth, local correction
and cold verification on actual OEWN observation records. Source edits
are benchmark visibility mutations, NOT changes claimed by WordNet.
"""
import argparse,json,subprocess,tempfile,time,sys
from pathlib import Path
from dataclasses import replace
import numpy as np
from .benchmark_typed_neighborhood_atlas import source,groups
from .benchmark_hierarchical_atlas import PIN
from .nested_typed_geometry import TypedWitness,NestedTypedGeometry,create,verify,revise,extend

def W(identity,epoch,g):
    return TypedWitness('OEWN2025',identity,epoch,PIN,tuple((int(r),tuple(sorted(map(int,v))))for r,v in sorted(g.items())if v))
def ref(w):return dict(scope=w.scope,identity=w.identity,epoch=w.epoch,archive_pin=w.archive_pin,observations=w.observations)
def check_ref(row):
    x=row['witness'];x['observations']=tuple((r,tuple(ts))for r,ts in x['observations'])
    w=TypedWitness(**x);c=NestedTypedGeometry.parse(bytes.fromhex(row['wire']))
    assert verify(c,w);return c.geometry_pin
def refuse(fn):
    try:fn()
    except ValueError:return 1
    raise AssertionError('unsafe acceptance')

def run(seed,ids,edges):
    g=groups(edges);rng=np.random.default_rng(seed)
    eligible=sorted(h for h,z in g.items()if 3<=len(z)<=24);sample=rng.choice(eligible,64,replace=False)
    count=dict(charts=0,base_prefix=0,extension_prefix=0,local_repair=0,tombstone_exact=0,protected_real_coordinates=0,
        stale_refused=0,forged_refused=0,new_role_fixed_width_refused=0,cold_verifications=0)
    bytes_=[];ts=[];cold=[]
    for h in sample:
        allr=g[int(h)];roles=sorted(allr);newrole=int(rng.choice(roles));oldrole=int(rng.choice([r for r in roles if r!=newrole]))
        initial={r:set(v)for r,v in allr.items()if r!=newrole}
        identity=ids[int(h)] if isinstance(ids,list)else str(h)
        a=W(identity,0,initial);b=W(identity,1,allr);t0=time.perf_counter()
        x=create(a,seed);count['new_role_fixed_width_refused']+=refuse(lambda:revise(x,a,b,newrole))
        y=extend(x,a,b);z=extend(y,b)
        assert y.prefix(64)==x.payload;assert z.prefix(256)==y.payload
        count['base_prefix']+=1;count['extension_prefix']+=1
        count['stale_refused']+=refuse(lambda:verify(z,a))
        # Remove actual observed endpoints in selected role, preserving
        # chart addresses and every unrelated role byte.
        revision={r:set(v)for r,v in allr.items()};revision[oldrole].remove(max(revision[oldrole]))
        u=W(identity,2,revision);p=revise(z,b,u,oldrole);assert p.layout==z.layout
        for r,spans in z.layout:
            if r==oldrole:continue
            assert p.role_geometry(r)==z.role_geometry(r);count['protected_real_coordinates']+=sum(2*(j-i)for i,j in spans)
        count['stale_refused']+=refuse(lambda:verify(z,u))
        # Complete tombstone even if first deletion already emptied role.
        if revision[oldrole]:
            revision[oldrole]=set();v=W(identity,3,revision);q=revise(p,u,v,oldrole)
        else:v=u;q=p
        assert all(not np.frombuffer(s,dtype='<c8').any()for s in q.role_geometry(oldrole));count['tombstone_exact']+=1
        last=W(identity,v.epoch+1,allr);restored=revise(q,v,last,oldrole)
        assert restored.payload==z.payload;assert restored.chart_pin==z.chart_pin;count['local_repair']+=1
        assert verify(NestedTypedGeometry.parse(restored.wire()),last)
        forged=replace(restored,payload=b'\0'*len(restored.payload))
        count['forged_refused']+=refuse(lambda:verify(forged,last))
        count['stale_refused']+=refuse(lambda:verify(restored,v))
        count['charts']+=1;bytes_.append(len(restored.wire()));ts.append(time.perf_counter()-t0)
        cold.append(dict(witness=ref(last),wire=restored.wire().hex(),pin=restored.geometry_pin))
    # Cold process receives current witness + derived wire only, no table
    # or cached state. Both verifier and sender run the same code version.
    with tempfile.TemporaryDirectory()as d:
        path=Path(d)/'bundle.json';path.write_text(json.dumps(cold));t0=time.perf_counter()
        out=subprocess.check_output([sys.executable,'-m',__package__+'.benchmark_nested_typed_lifecycle','--verify-bundle',str(path)],text=True)
        elapsed=time.perf_counter()-t0;result=json.loads(out)
        assert result==[r['pin']for r in cold];count['cold_verifications']=len(result)
    return dict(seed=seed,eligible=len(eligible),count=count,median_wire_bytes=float(np.median(bytes_)),min_wire_bytes=min(bytes_),max_wire_bytes=max(bytes_),median_local_sequence_ms=1000*float(np.median(ts)),cold_seconds=elapsed)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--xml',type=Path);p.add_argument('--verify-bundle',type=Path);a=p.parse_args()
    if a.verify_bundle:
        print(json.dumps([check_ref(x)for x in json.loads(a.verify_bundle.read_text())]));sys.exit(0)
    ids,rels,edges=source(a.xml);out=[]
    for seed in (13301,13302,13303):
        out.append(run(seed,ids,edges));print(out[-1],flush=True)
        Path(__file__).with_name('A81_RESULTS.json').write_text(json.dumps(dict(scope='Actual OEWN observations, benchmark staged visibility/role deletion/restore, source-qualified geometry bytes and cold verification independent of cleanup; no authority or native execution',archive=PIN,source='https://en-word.net/static/english-wordnet-2025.xml.gz',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
