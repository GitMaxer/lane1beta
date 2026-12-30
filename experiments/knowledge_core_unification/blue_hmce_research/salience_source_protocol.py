#!/usr/bin/env python3
"""Fresh compact single-event typed salience CAL/held source-only panel."""
from source_protocol_common import *
import argparse,sys
from collections import Counter,defaultdict
HERE=Path(__file__).parent;sys.path.insert(0,str(HERE.parent/'blue_hmce_engineering'));import crossed_panel as cp
NAMES=(('Martha','Peter'),('Helen','James'),('Sarah','Daniel'),('Laura','Henry'),('Ruth','Paul'),('Grace','David'),('Anna','Thomas'),('Alice','Michael'))
M0=(3,7,9,12,4,8,11,17);M1=(6,10,13,5,9,15,2,14);NEW=(12,16,5,19,15,3,18,6)
C0=('metal','wood','stone','cloth','metal','wood','stone','cloth');C1=('cloth','stone','wood','metal','cloth','stone','wood','metal')
AXES=('ref','mass','orientation','template','query','context')
def render(group,axis='base'):
    names=NAMES[group];refs=[f'R{20+3*group:02d}',f'R{21+3*group:02d}'];mass=[M0[group],M1[group]];target=group%2
    if axis=='ref':refs[target]=f'R{22+3*group:02d}'
    if axis=='mass':mass[target]=NEW[group]
    objs=[f'{names[i]} ref {refs[i]} mass {mass[i]} tags {(C0[group],C1[group])[i]} {("smooth","rough")[i]}'for i in (0,1)]
    if axis=='orientation':objs=objs[::-1]
    ctx='Dawn'if group%2==0 else'Night'
    if axis=='context':ctx='Night'if ctx=='Dawn'else'Dawn'
    template=group%2
    if axis=='template':template=1-template
    query='sender'if group%2==0 else'recipient'
    if axis=='query':query='recipient'if query=='sender'else'sender'
    body=f'{objs[0]} sent a parcel to {objs[1]}.'if template==0 else f'{objs[1]} received a parcel from {objs[0]}.'
    return f'{ctx} file: {body} Report the {query} badge color.'.encode()
def source_row(group,axis,bpe):
    raw=render(group,axis);f=cp.parse(raw);require(f is not None,'full literal grammar')
    b=bpe.encode(raw);ss={}
    def add(key,a,z):ss[key]=bpe.span(raw,b,a,z)
    for i,p in enumerate(f.participants):
        prefix=f'participant{i}.{p.grammatical_role}'
        for key,z in [('name',p.name),('ref',p.identity),('mass',p.measurement),('kind',p.kind),('texture',p.texture),('role',p.role_marker)]:add(prefix+'.'+key,z.start,z.end)
        a=p.identity.start;z=p.identity.end;require(raw[a-5:a]==b' ref 'and raw[a:a+1]==b'R','exact ref marker/prefix')
        add(prefix+'.ref_marker',a-4,a-1);add(prefix+'.ref_prefix',a,a+1);add(prefix+'.ref_digits',a+1,z)
        a=p.measurement.start;require(raw[a-6:a]==b' mass ','exact mass marker');add(prefix+'.mass_marker',a-5,a-1);add(prefix+'.mass_value',a,p.measurement.end)
        positions=[set(ss[prefix+'.'+k]['sites'])for k in ('ref_marker','ref_prefix','ref_digits','mass_marker','mass_value')]
        require(all(not(positions[i]&positions[j])for i in range(len(positions))for j in range(i+1,len(positions))),'exact donor/value occurrence positions disjoint')
    for key,z in [('context',f.situation),('query',f.query_marker),('question',f.question)]:add(key,z.start,z.end)
    return dict(source_id='salience-'+sha(raw)[:32],group=group,split='cal'if group<4 else'heldout',axis=axis,raw=raw.decode(),raw_sha=sha(raw),bpe=b,spans=ss,roles=tuple(p.grammatical_role for p in f.participants),source_ref_set=sorted(p.identity.text(raw)for p in f.participants))
def one_span_edit(base,other,kind):
    a=base['raw'].encode();b=other['raw'].encode();x=base['spans'];y=other['spans'];changed=[]
    for k in x:
        if k.endswith('.'+kind)and x[k]['literal']!=y[k]['literal']:changed.append(k)
    require(len(changed)==1,'one literal ref/mass field');k=changed[0];l,r=x[k]['start'],x[k]['end'];v=y[k]['literal'].encode();require(a[:l]+v+a[r:]==b,'exact single-byte-span replacement');return k
def certificate(rows):
    by=defaultdict(list)
    for r in rows:by[r['group']].append(r)
    p=[]
    for g,z in sorted(by.items()):
        d={r['axis']:r for r in z};base=d['base']
        for axis in AXES:
            alt=d[axis];field=one_span_edit(base,alt,axis)if axis in ('ref','mass')else None
            b=cp.parse(base['raw'].encode());a=cp.parse(alt['raw'].encode())
            # Other factors exact on literal source evidence, with rank-order caveat for new ref.
            bf={x.name:x.value(base['raw'].encode())for x in cp.factors(base['raw'].encode())};af={x.name:x.value(alt['raw'].encode())for x in cp.factors(alt['raw'].encode())}
            diff=sorted(k for k in bf if bf[k]!=af[k])
            if axis not in ('ref','mass'):require(diff==[axis],'exact one-factor nuisance pair')
            p.append(dict(split=base['split'],group=g,axis=axis,base=base['source_id'],altered=alt['source_id'],field=field,parsed_factor_diff=diff))
    groups={s:{r['group']for r in rows if r['split']==s}for s in ('cal','heldout')};refs={s:{x for r in rows if r['split']==s for x in r['source_ref_set']}for s in groups};require(not(groups['cal']&groups['heldout'])and not(refs['cal']&refs['heldout']),'independent ref/source families')
    require(len(rows)==56 and len({r['source_id']for r in rows})==56 and len({tuple(r['bpe']['ids'])for r in rows})==56,'56 exact distinct source/BPE rows')
    C=Counter((r['split'],r['axis'])for r in p);require(all(C[s,a]==4 for s in groups for a in AXES),'4 source group pairs per split each factor')
    return dict(groups={s:sorted(z)for s,z in groups.items()},refs={s:sorted(x)for s,x in refs.items()},pairs=p,coverage={s:{a:C[s,a]for a in AXES}for s in groups})
def main():
    p=argparse.ArgumentParser();p.add_argument('--vocab',required=True,type=Path);p.add_argument('--merges',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();b=OfflineBPE(a.vocab,a.merges);rows=[source_row(g,z,b)for g in range(8)for z in ('base',*AXES)];cert=certificate(rows);a.out.write_text(canonical(dict(scope='prospective source-only salience differential protocol; offline expected BPE must be verified by native owner; no teacher/owner/physical result',pins=b.pins,rows=rows,certificate=cert))+'\n');print(len(rows),cert['coverage'])
if __name__=='__main__':main()
