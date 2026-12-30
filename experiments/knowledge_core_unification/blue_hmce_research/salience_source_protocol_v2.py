#!/usr/bin/env python3
"""V2 compact exact V9 FIT/CAL/held source-only salience panel."""
from source_protocol_common import *
import argparse,sys
from collections import Counter,defaultdict
HERE=Path(__file__).parent;sys.path.insert(0,str(HERE.parent/'blue_hmce_engineering'));import crossed_panel as cp
from salience_v9 import factor_values, TARGET_FACTORS, PROTECTED_FACTORS
NAMES=(('Martha','Peter'),('Helen','James'),('Sarah','Daniel'),('Laura','Henry'),('Ruth','Paul'),('Grace','David'),('Anna','Thomas'),('Alice','Michael'))
M0=(3,7,9,12,4,8,11,17);M1=(6,10,13,5,9,15,2,14);NEW=(12,16,5,19,15,3,18,6)
C0=('metal','wood','stone','cloth','metal','wood','stone','cloth');C1=('cloth','stone','wood','metal','cloth','stone','wood','metal')
AXES=('ref','mass','orientation','template','query','context','categorical','alias')
ALIASES=('Mira','Philip','Sharon','Darren','Ruby','Patrick','Anne','Mason')
EXPECT={'ref':'identity_set','mass':'quantitative',**{k:k for k in AXES[2:]}}
SPLITS=('fit','cal','heldout')
def render(group,axis='base'):
    names=list(NAMES[group]);refs=[f'R{20+3*group:02d}',f'R{22+3*group:02d}'];mass=[M0[group],M1[group]];target=group%2;category=[C0[group],C1[group]]
    if axis=='ref':refs[target]=f'R{21+3*group:02d}'
    require(refs[0]<refs[1],'base and changed literal refs keep canonical order')
    if axis=='mass':mass[target]=NEW[group]
    if axis=='categorical':category[target]='glass'
    if axis=='alias':names[target]=ALIASES[group]
    objs=[f'{names[i]} ref {refs[i]} mass {mass[i]} tags {category[i]} {("smooth","rough")[i]}'for i in (0,1)]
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
    return dict(source_id='salience-v2-'+sha(raw)[:32],group=group,split='fit'if group<2 else'cal'if group<4 else'heldout',axis=axis,raw=raw.decode(),raw_sha=sha(raw),bpe=b,spans=ss,roles=tuple(p.grammatical_role for p in f.participants),source_ref_set=sorted(p.identity.text(raw)for p in f.participants))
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
            alt=d[axis];field=one_span_edit(base,alt,{'ref':'ref','mass':'mass','categorical':'kind','alias':'name'}[axis])if axis in ('ref','mass','categorical','alias')else None
            bf=factor_values(base['raw'].encode());af=factor_values(alt['raw'].encode())
            diff=sorted(k for k in bf if bf[k]!=af[k])
            require(diff==[EXPECT[axis]],'actual V9 exact one-factor change '+axis)
            if axis=='ref':
                require(bf['orientation']==af['orientation'] and len(set(bf['identity_set'])^set(af['identity_set']))==2,'single ref replacement with canonical ordering preserved')
            p.append(dict(split=base['split'],group=g,axis=axis,v9_factor=EXPECT[axis],base=base['source_id'],altered=alt['source_id'],field=field,parsed_factor_diff=diff))
    groups={s:{r['group']for r in rows if r['split']==s}for s in SPLITS};refs={s:{x for r in rows if r['split']==s for x in r['source_ref_set']}for s in groups}
    for a,b in (('fit','cal'),('fit','heldout'),('cal','heldout')):
        require(not(groups[a]&groups[b])and not(refs[a]&refs[b]),'independent ref/source families')
    require(len(rows)==72 and len({r['source_id']for r in rows})==72 and len({tuple(r['bpe']['ids'])for r in rows})==72,'72 exact distinct source/BPE rows')
    C=Counter((r['split'],r['axis'])for r in p);require(all(C[s,a]==len(groups[s])for s in groups for a in AXES),'every axis in every independent source group')
    # Reproduce V9 _pairs exact candidate enumeration and deterministic greedy
    # source-disjoint selection; independently count true family groups, not
    # merely changed identity sets that share one reference.
    v9_inventory={}
    for split in SPLITS:
        rr=[r for r in rows if r['split']==split];vv=[factor_values(r['raw'].encode())for r in rr];pool=defaultdict(list)
        for i,a in enumerate(rr):
            for j in range(i+1,len(rr)):
                delta=[k for k in vv[i]if vv[i][k]!=vv[j][k]]
                if len(delta)==1:pool[delta[0]].append((a,rr[j],vv[i]['identity_set'],vv[j]['identity_set']))
        out={}
        for factor in (*TARGET_FACTORS,*PROTECTED_FACTORS):
            ps=pool[factor];used=set();sel=[]
            for a,b,ga,gb in sorted(ps,key=lambda p:(tuple(sorted({p[2],p[3]})),p[0]['source_id'],p[1]['source_id'])):
                if a['source_id']in used or b['source_id']in used:continue
                used.update((a['source_id'],b['source_id']));sel.append((a,b,ga,gb))
            families={r['group']for a,b,_,_ in sel for r in (a,b)};identity_groups={q for _,_,ga,gb in sel for q in (ga,gb)}
            require(len(sel)>=len(groups[split])and families==groups[split]and len(identity_groups)>=len(groups[split]),'V9 measured source-only pair coverage '+split+'/'+factor)
            out[factor]=dict(candidate_pairs=len(ps),selected_pairs=len(sel),independent_families=sorted(families),v9_identity_groups=sorted(identity_groups),pairs=[dict(left=a['source_id'],right=b['source_id'],left_group=a['group'],right_group=b['group'],left_identity_set=ga,right_identity_set=gb)for a,b,ga,gb in sel])
        v9_inventory[split]=out
    return dict(groups={s:sorted(z)for s,z in groups.items()},refs={s:sorted(x)for s,x in refs.items()},pairs=p,coverage={s:{a:C[s,a]for a in AXES}for s in groups},v9_exact_pair_inventory=v9_inventory)
def main():
    p=argparse.ArgumentParser();p.add_argument('--vocab',required=True,type=Path);p.add_argument('--merges',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();b=OfflineBPE(a.vocab,a.merges);rows=[source_row(g,z,b)for g in range(8)for z in ('base',*AXES)];cert=certificate(rows);import salience_v9
    a.out.write_text(canonical(dict(scope='prospective source-only V2 exact V9 FIT/CAL/held protocol; original frozen; no native owner, no teacher/physical result; offline expected BPE must match actual native',pins={**b.pins,'v9_factor_values_source_file_sha':sha(Path(salience_v9.__file__).read_bytes())},rows=rows,certificate=cert))+'\n');print(len(rows),cert['coverage']);print({s:{f:(v['candidate_pairs'],v['selected_pairs'],len(v['independent_families']))for f,v in z.items()}for s,z in cert['v9_exact_pair_inventory'].items()})
if __name__=='__main__':main()
