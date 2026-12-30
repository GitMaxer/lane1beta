"""V2 exact source/mechanical V9 API verification; synthetic fixture, no owner."""
from source_protocol_common import *
import argparse,ast,sys
from types import SimpleNamespace
HERE=Path(__file__).parent;sys.path.insert(0,str(HERE.parent/'blue_hmce_engineering'))
from salience_v9 import SalienceV9,groups
from salience_marker_v9 import marker_groups
from salience_fixture_v9 import Fixture

def static_stop():
    tree=ast.parse((REPO/'ziwago/organism/flat.py').read_text())
    matches=[n.value for n in ast.walk(tree)if isinstance(n,ast.AnnAssign)and isinstance(n.target,ast.Name)and n.target.id=='CONTENT_STOP']
    require(len(matches)==1 and isinstance(matches[0],ast.Call)and matches[0].func.id=='frozenset','pinned literal CONTENT_STOP')
    return ast.literal_eval(matches[0].args[0])
def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    d=json.loads(a.source.read_text());w=Fixture(REPO,a.assets,seed=3991,law='informative');models={pt:SalienceV9()for pt in ('primary','fallback')};stop=static_stop();counts={}
    for pt,minimum in [('primary',3),('fallback',4)]:
        out=[]
        for r in d['rows']:
            raw=r['raw'].encode();s=SimpleNamespace(raw=raw,source_id=r['source_id'],revision=0,split=r['split']);ids,pieces=w.tokenize(raw)
            require(list(ids)==r['bpe']['ids'],'actual V9 fixture BPE receipt exact')
            # Static expected G8 primary/fallback selection + all protected ref/mass
            # sites; native owner must separately authenticate actual retained sites.
            stock=[i for i,piece in enumerate(pieces)if len(piece.decode('utf-8','strict').strip(" .,!?;:'()[]{}"+chr(34)))>=minimum and piece.decode('utf-8','strict').strip(" .,!?;:'()[]{}"+chr(34)).lower()not in stop]
            protected={i for k,v in r['spans'].items()if k.endswith(('.ref','.mass'))for i in v['sites']};ret=sorted(set(stock)|protected);wr=w.receipt(s,retained=ret)
            gs=groups(wr);ms=marker_groups(wr);require(len(gs)==8,'both participant exact ref/mass/kind/texture groups')
            for g in gs:
                prefix=f'participant{g.participant}.'+r['roles'][g.participant]+'.'
                sp=r['spans'][prefix+g.field];require(list(g.full_indices)==sp['sites']and list(g.span)==[sp['start'],sp['end']],'V9 field occurrence exact')
            for g in ms:
                prefix=f'participant{g.participant}.'+r['roles'][g.participant]+'.';kind='ref_digits'if g.field=='ref_value'else g.field
                sp=r['spans'][prefix+kind];require(list(g.full_indices)==sp['sites']and list(g.span)==[sp['start'],sp['end']],'V9 marker donor/value occurrence exact')
            if r['split']in ('fit','cal'):models[pt].observe(wr)
            out.append(dict(source=r['source_id'],split=r['split'],stock_count=len(stock),retained_count=len(ret),protected_count=len(protected),v9_groups=len(gs),marker_groups=len(ms),ref_markers=sum(g.field=='ref_marker'for g in ms),receipt_sha=wr.digest))
        actual={}
        for split in ('fit','cal'):
            by=models[pt]._pairs(split);actual[split]={}
            for factor,z in by.items():
                pairs=[(x.source_id,y.source_id)for x,y,_,_ in z]
                exp=[(q['left'],q['right'])for q in d['certificate']['v9_exact_pair_inventory'][split][factor]['pairs']]
                require(pairs==exp,'actual V9 _pairs equals frozen source certificate '+pt+'/'+split+'/'+factor)
                actual[split][factor]=len(pairs)
        counts[pt]=dict(rows=len(out),all_typed_groups=all(x['v9_groups']==8 for x in out),ref_marker_counts=sorted({x['ref_markers']for x in out}),marker_group_counts=sorted({x['marker_groups']for x in out}),actual_v9_pairs=actual,rows_receipts=out)
    a.out.write_text(canonical(dict(scope='mechanical synthetic Fixture, exact BPE and V9 methods only, no salience fit/training/native owner; source static expected G8 retention must be matched by actual native receipt',results=counts))+'\n')
    print({k:{kk:vv for kk,vv in v.items()if kk!='rows_receipts'}for k,v in counts.items()})
if __name__=='__main__':main()
