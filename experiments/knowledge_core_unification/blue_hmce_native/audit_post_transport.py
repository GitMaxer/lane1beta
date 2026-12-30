#!/usr/bin/env python3
"""Independent exact post/pre source transport and matched uniform/sham audit.

Reconstruct source-only atlas from frozen exact raw inventory and seed; verify
actual transformed query bytes from recorded actual base. No native run or
model mutation. Native causal prep/write/full score join is audit_native_v2.
"""
import argparse,collections,gzip,json,math
from pathlib import Path
import numpy as np
import native_adapter as pre
import post_cleanup_adapter as post
import source_panel as s
from audit_native_v2 import unpack,req

def run(path):
    op=gzip.open if str(path).endswith('.gz')else open
    with op(path,'rt')as f:rows=[json.loads(l)for l in f if l.strip()]
    start=rows[0];src={x.source_id:x for x in s.sources('A')+s.sources('B')+s.negatives()}
    req(all(src[d['source']].prompt==d['raw'] and src[d['source']].digest==d['raw_sha']for d in start['sources']),'actual source bytes')
    atlases={};counts=collections.Counter();post_records={};pending={};arms=set();restored=set()
    uniform=np.random.default_rng(post.UNIFORM_SEED).normal(size=64);uniform/=np.linalg.norm(uniform)
    def analyze(order,arm,tag,geom):
        if not geom:return
        b=next(x for x in geom if x['stage']=='hmce_begin');sel=next(x for x in geom if x['stage']=='hmce_selected');cl=[x for x in geom if x['stage']=='hmce_cleanup'];src0=src[b['source']];k=f'{order}/{arm}/{tag}'
        if b['geometry']is None:
            req(arm=='stock'or s.parse(src0.raw)is None,'unexpected parsed source abstention')
            req(all(x['raw']['sha256']==x['actual']['sha256']for x in cl)and sel.get('post_transport')is None,'stock or unparsed transport byte parity');counts[k+':passthrough']+=1;return
        atlas=atlases[order];variant='adaptive'if arm.startswith('post_')else arm
        d,g=pre.direction(atlas,src0,variant)
        req(g['joint_direction']==b['geometry']['joint_direction'] and g['model_sha']==b['geometry']['model_sha'] and g['receipts']==b['geometry']['receipts'],'exact source-only atlas reconstruction')
        if arm.startswith('post_'):
            req(all(x['raw']['sha256']==x['actual']['sha256']for x in cl),'post-only stock cleanup preserved')
            pr=sel.get('post_transport')
            if pr is None:
                req(len(sel['poles'])!=1,'unexplained single-pole abstention');counts[k+':multi_pole_abstain']+=1;return
            base=unpack(pr['base']).astype(np.float32);direction=uniform if arm=='post_uniform'else d
            control=pr['control'];req(control['transport_direction']==pre.array_receipt(direction),'actual post direction receipt')
            y,c=pre.transport(base,direction,'sham'if arm=='post_sham'else'adaptive')
            req(pre.array_receipt(y)==pr['actual'],'exact actual post transport reconstruction')
            req(control['direction_source']==('fixed_global_source_independent'if arm=='post_uniform'else'literal_both_participants'),'source-independent vs source transport policy')
            counts[k+':post_exact']+=1
            post_records[(order,arm,tag,src0.source_id)]=dict(source=src0.source_id,base=pr['base']['sha256'],actual=pr['actual']['sha256'],stock_native_indices=pr['native_indices'])
        else:
            for x in cl:
                q=unpack(x['raw']).astype(np.float32);y,c=pre.transport(q,d,arm)
                req(pre.array_receipt(y)==x['actual'],'exact actual pre transport reconstruction');counts[k+':pre_exact']+=1
    for r in rows[1:]:
        st=r['stage']
        if st=='atlas_fit':
            a,reprt=pre.make_atlas(r['first_phase'],seed=start['seed']);req(reprt['summary']['model_sha']==r['summary']['model_sha']and json.dumps(reprt['snapshot'],sort_keys=True)==json.dumps(r['snapshot'],sort_keys=True),'exact frozen atlas source fit');atlases[r['order']]=a
        elif st=='arm_terminal'and r['status']=='COMPLETE':arms.add((r['order'],r['mode']))
        elif st=='arm_restored':restored.add((r['order'],r['mode']))
        elif st=='panel'and 'arm'in r:analyze(r['order'],r['arm'],r['tag'],r['geometry'])
        elif st in('hmce_begin','hmce_cleanup','hmce_selected')and 'wave'in r:
            k=(r['order'],r['arm'],r['wave'])
            if st=='hmce_begin':req(k not in pending,'one active actual source');pending[k]=[r]
            else:pending[k].append(r)
            if st=='hmce_selected':analyze(k[0],k[1],'train',pending.pop(k))
    req(not pending,'incomplete actual source receipts')
    samebase={}
    for order,arm in arms&restored:
        if not arm.startswith('post_'):continue
        rr={k[-1]:v for k,v in post_records.items()if k[:3]==(order,arm,'post-first')}
        p=[]
        for k,r in rr.items():
            q=k.split('-')
            if len(q)!=6 or q[3]!='0':continue
            other='-'.join(q[:3]+['1']+q[4:]);z=rr.get(other)
            if z is None:continue
            p.append(dict(keys=[k,other],same_stock_base=r['base']==z['base'],same_actual_delivered=r['actual']==z['actual'],same_stock_row=r['stock_native_indices']==z['stock_native_indices']))
        equal=[x for x in p if x['same_stock_base']]
        if arm=='post_uniform':req(all(x['same_actual_delivered']for x in equal),'uniform source-independent control changed equal stock base')
        samebase[f'{order}/{arm}']=dict(orientation_pairs=len(p),same_stock_base=len(equal),separated_same_base=sum(not x['same_actual_delivered']for x in equal),records=p)
    return dict(scope='exact deterministic source transport reconstruction and same-stock-base post-cue contrasts',counts=dict(counts),paired_post=samebase,restored_arms=sorted(arms&restored))

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n');print(d['counts'],d['paired_post'])
if __name__=='__main__':main()
