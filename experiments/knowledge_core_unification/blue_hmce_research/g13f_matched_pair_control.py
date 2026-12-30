#!/usr/bin/env python3
"""Prospective pair-separation-matched third-motor sham certificate.
Only detached actual G13f codebook/motor receipts; no new native owner or label.
"""
from __future__ import annotations
import argparse,base64,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
ANGLE=.15;SALT=b'G13f matched pair orthogonal prospective v1';TOL=2e-6

def require(c,m):
 if not c:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def typed(x):
 a=np.ascontiguousarray(x,dtype='<f4');b=a.tobytes();return dict(dtype='float32',shape=list(a.shape),sha256=sha(b),b64=base64.b64encode(b).decode())
def read(x):
 b=base64.b64decode(x['b64'],validate=True);a=np.frombuffer(b,dtype='<f4');require(x['dtype']=='float32'and x['shape']==[64]and a.shape==(64,)and sha(b)==x['sha256']and np.isfinite(a).all()and np.linalg.norm(a)>0,'actual native64 typed raw receipt');return a.copy()
def unit(a):
 n=float(np.linalg.norm(a));require(np.isfinite(a).all()and n>1e-10,'nondegenerate tangent');return a/n
def prototype(i):
 b=b''.join(hashlib.sha256(SALT+bytes([i,j])).digest()for j in range(2));return np.array([x-127.5 for x in b],dtype=np.float64)
def actual_tangent(m,d):
 # Native original marker algorithm exact FP64 then represented FP32.
 x=torch.from_numpy(m).double();n=x.norm();u=x/n;z=torch.from_numpy(d).double();z=z/z.norm();t=z-(z@u)*u;require(float(t.norm())>1e-6,'actual marker tangent qualified');t=t/t.norm();out=(n*(math.cos(ANGLE)*u+math.sin(ANGLE)*t)).float().numpy();return t.numpy(),out

def geometry(m,x,y):
 m=m.astype(np.float64);x=x.astype(np.float64);y=y.astype(np.float64);n=np.linalg.norm(m);nx=np.linalg.norm(x);ny=np.linalg.norm(y);angle=lambda a,b:math.acos(max(-1,min(1,float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))))));return dict(norm_error=max(abs(float(nx-n)),abs(float(ny-n))),angles=[angle(m,x),angle(m,y)],pair_angle=angle(x,y),pair_l2=float(np.linalg.norm(x-y)))
def controls(m,d1,d2):
 # Deranged control 1: swap exact measured first/last directional outputs.
 t1,x=actual_tangent(m,d1);t2,y=actual_tangent(m,d2);u=unit(m.astype(np.float64));n=float(np.linalg.norm(m.astype(np.float64)));corr=float(np.clip(t1@t2,-1.,1.));require(abs(corr)<1-1e-6,'independent measured native marker tangent pair required');B=np.stack([u,t1,t2],axis=1);require(np.linalg.matrix_rank(B)==3,'distinct original and marker tangent subspace');Q,_=np.linalg.qr(B,mode='reduced')
 # Deranged control 2: fixed GLOBAL independent prototypes, projected into
 # orthogonal complement of actual native marker tangent plane for each m.
 # No per-pair outcome adaptation, no learned labels. Pair separation fixed.
 e=unit(prototype(0)-Q@(Q.T@prototype(0)));f0=prototype(1)-Q@(Q.T@prototype(1));f=unit(f0-(e@f0)*e);s1=e;s2=corr*e+math.sqrt(1-corr*corr)*f
 require(max(abs(float(e@u)),abs(float(f@u)),abs(float(e@t1)),abs(float(e@t2)),abs(float(f@t1)),abs(float(f@t2)),abs(float(e@f)))<1e-10,'actual source-independent nonsemantic tangent orthogonality');require(abs(float(s1@s2)-corr)<1e-10,'exact FP64 tangent pair geometry')
 z1=(n*(math.cos(ANGLE)*u+math.sin(ANGLE)*s1)).astype(np.float32);z2=(n*(math.cos(ANGLE)*u+math.sin(ANGLE)*s2)).astype(np.float32);g0=geometry(m,x,y);g1=geometry(m,z1,z2);g2=geometry(m,y,x)
 for g in (g0,g1,g2):require(g['norm_error']<=TOL and all(abs(v-ANGLE)<=TOL for v in g['angles']),'matched represented per-motor angle/norm');require(abs(g['pair_angle']-g0['pair_angle'])<=TOL and abs(g['pair_l2']-g0['pair_l2'])<=TOL,'matched represented within-pair separation')
 require(not np.array_equal(z1,x) and not np.array_equal(z2,y),'actual nonsemantic control differs from literal native cue');return dict(marker=[typed(x),typed(y)],swapped=[typed(y),typed(x)],orthogonal_pair=[typed(z1),typed(z2)],geometry=dict(marker=g0,swapped=g2,orthogonal_pair=g1),tangent_dot=corr,angle=ANGLE,tolerance=TOL,orthogonal_prototype_sha=[sha(prototype(i).astype('<f8').tobytes())for i in (0,1)])
def run(raw,audit):
 a=json.loads(audit.read_text());require(a['terminal_status']=='COMPLETE_READ_ONLY_MARKER_DIAGNOSTIC'and a['completed_arms']['marker']['qualified_pairs']==12,'actual prior frozen marker qualification');h=hashlib.sha256();start=book=None;rows={}
 with raw.open('rb')as f:
  for l in f:
   h.update(l);r=json.loads(l)
   if r['stage']=='start':start=r
   if r['stage']=='common_observed_owner':book={x['literal']:read(x['code'])for x in r['codes']}
   if r['stage']=='panel'and r['mode']=='marker':
    m=next(x for x in r['motor']if x['stage']=='G13F_motor_receipt');require(r['qualified_motor_physical_join'] and m['qualified'],'actual prior source-only motor receipt');rows[r['key']]=m
 require(h.hexdigest()==a['raw_complete_prefix_sha']and start and len(rows)==24 and set(book)=={'first','last','event'},'exact actual marker donor raw and native codebook');out=[]
 for p in start['pairs']:
  s1=rows[p['left']];s2=rows[p['right']];require(s1['source']['marker']=='first'and s2['source']['marker']=='last'and s1['original_motor']==s2['original_motor'],'actual same-source-event base native motor');m=read(s1['original_motor']);z=controls(m,book['first'],book['last']);require(z['marker']==[s1['forwarded_motor'],s2['forwarded_motor']],'exact actual native literal marker donor replay');out.append(dict(left=p['left'],right=p['right'],group=p['group'],original_motor=s1['original_motor'],**z))
 return dict(raw_donor_sha=h.hexdigest(),pairs=out,all12_exact_donor_marker_replay=True,all12_pair_separation_matched=True,scope='prospective detached geometry certificate only, no native control transport, no target/score/output consulted for direction, no learning or semantic efficacy')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--audit',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();torch.set_num_threads(1);d=run(a.raw,a.audit);a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n');print(len(d['pairs']),d['all12_exact_donor_marker_replay'],d['all12_pair_separation_matched'])
