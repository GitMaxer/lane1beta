"""Finite-domain exact bitset generic intersection for observed patterns.

Each bit is a caller-declared typed named member after exact semijoin.
No geometry, HKB state or fact creation. Charge Python bigint digit-width
logical operations conservatively; these are not CPU time or physical work.
"""
import sys

_BITS=sys.int_info.bits_per_digit

def _limbs(n):return max(1,(n+_BITS-1)//_BITS)

def _prepare(i,rels,domains,m):
    names=tuple(v.name for v in i.variables);values={};positions={};bits={};full={};limbs={}
    for x in names:
        n=len(domains[x]);w=_limbs(n);limbs[x]=w
        m.pay('index',n*(2+n.bit_length()+w)+w)
        values[x]=tuple(sorted(domains[x]));positions[x]={v:j for j,v in enumerate(values[x])}
        bits[x]=tuple(1<<j for j in range(n));full[x]=((1<<n)-1,n)
    inc={x:[] for x in names};m.pay('index',len(names)+len(i.atoms))
    for a,pairs in zip(i.atoms,rels):
        if a.left==a.right:continue
        L,R=a.left,a.right;lp,rp=positions[L],positions[R];lw,rw=limbs[L],limbs[R]
        m.pay('index',len(lp)+len(rp));lr=[0]*len(lp);rl=[0]*len(rp)
        for x,y in pairs:
            m.pay('index',2);u=lp.get(x);v=rp.get(y)
            if u is None or v is None:continue
            m.pay('index',lw+rw);lr[u]|=bits[R][v];rl[v]|=bits[L][u]
        m.pay('index',rw*len(lr)+lw*len(rl))
        inc[L].append((R,tuple((mask,mask.bit_count()) for mask in rl)))
        inc[R].append((L,tuple((mask,mask.bit_count()) for mask in lr)))
    return names,values,full,limbs,inc

def search_bitset(i,rels,m,b,domains,*,exact_mrv=False):
    from .observed_conjunctive import _Limit
    names,values,full,limbs,inc=_prepare(i,rels,domains,m)
    assignment={};out=[]
    def descend():
        if len(assignment)==len(names):
            m.pay('join',len(names));out.append(tuple(values[x][assignment[x]] for x in names))
            if len(out)>b.max_patterns:raise _Limit('pattern_output_limit')
            return
        best=None
        for x in names:
            m.pay('join')
            if x in assignment:continue
            parts=[full[x]]
            for neighbor,index in inc[x]:
                m.pay('join')
                if neighbor in assignment:parts.append(index[assignment[neighbor]])
            m.pay('join',len(parts));w=limbs[x]
            if exact_mrv:
                selected=parts[0][0]
                for mask,_ in parts[1:]:
                    m.pay('join',w);selected&=mask
                    if not selected:break
                m.pay('join',w);size=selected.bit_count()
                candidate=(size,-len(parts),x,selected)
            else:
                size=min(count for _,count in parts)
                candidate=(size,-len(parts),x,parts)
            if best is None or candidate[:3]<best[:3]:best=candidate
        _,_,x,selected=best;w=limbs[x]
        if not exact_mrv:
            parts=selected;selected=parts[0][0]
            for mask,_ in parts[1:]:
                m.pay('join',w);selected&=mask
                if not selected:break
        while selected:
            # Negate, AND, bit_length and XOR each conservatively charged by
            # full maximum variable bigint width; assignment itself separate.
            m.pay('join',4*w+1)
            low=selected&-selected;j=low.bit_length()-1;selected^=low
            assignment[x]=j;descend();del assignment[x]
    descend();m.pay('join',len(out)*len(names)*(1+len(out).bit_length()))
    return tuple(sorted(out))

def search_hash_mrv(i,rels,m,b,domains):
    """Strong exact-MRV hash control: same MRV objective, set intersections."""
    from .observed_conjunctive import _index,_Limit
    idx=_index(i,rels,domains,m,False);names=tuple(v.name for v in i.variables);inc={x:[] for x in names}
    m.pay('index',len(names)+len(i.atoms))
    for j,a in enumerate(i.atoms):
        if a.left!=a.right:
            inc[a.left].append((a.right,idx[j][1]));inc[a.right].append((a.left,idx[j][0]))
    assignment={};out=[]
    def descend():
        if len(assignment)==len(names):
            m.pay('join',len(names));out.append(tuple(assignment[x] for x in names))
            if len(out)>b.max_patterns:raise _Limit('pattern_output_limit')
            return
        best=None
        for x in names:
            m.pay('join')
            if x in assignment:continue
            parts=[domains[x]]
            for y,index in inc[x]:
                m.pay('join')
                if y in assignment:parts.append(index.get(assignment[y],frozenset()))
            m.pay('join',len(parts));selected=parts[0]
            for part in parts[1:]:
                m.pay('join',min(len(selected),len(part)));selected=selected&part
                if not selected:break
            candidate=(len(selected),-len(parts),x,selected)
            if best is None or candidate[:3]<best[:3]:best=candidate
        _,_,x,selected=best
        m.pay('join',len(selected)*(1+len(selected).bit_length()))
        for value in sorted(selected):
            m.pay('join');assignment[x]=value;descend();del assignment[x]
    descend();m.pay('join',len(out)*len(names)*(1+len(out).bit_length()))
    return tuple(sorted(out))
