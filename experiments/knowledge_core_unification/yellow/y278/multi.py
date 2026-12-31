"""Existing-source path batch with shared authenticated frontier."""
from __future__ import annotations
from ..y277.trie import Leaf,Branch,leaf,branch,key,bit,H,leaf_hash,branch_hash,scope
from ..y276.bank import canonical

def update_existing(node,changes):
    """Update existing leaves once per shared ancestor; immutable root."""
    if not changes:return node,0
    updates={key(s):(s,v) for s,v in changes.items()}
    if len(updates)!=len(changes):raise ValueError('key collision')
    def fold(n,u):
        if not u:return n,0
        if isinstance(n,Leaf):
            if len(u)!=1 or n.k not in u or u[n.k][0]!=n.source:raise ValueError('unknown source')
            z=leaf(*u[n.k]);return (n,0) if z.h==n.h else (z,1)
        if not isinstance(n,Branch):raise ValueError('absent source')
        l={k:v for k,v in u.items() if not bit(k,n.i)}
        r={k:v for k,v in u.items() if bit(k,n.i)}
        a,na=fold(n.left,l);b,nb=fold(n.right,r)
        if a is n.left and b is n.right:return n,na+nb
        return branch(n.i,a,b),na+nb+1
    return fold(node,updates)

def multiproof(node,sources):
    k={key(s):s for s in sources}
    if not k or len(k)!=len(sources):raise ValueError('distinct existing sources')
    def fold(n,u):
        if not u:
            if n is None:raise ValueError('empty frontier')
            return ['h',n.h.hex()]
        if isinstance(n,Leaf):
            if len(u)!=1 or n.k not in u or u[n.k]!=n.source:raise ValueError('source missing')
            return ['l',n.source,n.value_hash.hex()]
        if not isinstance(n,Branch):raise ValueError('source missing')
        return ['b',n.i,fold(n.left,{k:v for k,v in u.items() if not bit(k,n.i)}),
                          fold(n.right,{k:v for k,v in u.items() if bit(k,n.i)})]
    return fold(node,k)

def apply(owner,encoder,current,proof,old_values,new_values):
    """Verify one old-root frontier; return a new candidate root and frontier.

    The caller must enforce logical source revision rules and atomic publishing.
    """
    if set(old_values)!=set(new_values) or not old_values:raise ValueError('same existing source set required')
    keys={key(s):s for s in old_values}
    if len(keys)!=len(old_values):raise ValueError('key collision')
    def walk(p,u,prior):
        if not isinstance(p,list) or not p:raise ValueError('bad proof')
        if not u:
            if len(p)!=2 or p[0]!='h':raise ValueError('unexpected frontier reveal')
            h=bytes.fromhex(p[1])
            if len(h)!=32:raise ValueError('bad frontier hash')
            return h,h,p
        if p[0]=='l':
            if len(p)!=3 or len(u)!=1:raise ValueError('bad leaf')
            k,s=next(iter(u.items()))
            if p[1]!=s or H(canonical(old_values[s])).hex()!=p[2]:raise ValueError('wrong leaf value')
            a=bytes.fromhex(p[2]);b=H(canonical(new_values[s]))
            return leaf_hash(s,a),leaf_hash(s,b),['l',s,b.hex()]
        if p[0]!='b' or len(p)!=4 or type(p[1]) is not int or not prior<p[1]<256:raise ValueError('bad branch')
        i=p[1];l={k:v for k,v in u.items() if not bit(k,i)};r={k:v for k,v in u.items() if bit(k,i)}
        a,b,lp=walk(p[2],l,i);c,d,rp=walk(p[3],r,i)
        return branch_hash(i,a,c),branch_hash(i,b,d),['b',i,lp,rp]
    a,b,p=walk(proof,keys,-1)
    if scope(owner,encoder,a)!=current:raise ValueError('stale or invalid root')
    return scope(owner,encoder,b),p
