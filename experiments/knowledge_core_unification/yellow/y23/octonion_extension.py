"""Detached Q8 event-axis algebra and exact Q4-extension compatibility note.

No context parsing, source qualification, native row selection or training.
Build signed permutations using Cayley-Dickson pairs of quaternions. A fixed
reflection in second quaternion aligns axes 0,1,2 with Y21/Y22 exactly.
Axis 3 must change on the second half: do not reinterpret existing Q4 rows.
"""
import numpy as np
Q=np.array([
 [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
 [[0,-1,0,0],[1,0,0,0],[0,0,0,-1],[0,0,1,0]],
 [[0,0,-1,0],[0,0,0,1],[1,0,0,0],[0,-1,0,0]],
 [[0,0,0,-1],[0,0,-1,0],[0,1,0,0],[1,0,0,0]]
],dtype=np.int8)
D=np.array([1,1,1,-1],dtype=np.int8)
def mul(a,b):return np.einsum("i,ijk,k->j",a.astype(np.int16),Q.astype(np.int16),b.astype(np.int16)).astype(np.int8)
def conj(a):return a*np.array([1,-1,-1,-1],dtype=np.int8)
def product(a,b,c,d):
    return np.concatenate((mul(a,c)-mul(conj(d),b),mul(d,a)+mul(b,conj(c))))
def matrices():
    E=np.eye(8,dtype=np.int8);out=[]
    for i in range(8):
        cols=[]
        for j in range(8):
            q=E[j].copy();q[4:]*=D
            v=product(E[i,:4],E[i,4:],q[:4],q[4:]);v[4:]*=D;cols.append(v)
        M=np.stack(cols,axis=1);out.append(M)
    X=np.stack(out)
    assert np.all(np.sum(np.abs(X),axis=1)==1)and np.all(np.sum(np.abs(X),axis=2)==1)
    I=np.eye(8,dtype=np.int8)
    for i in range(8):
        assert np.array_equal(X[i].T@X[i],I)
        for j in range(i):assert not np.any(X[i].T@X[j]+X[j].T@X[i])
    return X
MATRICES=matrices()
PERMS=np.argmax(np.abs(MATRICES),axis=2)
SIGNS=np.take_along_axis(MATRICES,PERMS[:,:,None],axis=2)[:,:,0]
def action(anchor,axis):
    if type(axis)is not int or not 0<=axis<8:raise ValueError("explicit bounded Q8 axis")
    if type(anchor)is not np.ndarray or anchor.dtype!=np.float32 or anchor.shape!=(64,)or not np.isfinite(anchor).all()or not np.isclose(np.linalg.norm(anchor.astype(np.float64)),1,rtol=0,atol=1e-5):raise ValueError("finite native unit anchor")
    a=anchor.reshape(-1,8)
    return (a[:,PERMS[axis]]*SIGNS[axis].astype(np.float32)).reshape(64)
def compatibility():
    z=np.zeros((4,4),dtype=np.int8)
    old=np.stack([np.block([[q,z],[z,q]])for q in Q]);same=[bool(np.array_equal(a,b))for a,b in zip(old,MATRICES[:4])]
    assert same==[True,True,True,False]
    # The obstruction: old J3=J1 J2. Any further skew orthogonal axis
    # anticommuting with J1,J2 must commute with J3, so cannot anticommute
    # with it as well. Invertibility rules out zero. No unchanged full-Q4
    # extension to a universal same-anchor fifth orthogonal map.
    assert np.array_equal(old[1]@old[2],old[3])
    return same
