from types import SimpleNamespace as N
import json
import numpy as np
try:
    from .mesh_wave_session import Session, Wave, features
except ImportError:
    from mesh_wave_session import Session, Wave, features

def main():
    s=Session('a','q',0,3)
    frame=lambda t:N(tick_id=t,mesh_activity=np.ones(4),mesh_final_source=np.zeros(4))
    s.add(Wave('a','q',0,10,11,(frame(11),)))
    s.add(Wave('a','q',0,11,13,(frame(12),frame(13))))
    out=s.finish(N(zone_event_frames=(frame(13),)))
    assert [f.tick_id for f in out.zone_event_frames]==[11,12,13]
    assert s.closed and not s.frames
    for typ in ['foreign','skip','extra','missing','empty']:
        x=Session('a','q',0,2)
        try:
            if typ=='foreign':x.add(Wave('b','q',0,10,11,(frame(11),)))
            elif typ=='skip':x.add(Wave('a','q',0,10,12,(frame(12),)))
            elif typ=='extra':x.add(Wave('a','q',0,10,13,tuple(frame(j) for j in [11,12,13])))
            elif typ=='missing':x.add(Wave('a','q',0,10,11,(N(tick_id=11,mesh_activity=np.ones(4)),)))
            else:x.finish(N())
        except ValueError:pass
        else:raise AssertionError(typ)
        assert not x.frames
    assert not features(np.zeros((3,8))).any()
    def panel(seed,n):
        rng=np.random.default_rng(seed); y=np.arange(n)%2; waves=[]
        for label in y:
            object_noise=rng.normal(0,.35,16)
            u=object_noise.copy();u[0]+=1
            v=object_noise.copy();v[1]+=1
            w=object_noise.copy();w[2]+=1
            local=np.stack([u,v,w] if label==0 else [v,u,w])+rng.normal(0,.25,(3,16))
            waves.append(local)
        return waves,y
    res={}
    for seed in [11,17,23,29]:
        a,y=panel(seed,256); b,z=panel(seed+1000,256); result={}
        for mode in ['last','static','reverse','ordered','recurrent','shuffle']:
            rng=np.random.default_rng(seed+3000)
            aa=[w[rng.permutation(len(w))] for w in a] if mode=='shuffle' else a
            bb=[w[rng.permutation(len(w))] for w in b] if mode=='shuffle' else b
            active='ordered' if mode=='shuffle' else mode
            X=np.array([features(w,mode=active) for w in aa]); Y=np.array([features(w,mode=active) for w in bb])
            X=np.c_[X,np.ones(len(X))];Y=np.c_[Y,np.ones(len(Y))]
            weights=np.linalg.solve(X.T@X+np.eye(X.shape[1])*.1,X.T@(2*y-1))
            result[mode]=int(np.sum((Y@weights>0)==z))
        res[seed]=result
    print(json.dumps({'contract_assertions':8,'detached_results':res,'held_per_seed':256,'features':51,'parameters':52,'physical_ticks':0}))
if __name__=='__main__':main()
