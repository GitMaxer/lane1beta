let n=0;function ck(x,m){assert(x,m);n++}
const row=([[0,0],[1,0],[0,1],[1,1]]).map(x=>[x,affine([[1,1,1],[0,1,2]],x)]);
ck(fit(row).reason==="identified","full rank exact");
ck(fit(row.slice(0,2)).reason==="underidentified","insufficient rank");
ck(fit([...row,[[0,0],[4,4]]]).reason==="conflict","conflicting actual endpoints");
const f=fixture(251),E=makeEpisodes(f,251),Q=makeEpisodes(f,251,false,9,4),m=learn(f.registry,E,"algebra",Q);
ck(Object.values(m.details).every(x=>x.reason==="identified"),"all actual affine maps qualified");
let u=8,x=f.sense("x",u),a=m.read("x",x,["a","b"]),b=m.read("x",x,["b","a"]);
ck(a.value===evalPath(f,"x",u,["a","b"]).value&&b.value===evalPath(f,"x",u,["b","a"]).value&&a.value!==b.value,"true noncommutative paired");
ck(m.read("x",x,["a","a-"]).value===u,"observed inverse");
ck(m.read("x",x,["id","id"]).value===u,"observed identity");
ck(m.read("x",x,["a","@y","b","@z","a"]).value===evalPath(f,"x",u,["a","@y","b","@z","a"]).value,"dynamic chart composition");
ck(m.read("x",x,["unknown-op"]).value===null&&m.read("x",x,["@unknown"]).value===null,"unknown op/chart refusal");
ck(m.partial("x",[2,null],["b"],0).value===2,"projected sensory coordinate consensus");
ck(m.partial("x",[2,null],["b"],null).value===null,"partial identity refusal");
let bad=E[0].events.map(q=>({...q}));let failure=false;try{learn(f.registry,[{source:E[0].source,events:bad}],"algebra")}catch(e){failure=true}ck(failure,"forged receipt rejection");
let z=irregular(251);ck(z.observedUnchanged&&z.admitted==="identified"&&z.algebra!==z.actualTruth&&z.graph===null,"unobservable irregular failure retained");
let qres=evaluate(257,true);ck(Object.values(qres.operators).some(r=>r.reason==="qualification_mismatch"),"independent qualification rejects unseen mismatch");
return n;