// C7 detached synthetic affine relational composition in dynamic sensory charts, F5^2.
const P=5, IDS=Array.from({length:25},(_,i)=>i), M=["a","b","a-","b-","id"], SEEDS=[251,257,263];
const assert=(x,m)=>{if(!x)throw Error(m)}, mod=x=>((x%P)+P)%P, key=x=>x.join(",");
const inv=x=>{for(let i=1;i<P;i++)if(mod(i*x)===1)return i;throw Error("zero inverse")};
function rng(seed){let s=seed>>>0;return()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
function shuf(a,r){a=[...a];for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
const vec=IDS.map(i=>[i%P,Math.floor(i/P)]);
const affine=(A,x)=>A.map(r=>mod(r[0]*x[0]+r[1]*x[1]+r[2]));
const ident=[[1,0,0],[0,1,0]];
function compose(B,A){return B.map(r=>[mod(r[0]*A[0][0]+r[1]*A[1][0]),mod(r[0]*A[0][1]+r[1]*A[1][1]),mod(r[0]*A[0][2]+r[1]*A[1][2]+r[2])])}
function fit(rows){
 if(!rows.length)return {A:null,reason:"missing"};
 // Actual finite-field Gaussian elimination, exact arithmetic and no least-squares extrapolation.
 let mat=rows.map(([x,y])=>[...x,1,...y].map(mod)),rank=0;
 for(let col=0;col<3;col++){let i=mat.findIndex((r,k)=>k>=rank&&r[col]!==0);if(i<0)continue;[mat[i],mat[rank]]=[mat[rank],mat[i]];let q=inv(mat[rank][col]);mat[rank]=mat[rank].map(v=>mod(v*q));
   for(let j=0;j<mat.length;j++)if(j!==rank){let f=mat[j][col];mat[j]=mat[j].map((v,k)=>mod(v-f*mat[rank][k]))}rank++}
 if(mat.some(r=>r.slice(0,3).every(v=>v===0)&&(r[3]!==0||r[4]!==0)))return {A:null,reason:"conflict",rank};
 if(rank!==3)return {A:null,reason:"underidentified",rank};
 let A=[mat.slice(0,3).map(r=>r[3]),mat.slice(0,3).map(r=>r[4])];
 if(!rows.every(([x,y])=>key(affine(A,x))===key(y)))return {A:null,reason:"conflict",rank};
 return {A,reason:"identified",rank};
}
function fixture(seed,nonlinear=false){
 let r=rng(seed),map=shuf(vec,r),reverse=new Map(map.map((v,u)=>[key(v),u]));
 let chartForms={x:ident,y:[[1,2,1],[1,1,3]],z:[[2,1,4],[1,1,2]],unknown:[[1,1,0],[0,1,0]]};
 // Actual third chart can be nonlinear; native learned algebra must exhibit heldout failure or abstain, not repair from truth.
 let senses={};for(let c of Object.keys(chartForms)){senses[c]=new Map(map.map((v,u)=>[u,affine(chartForms[c],v)]))}
 if(nonlinear){let a=senses.z.get(0),b=senses.z.get(1);senses.z.set(0,b);senses.z.set(1,a)}
 let globalOps={x:{a:[[1,1,0],[0,1,0]],b:[[1,0,0],[0,1,1]],"a-":[[1,4,0],[0,1,0]],"b-":[[1,0,0],[0,1,4]],id:ident},
 y:{a:[[1,0,0],[1,1,0]],b:[[1,0,1],[0,1,0]],"a-":[[1,0,0],[4,1,0]],"b-":[[1,0,4],[0,1,0]],id:ident},
 z:{a:[[0,1,0],[1,0,0]],b:[[1,0,1],[0,1,0]],"a-":[[0,1,0],[1,0,0]],"b-":[[1,0,4],[0,1,0]],id:ident}};
 const step=(c,u,op)=>reverse.get(key(affine((globalOps[c]||globalOps.x)[op],map[u])));
 return {sense:(c,u)=>senses[c].get(u),step,registry:Object.fromEntries(["x","y","z"].map(c=>[c,[...senses[c]]])),r};
}
function source(f,c,u){
 let receipts=[],current=c,uid=u;return {
 emit(op,alternate=false){let before=f.sense(current,uid),old=current,oldId=uid;if(op.startsWith("@"))current=op.slice(1);else uid=f.step(current,uid,alternate?"b":op);
 let rec=Object.freeze({tick:receipts.length+1,source:old,context:current,op,sourceId:oldId,destId:uid,before:Object.freeze([...before]),after:Object.freeze([...f.sense(current,uid)])});receipts.push(rec);return rec},
 owns(r){return receipts[r.tick-1]===r}, latest(){return receipts.at(-1)}
 }}
function learn(registry,episodes,mode,qualification=[]){
 let records=[],paths=new Map(),routeCounts=new Map(),regs={};for(let [c,rs]of Object.entries(registry))regs[c]=new Map(rs.map(([u,x])=>[key(x),u]));
 for(let e of [...episodes,...qualification]){assert(e.events.every((q,i)=>e.source.owns(q)&&q.tick===i+1)&&e.source.latest()===e.events.at(-1),"actual source chronology");
  for(let i=1;i<e.events.length;i++){assert(e.events[i-1].context===e.events[i].source&&key(e.events[i-1].after)===key(e.events[i].before),"physical continuous path")}
  records.push(...e.events);
  // Strong path table: every actual contiguous subpath, not only complete episode.
  for(let i=0;i<e.events.length;i++)for(let j=i;j<e.events.length;j++){let a=e.events[i],z=e.events[j],k=[a.source,key(a.before),...e.events.slice(i,j+1).map(q=>q.op)].join("|");if(!paths.has(k))paths.set(k,new Set());paths.get(k).add(JSON.stringify([z.destId,z.after,z.context]))}
 }
 let fitSet=new Set(episodes.flatMap(e=>e.events)), groups=new Map();for(let r of records){let k=r.source+"|"+r.op;if(!groups.has(k))groups.set(k,[]);groups.get(k).push(r)}
 let maps=new Map(),graph=new Map(),details={};
 for(let [k,rr]of groups){let train=rr.filter(q=>fitSet.has(q)),valid=rr.filter(q=>!fitSet.has(q));let kfit=fit(train.map(q=>[q.before,q.after]));
  if(qualification.length&&kfit.A){if(valid.length<3||new Set(valid.map(q=>key(q.before))).size<3)kfit={A:null,reason:"qualification_support",rank:kfit.rank};else if(!valid.every(q=>key(affine(kfit.A,q.before))===key(q.after)))kfit={A:null,reason:"qualification_mismatch",rank:kfit.rank}}
  maps.set(k,kfit);details[k]={reason:kfit.reason,n:rr.length,rank:kfit.rank??0,fitN:train.length,qualificationN:valid.length};
  let g=new Map();for(let q of rr){let x=key(q.before);if(!g.has(x))g.set(x,new Set());g.get(x).add(key(q.after))}graph.set(k,g);
  if(rr[0].op.startsWith("@"))routeCounts.set(k,rr.every(q=>q.sourceId===q.destId)&&new Set(rr.map(q=>q.sourceId)).size>=3)
 }
 function read(c,x,path){let start=c,X=[...x],A=ident;
  if(mode==="path"){let t=paths.get([c,key(x),...path].join("|"));if(t?.size!==1)return {value:null,status:"unknown_path"};let [value,coord,chart]=JSON.parse([...t][0]);return {value,status:"observed_path",coord,chart}}
  for(let op of path){let k=c+"|"+op,d=op.startsWith("@")?op.slice(1):c;if(!regs[d])return {value:null,status:"unknown_chart"};
   if(mode==="algebra"){let m=maps.get(k);if(!m?.A)return {value:null,status:m?.reason??"unknown_operator"};A=compose(m.A,A);X=affine(m.A,X)}
   else {let r=graph.get(k)?.get(key(X));if(r?.size===1)X=[...[...r][0].split(",").map(Number)];
     else if(mode==="graph_identity"&&op.startsWith("@")&&routeCounts.get(k)){let uid=regs[c].get(key(X));let pair=registry[d].find(x=>x[0]===uid);if(!pair)return {value:null,status:"unknown_identity"};X=pair[1]}
     else return {value:null,status:r?.size>1?"conflicting_edge":"unknown_edge"}}
   c=d;
  }
  if(mode==="algebra")assert(key(affine(A,x))===key(X),"actual matrix composition parity");
  let value=regs[c].get(key(X));return {value:value??null,status:value===undefined?"unregistered":"identified",coord:X,chart:c}
 }
 function partial(c,x,path,slot){let candidates=registry[c].filter(([,v])=>x.every((z,j)=>z===null||z===v[j])).map(([,v])=>read(c,v,path));
  if(!candidates.length||candidates.some(z=>z.value===null))return {value:null,status:"partial_unavailable"};
  let out=new Set(candidates.map(z=>slot===null?z.value:z.coord?.[slot]));return {value:out.size===1?[...out][0]??null:null,status:out.size===1?"consensus":"partial_ambiguous"}
 }
 return {read,partial,details,observed:(c,x,op)=>graph.get(c+"|"+op)?.has(key(x))??false,pathSeen:(c,x,path)=>paths.has([c,key(x),...path].join("|"))}
}
function makeEpisodes(f,seed,collision=false,offset=0,n=9){
 let E=[],rr=rng(seed^0x39ad),starts=shuf(IDS,rr).slice(offset,offset+n);
 // Entire ordered paths; no operator labels from hidden maps except observed raw action token supplied to physical source.
 for(let c of ["x","y","z"])for(let u of starts){
  let s=source(f,c,u),events=[];for(let op of ["a","b","a-","b-","id"])events.push(s.emit(op));
  E.push({source:s,events})
 }
 for(let u of starts.slice(0,5)){let s=source(f,"x",u),events=[];for(let op of ["@y","a","@z","b","@x"])events.push(s.emit(op));E.push({source:s,events})}
 if(collision){let u=starts[0],s=source(f,"x",u),events=[s.emit("a",true)];E.push({source:s,events})}
 return E
}
function evalPath(f,c,u,path){let s=source(f,c,u),events=path.map(op=>s.emit(op));return {value:events.at(-1).destId,coord:events.at(-1).after}}
function evaluate(seed,nonlinear=false){
 let f=fixture(seed,nonlinear),E=makeEpisodes(f,seed),Q=makeEpisodes(f,seed,false,9,4),models=Object.fromEntries(["algebra","graph","graph_identity","path"].map(m=>[m,learn(f.registry,E,m,Q)])),rows={};
 for(let [mode,m]of Object.entries(models)){let N={},add=(name,result,expected,unsupported=false)=>{let z=N[name]??={cases:0,correct:0,wrong:0,refused:0,unsupported:0};z.cases++;if(result.value===null)z.refused++;else if(unsupported)z.unsupported++;else z[result.value===expected?"correct":"wrong"]++};
 for(let c of ["x","y","z"])for(let u of IDS){let x=f.sense(c,u);
   for(let op of M)if(!m.observed(c,x,op))add("unseen_edge",m.read(c,x,[op]),evalPath(f,c,u,[op]).value);
   for(let path of [["a","b"],["b","a"],["a","b","a-","b-"]])if(!m.pathSeen(c,x,path))add("unseen_ordered_composition",m.read(c,x,path),evalPath(f,c,u,path).value);
   for(let path of [["a","a-"],["b","b-"],["id","id"]])add("inverse_identity",m.read(c,x,path),u);
   add("unknown_operator",m.read(c,x,["unknown-op"]),null,true);
   add("unknown_chart",m.read(c,x,["@unknown"]),null,true);
   if(c==="x"){for(let path of [["a","@y","b","@z","a"],["@y","a","@z","b","@x","b-"]])if(!m.pathSeen(c,x,path))add("dynamic_path",m.read(c,x,path),evalPath(f,c,u,path).value)}
   let p1=["a","b"],p2=["b","a"],t1=evalPath(f,c,u,p1).value,t2=evalPath(f,c,u,p2).value;
   if(t1!==t2&&!m.pathSeen(c,x,p1)&&!m.pathSeen(c,x,p2)){let a=m.read(c,x,p1).value,b=m.read(c,x,p2).value;add("paired_noncommuting_unseen",{value:a===null||b===null?null: (a===t1&&b===t2&&a!==b?1:0)},1)}
 }
 // Partial raw coordinate is not given the stable ID. A projected coordinate output only admitted by consensus.
 // For x-chart b translation leaves raw coordinate 0 invariant; missing coordinate 1 means full UID necessarily ambiguous.
 for(let i=0;i<P;i++){add("partial_projected_role",m.partial("x",[i,null],["b"],0),i);add("partial_full_identity",m.partial("x",[i,null],["b"],null),null,true)}
 rows[mode]=N}
 let bad=learn(f.registry,makeEpisodes(f,seed,true),"algebra"),conflict=IDS.map(u=>bad.read("x",f.sense("x",u),["a"]).value===null).filter(Boolean).length;
 return {seed,nonlinear,episodes:E.length,qualificationEpisodes:Q.length,transitions:E.reduce((s,e)=>s+e.events.length,0),qualificationTransitions:Q.reduce((s,e)=>s+e.events.length,0),operators:models.algebra.details,rows,collisionRefused:conflict}
}
function irregular(seed){
 let f=fixture(seed),E=makeEpisodes(f,seed),Q=makeEpisodes(f,seed,false,9,4),seen=new Set([...E,...Q].flatMap(e=>e.events).filter(r=>r.source==="x"&&r.op==="a").map(r=>r.sourceId));
 let u=IDS.find(i=>!seen.has(i));assert(u!==undefined,"unsampled source available");
 const realStep=f.step,world={...f,step:(c,i,op)=>c==="x"&&i===u&&op==="a"?(realStep(c,i,op)+1)%IDS.length:realStep(c,i,op)};
 let EE=makeEpisodes(world,seed),QQ=makeEpisodes(world,seed,false,9,4);
 assert(JSON.stringify([...E,...Q].map(e=>e.events))===JSON.stringify([...EE,...QQ].map(e=>e.events)),"identical actual training+qualification sequence");
 let m=learn(world.registry,EE,"algebra",QQ),g=learn(world.registry,EE,"graph_identity",QQ),truth=evalPath(world,"x",u,["a"]).value;
 return {seed,observedUnchanged:true,actualTruth:truth,algebra:m.read("x",world.sense("x",u),["a"]).value,graph:g.read("x",world.sense("x",u),["a"]).value,admitted:m.details["x|a"].reason}
}
function run(){return {irregular:SEEDS.map(irregular),seeds:SEEDS,scope:"C7c independent fixed qualification paths before final unseen test, explicit grounded coordinate fixture, no native",runs:SEEDS.flatMap(s=>[evaluate(s,false),evaluate(s,true)])}}
return run();