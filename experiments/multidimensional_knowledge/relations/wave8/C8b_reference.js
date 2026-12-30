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

const CSEEDS=[269,271,277], CAPACITY=3, PATHS=[["a","b"],["b","a"],["a","b","a-"]], PROBES=[[0,"a"],[1,"b"]];
function createWorld(seed,index){
 let r=rng(seed),map=shuf(vec,r),reverse=new Map(map.map((v,u)=>[key(v),u])),k=index===0?1:index;
 let chart=index===0?ident:[[1,index,mod(index)],[0,1,mod(index-1)]];
 let ops={a:[[1,k,0],[0,1,0]],b:[[1,0,0],[0,1,1]],"a-":[[1,mod(-k),0],[0,1,0]],"b-":[[1,0,0],[0,1,4]],id:ident};
 return {surface:index===0?"a-surface":"b-surface",sense:u=>affine(chart,map[u]),step:(u,op)=>reverse.get(key(affine(ops[op],map[u])))}
}
function physicalPlant(){let actual=[],world=null,boundary=-1;function issue(kind,data){assert(actual.length<512,"physical journal bound");let r=Object.freeze({kind,boundary,tick:actual.length+1,...data});actual.push(r);return r}return {
 begin(w){world=w;boundary++;return issue("boundary",{surface:w.surface})},
 sensor(u){return issue("sensor",{uid:u,coord:Object.freeze([...world.sense(u)])})},
 relation(u,op){let v=world.step(u,op);return issue("relation",{u,op,v,before:Object.freeze([...world.sense(u)]),after:Object.freeze([...world.sense(v)])})},
 query(u,path){return issue("query",{coord:Object.freeze([...world.sense(u)]),path:Object.freeze([...path])})},
 owns(r){return actual[r.tick-1]===r},
 latest(){return actual.at(-1)},scope(){return boundary},
 records(){return actual.slice()}
}}
function receive(plant,boundary,records,kind){
 if(!plant.owns(boundary)||boundary.kind!=="boundary"||plant.scope()!==boundary.boundary)return false;
 let complete=plant.records().filter(r=>r.boundary===boundary.boundary);
 return complete.length===records.length+1&&complete[0]===boundary&&records.every((r,i)=>plant.owns(r)&&r===complete[i+1]&&r.tick===boundary.tick+i+1)&&(kind===undefined||records.at(-1)?.kind===kind)
}
function probeSignature(boundary,probes){if(probes.length!==2||probes.some((r,i)=>r.kind!=="relation"||r.u!==PROBES[i][0]||r.op!==PROBES[i][1]))return null;return JSON.stringify([boundary.surface,...probes.map(r=>[r.u,r.op,r.v,r.before,r.after])])}
function collectTrain(plant,w,seed,stage){
 let boundary=plant.begin(w),probes=PROBES.map(([u,op])=>plant.relation(u,op)),sensors=IDS.map(u=>plant.sensor(u)),r=rng(seed+stage*337),starts=shuf(IDS,r).slice(0,12),fitPaths=[],qualPaths=[];
 for(let [i,u]of starts.entries()){let p=[],v=u;for(let op of ["a","b","a-","b-","id"]){let rec=plant.relation(v,op);p.push(rec);v=rec.v} (i<8?fitPaths:qualPaths).push(p)}
 return {plant,boundary,probes,sensors,fitPaths,qualPaths,all:[...probes,...sensors,...fitPaths.flat(),...qualPaths.flat()]}
}
function buildVersion(t){
 if(!receive(t.plant,t.boundary,t.all)||!t.fitPaths.every(p=>p.slice(1).every((r,i)=>r.u===p[i].v&&key(r.before)===key(p[i].after)))||!t.qualPaths.every(p=>p.slice(1).every((r,i)=>r.u===p[i].v&&key(r.before)===key(p[i].after))))throw Error("actual source/ordered path invalid");
 let signature=probeSignature(t.boundary,t.probes);if(signature===null)throw Error("invalid observed probes");
 let coords=new Map(t.sensors.map(q=>[q.uid,q.coord])),inverse=new Map(t.sensors.map(q=>[key(q.coord),q.uid]));if(coords.size!==IDS.length||inverse.size!==IDS.length)throw Error("registry alias");
 let matrices=new Map(),edges=new Map(),details={},knownPaths=new Set();
 const observed=[...t.fitPaths,...t.qualPaths];for(let p of observed)for(let i=0;i<p.length;i++)for(let j=i;j<p.length;j++)knownPaths.add([p[i].u,...p.slice(i,j+1).map(q=>q.op)].join("|"));
 for(let op of M){let a=t.fitPaths.flat().filter(x=>x.op===op),b=t.qualPaths.flat().filter(x=>x.op===op),model=fit(a.map(x=>[x.before,x.after]));
  if(model.A&&(new Set(b.map(r=>key(r.before))).size<3||!b.every(q=>key(affine(model.A,q.before))===key(q.after))))model={A:null,reason:"qualification_failed"};
  matrices.set(op,model);details[op]=model.reason;let g=new Map();for(let x of [...a,...b,...t.probes.filter(r=>r.op===op)]){let k=key(x.before);if(!g.has(k))g.set(k,new Set());g.get(k).add(key(x.after))}edges.set(op,g);
 }
 function predict(coord,path,graph=false){let x=coord;for(let op of path){if(graph){let e=edges.get(op)?.get(key(x));if(e?.size!==1)return null;x=[...[...e][0].split(",").map(Number)]}else{let m=matrices.get(op);if(!m?.A)return null;x=affine(m.A,x)}}return inverse.get(key(x))??null}
 let approved=[...matrices.values()].every(m=>m.A!==null);
 return {signature,surface:t.boundary.surface,coords,inverse,matrices,details,knownPaths,approved,predict,storage:{coefficients:approved?M.length*6:0,registry:coords.size*2,edges:[...edges.values()].reduce((s,g)=>s+g.size,0)}}
}
class Memory{
 constructor(mode){this.mode=mode;this.versions=[];this.conflicts=new Set();this.evictions=0;this.changes=[];this.base=null}
 recordChange(x){this.changes.push(x);if(this.changes.length>8)this.changes.shift()}
 coefficients(v){return M.map(op=>v.matrices.get(op).A.flat())}
 corrected(entry){let coeff=this.base.map(a=>[...a]);for(let [op,k,d]of entry.deltas)coeff[op][k]=mod(coeff[op][k]+d);return coeff}
 qualifiedEntry(v){
  if(this.mode!=="versioned")return v;
  let c=this.coefficients(v);if(this.base===null)this.base=c.map(a=>Object.freeze([...a]));
  let deltas=[];c.forEach((a,i)=>a.forEach((x,j)=>{let d=mod(x-this.base[i][j]);if(d!==0)deltas.push(Object.freeze([i,j,d]))}));
  let entry={signature:v.signature,surface:v.surface,coords:v.coords,inverse:v.inverse,deltas:Object.freeze(deltas)};
  assert(JSON.stringify(this.corrected(entry))===JSON.stringify(c),"actual local correction exact");
  return entry
 }
 admit(v){if(!v.approved){this.recordChange("unqualified");return}
  if(this.mode==="frozen"){if(!this.versions.length)this.versions=[v];return}
  if(this.mode==="overwrite"){this.versions=[v];return}
  let old=this.versions.find(x=>x.signature===v.signature);
  if(old){let a=this.mode==="versioned"?this.corrected(old):this.coefficients(old),b=this.coefficients(v);
   let same=JSON.stringify([...old.coords])===JSON.stringify([...v.coords])&&JSON.stringify(a)===JSON.stringify(b);if(!same){this.conflicts.add(v.signature);this.recordChange("same_observed_signature_conflict");return}
    this.recordChange("same_version");return}
  let previous=this.versions.filter(x=>x.surface===v.surface);
  this.recordChange(previous.length?"observed_drift_new_version":"observed_context_new_version");
  this.versions.push(this.qualifiedEntry(v));if(this.versions.length>CAPACITY){let evicted=this.versions.shift();this.conflicts.delete(evicted.signature);this.evictions++}
 }
 choose(plant,boundary,probes,q){
  if(!receive(plant,boundary,[...probes,q],"query")||plant.latest()!==q)return {value:null,status:"bad_source_scope"};
  if(this.mode==="frozen"||this.mode==="overwrite"){let v=this.versions[0];return {value:v?v.predict(q.coord,q.path):null,status:"unscoped"}}
  let sig=probeSignature(boundary,probes);
  if(sig===null)return {value:null,status:"ambiguous_missing_witness"};
  if(this.conflicts.has(sig))return {value:null,status:"ambiguous_conflicting_signature"};
  let v=this.versions.find(x=>x.signature===sig);
  if(!v)return {value:null,status:"version_unavailable"};
  let value=null;
  if(this.mode==="versioned"){
   let c=this.corrected(v),x=q.coord;
   for(let op of q.path){let i=M.indexOf(op);if(i<0)return {value:null,status:"unavailable_operator"};let a=c[i];x=affine([a.slice(0,3),a.slice(3,6)],x)}
   value=v.inverse.get(key(x))??null
  }else value=v.predict(q.coord,q.path,true);
  return {value,status:"matched_observed_signature"}
 }
 storage(){let versioned=this.mode==="versioned";return {versions:this.versions.length,conflictKeys:this.conflicts.size,changeLog:this.changes.length,baseCoefficients:this.base?this.base.length*6:0,deltaEntries:versioned?this.versions.reduce((a,v)=>a+v.deltas.length,0):0,fullOperatorCoefficients:versioned?0:this.versions.reduce((a,v)=>a+v.storage.coefficients,0),registryCoordinates:this.versions.reduce((a,v)=>a+v.coords.size*2,0),storedContiguousPaths:versioned?0:this.versions.reduce((a,v)=>a+v.knownPaths.size,0),graphEdges:versioned?0:this.versions.reduce((a,v)=>a+v.storage.edges,0),evictions:this.evictions}}
}
function actualQuery(w,u,path,withProbes=true){let p=physicalPlant(),b=p.begin(w),r=withProbes?PROBES.map(([id,op])=>p.relation(id,op)):[],q=p.query(u,path);return {p,b,r,q}}
function actualTruth(w,u,path){let p=physicalPlant();p.begin(w);for(let op of path){let r=p.relation(u,op);u=r.v}return u}
function tally(o,k,result,truth,unknown=false){let z=o[k]??={cases:0,correct:0,wrong:0,refused:0,unsupported:0};z.cases++;if(result.value===null)z.refused++;else if(unknown)z.unsupported++;else z[result.value===truth?"correct":"wrong"]++}
function evaluate(seed){
 let plant=physicalPlant(),worlds=Array.from({length:4},(_,i)=>createWorld(seed,i)),modes=["frozen","overwrite","versioned","graph"],mem=Object.fromEntries(modes.map(m=>[m,new Memory(m)])),history=[],phases=[];
 for(let i=0;i<worlds.length;i++){
  let preUpdate={};if(i>0)for(let m of modes){let o={};for(let u of IDS.slice(2)){let a=actualQuery(worlds[i],u,["a","b"]);tally(o,"before_admission",mem[m].choose(a.p,a.b,a.r,a.q),actualTruth(worlds[i],u,["a","b"]),true)}preUpdate[m]=o}
  let t=collectTrain(plant,worlds[i],seed,i),v=buildVersion(t);history.push({surface:v.surface,signature:v.signature,knownPaths:v.knownPaths,details:v.details});for(let m of modes)mem[m].admit(v);
  let rows={};for(let m of modes){let o={};rows[m]=o;for(let j=0;j<=i;j++)for(let u of IDS.slice(2))for(let path of PATHS){if(history[j].knownPaths.has([u,...path].join("|")))continue;
    let a=actualQuery(worlds[j],u,path),truth=actualTruth(worlds[j],u,path);tally(o,j===i?"new_current":j<i-CAPACITY+1?"evicted_old":"known_old",mem[m].choose(a.p,a.b,a.r,a.q),truth);
    if(j<i&&history[j].surface===history[i].surface){let b=actualQuery(worlds[j],u,path,false);tally(o,"missing_witness_same_surface",mem[m].choose(b.p,b.b,b.r,b.q),truth,true)}
  }}
  phases.push({i,preUpdate,actualFitPaths:t.fitPaths.length,actualQualificationPaths:t.qualPaths.length,details:v.details,rows,storage:Object.fromEntries(modes.map(m=>[m,mem[m].storage()]))})
 }
 // New same-signature irregular drift at one unobserved source, no available boundary evidence can distinguish.
 let fresh=createWorld(seed,4),freshRows={};for(let m of modes){let o={};for(let w of [fresh,{...fresh,surface:"new-observed-surface"}])for(let u of IDS.slice(2)){let a=actualQuery(w,u,["a","b"]);tally(o,"fresh_unadmitted",mem[m].choose(a.p,a.b,a.r,a.q),actualTruth(w,u,["a","b"]),true)}freshRows[m]=o}
 let origin=worlds[3],u=IDS.find(x=>x>1&&!history[3].knownPaths.has([x,"a"].join("|"))),actualStep=origin.step;
 let alias={...origin,step:(i,op)=>i===u&&op==="a"?(actualStep(i,op)+1)%IDS.length:actualStep(i,op)};
 let before=actualQuery(origin,u,["a"]),after=actualQuery(alias,u,["a"]),truth=actualTruth(alias,u,["a"]);assert(probeSignature(before.b,before.r)===probeSignature(after.b,after.r),"actual signature collision");
 let adversary=Object.fromEntries(modes.map(m=>[m,mem[m].choose(after.p,after.b,after.r,after.q)]));
 // Independent actual observed same signature and different operator law: no retrospective changes.
 // A different affine operator agreeing at probe source 0 and preserving b probe,
 // but altered shear by 1; fixed translation compensates exact source 0.
 let x0=origin.sense(0),reg=new Map(IDS.map(i=>[key(origin.sense(i)),i]));
 let changed={...origin,step:(i,op)=>op==="a"?reg.get(key([mod(origin.sense(actualStep(i,op))[0]+origin.sense(i)[1]-x0[1]),origin.sense(actualStep(i,op))[1]])):op==="a-"?reg.get(key([mod(origin.sense(actualStep(i,op))[0]-origin.sense(i)[1]+x0[1]),origin.sense(actualStep(i,op))[1]])):actualStep(i,op)};
 let t2=collectTrain(plant,changed,seed,4),vv=buildVersion(t2);assert(vv.signature===history[3].signature,"observed signature collision with new actual evidence");
 for(let m of modes)mem[m].admit(vv);
 let conflictRows={};for(let m of modes){let o={};for(let w of [origin,changed])for(let u of IDS.slice(2)){let a=actualQuery(w,u,["a","b"]);tally(o,"same_signature",mem[m].choose(a.p,a.b,a.r,a.q),actualTruth(w,u,["a","b"]),true)}let old=actualQuery(worlds[2],8,["a","b"]);tally(o,"unrelated_old",mem[m].choose(old.p,old.b,old.r,old.q),actualTruth(worlds[2],8,["a","b"]));conflictRows[m]=o}
 return {seed,phases,freshRows,adversary:{truth,source:u,result:adversary},conflictRows,conflictVersionQualified:vv.approved,changes:Object.fromEntries(modes.map(m=>[m,mem[m].changes])),finalStorage:Object.fromEntries(modes.map(m=>[m,mem[m].storage()]))}
}
function runC8(){return {seeds:CSEEDS,capacity:CAPACITY,scope:"detached synthetic physical observed chart version, no hidden regime ID",runs:CSEEDS.map(evaluate)}}
return runC8();