// C6 detached synthetic test: raw grounded identity/coordinate sensory fixture; no native.
const assert=(x,m)=>{if(!x)throw Error(m)};
const N=6,IDS=Array.from({length:36},(_,i)=>i),CUES=["shift","swap","back"];
const SEEDS=[223,227,229]; const PROBES=[[0,"swap",1],[1,"shift",1],[2,"back",1],[3,"swap",2],[4,"shift",2],[5,"back",3],[6,"shift",4],[7,"swap",4]];
function rng(seed){let s=seed>>>0;return()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
function shuffle(a,r){a=[...a];for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
function world(map){let inv=new Map(map.map((xy,i)=>[xy.join(","),i]));return {sense:u=>map[u],step:(u,c)=>{let [x,y]=map[u];let z=c==="shift"?[(x+1)%N,y]:c==="back"?[(x+N-1)%N,y]:[y,x];return inv.get(z.join(","))}}}
const coordinates=IDS.map(i=>[Math.floor(i/N),i%N]);
const trainCoord=xy=>((xy[1]-xy[0]+N)%N)<2;
function trainEpisodes(w){return Array.from({length:2},()=>({sensor:IDS.map(u=>[u,w.sense(u)]),rows:IDS.filter(u=>trainCoord(w.sense(u))).flatMap(u=>CUES.map(c=>[u,c,w.step(u,c)])),fingerprint:PROBES.map(([u,c])=>w.step(u,c))}))}
function linSolve(a,b){a=a.map((r,i)=>[...r,b[i]]);const n=b.length;for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(a[j][i])>Math.abs(a[p][i]))p=j;[a[i],a[p]]=[a[p],a[i]];assert(Math.abs(a[i][i])>1e-12,"singular");let q=a[i][i];for(let k=i;k<=n;k++)a[i][k]/=q;for(let j=0;j<n;j++)if(j!==i){let v=a[j][i];for(let k=i;k<=n;k++)a[j][k]-=v*a[i][k]}}return a.map(r=>r[n])}
function features(x){let v=Array(2*N).fill(0);v[x[0]]=1;v[N+x[1]]=1;return v}
function fit(episodes,kind){
 const sens=new Map(episodes.flatMap(e=>e.sensor)),rows=episodes.flatMap(e=>e.rows), inv=new Map([...sens].map(([u,xy])=>[xy.join(","),u]));
 const models=new Map();
 for(let c of CUES){let rs=rows.filter(r=>r[1]===c),direct=new Map(),conf=false;for(let [u,_,v]of rs){if(direct.has(u)&&direct.get(u)!==v)conf=true;direct.set(u,v)}if(conf)continue;
 if(kind==="graph"){models.set(c,u=>direct.get(u)??null);continue}
 if(kind==="chart"){
  let fits=[0,1].map(j=>[0,1].map(k=>{let m=new Map();for(let [u,_,v]of rs){let x=sens.get(u)[k],y=sens.get(v)[j];if(m.has(x)&&m.get(x)!==y)return null;m.set(x,y)}return [k,m]}).filter(Boolean));
  models.set(c,u=>{let xy=sens.get(u);let z=fits.map(fs=>{let s=new Set(fs.map(([k,m])=>m.get(xy[k])));return s.size===1?[...s][0]:undefined});return z.includes(undefined)?null:inv.get(z.join(","))??null});continue}
 let xs=rs.map(r=>features(sens.get(r[0]))),ys=rs.map(r=>features(sens.get(r[2]))),d=2*N;
 let A=Array.from({length:d},(_,i)=>Array.from({length:d},(_,j)=>xs.reduce((s,x)=>s+x[i]*x[j],0)+(i===j?1e-7:0)));
 let W=Array.from({length:d},(_,j)=>linSolve(A,Array.from({length:d},(_,i)=>xs.reduce((s,x,k)=>s+x[i]*ys[k][j],0))));
 models.set(c,u=>{let x=features(sens.get(u)),y=W.map(w=>w.reduce((s,v,i)=>s+v*x[i],0));let scores=IDS.map(v=>[features(sens.get(v)).reduce((s,z,i)=>s+(z-y[i])**2,0),v]).sort((a,b)=>a[0]-b[0]);return scores[0][0]<1e-5&&scores[1][0]-scores[0][0]>0.5?scores[0][1]:null});
 }
 return {step:(u,c)=>models.has(c)?models.get(c)(u):null,observed:(u,c)=>rows.some(r=>r[0]===u&&r[1]===c)}
}
function learn(ep,kind){let groups=new Map();for(let e of ep){let k=e.fingerprint.join(",");if(!groups.has(k))groups.set(k,[]);groups.get(k).push(e)}return [...groups.values()].filter(g=>g.length===2).map(g=>fit(g,kind))}
function makeSource(w,switchAt=-1,other=null){let tick=0,boundary=0,issued=[],active=w;return {observe:(idx)=>{if(tick===switchAt){boundary++;active=other}let [u,c,cost]=PROBES[idx],r=Object.freeze({idx,u,c,cost,boundary,tick:++tick,after:active.step(u,c)});issued.push(r);return r},owns:(r)=>issued[r.tick-1]===r,latest:()=>issued.at(-1),boundary:()=>boundary}}
function policy(models,source,query,mode,seed,budget=6){
 let cand=models.map((_,i)=>i),pending=PROBES.map((_,i)=>i),r=rng(seed),events=[],cost=0,positive=new Map(cand.map(c=>[c,0]));let boundary=source.boundary();
 while(pending.length){
  let affordable=pending.filter(i=>cost+PROBES[i][2]<=budget);if(!affordable.length)break;
  if(mode==="fixed")affordable=affordable.filter(i=>i<2);if(!affordable.length)break;
  let idx;
  if(mode==="active"){let score=i=>{let [u,c,k]=PROBES[i],vs=cand.map(j=>models[j].step(u,c)),counts=new Map();for(let v of vs)if(v!==null)counts.set(v,(counts.get(v)||0)+1);let unk=vs.filter(v=>v===null).length,largest=Math.max(0,...counts.values())+unk;return [(cand.length-largest)/k,vs.filter(v=>v!==null).length/k]};idx=affordable.sort((a,b)=>{let x=score(a),y=score(b);return y[0]-x[0]||y[1]-x[1]||PROBES[a][2]-PROBES[b][2]||a-b})[0]}
  else if(mode==="random")idx=affordable[Math.floor(r()*affordable.length)];
  else idx=affordable.sort((a,b)=>PROBES[a][2]-PROBES[b][2]||a-b)[0];
  let rec=source.observe(idx);cost+=rec.cost;
  if(!source.owns(rec)||source.latest()!==rec||rec.boundary!==boundary||rec.tick!==events.length+1)return {value:null,status:"boundary_or_source",count:events.length+1,cost};
  events.push(rec);pending=pending.filter(i=>i!==idx);
  cand=cand.filter(j=>{let y=models[j].step(rec.u,rec.c);if(y===rec.after){positive.set(j,positive.get(j)+1);return true}return y===null});
  if(!cand.length)return {value:null,status:"no_supported_context",count:events.length,cost};
  if(cand.length===1&&positive.get(cand[0])>=2&&mode!=="all"){let v=models[cand[0]].step(...query);return {value:v,status:v===null?"unknown_relation":"conditional_candidate",count:events.length,cost}}
 }
 if(cand.length===1&&positive.get(cand[0])>=2){let v=models[cand[0]].step(...query);return {value:v,status:v===null?"unknown_relation":"conditional_candidate",count:events.length,cost}}
 return {value:null,status:"unresolved",count:events.length,cost}
}
function fixture(seed){let r=rng(seed),maps=Array.from({length:5},()=>shuffle(coordinates,r));let base=world(maps[0]);let preserve=new Set(PROBES.slice(0,2).flatMap(([u,c])=>[u,base.step(u,c)]));let vary=IDS.filter(u=>!preserve.has(u));for(let j=1;j<4;j++){let v=shuffle(vary.map(u=>maps[0][u]),r);let m=[...maps[0]];vary.forEach((u,i)=>m[u]=v[i]);maps[j]=m;}let known=maps.slice(0,4).map(world),unknown=world(maps[4]);assert(known.every(w=>PROBES.slice(0,2).every(([u,c])=>w.step(u,c)===base.step(u,c))),"shared cheap endpoints");let keep=new Set(PROBES.flatMap(([u,c])=>[u,known[0].step(u,c)])),free=IDS.filter(u=>!keep.has(u));assert(free.length>=2,"alias construction");let alter=[...maps[0]];[alter[free[0]],alter[free[1]]]=[alter[free[1]],alter[free[0]]];let alias=world(alter);assert(PROBES.every(([u,c])=>alias.step(u,c)===known[0].step(u,c)),"alias exact");return {known,unknown,alias,ep:known.flatMap(trainEpisodes),free}}
function run(){let result={seeds:SEEDS,scope:"C6b: fixed constrained known worlds share first two actual probe endpoints; full actual training fingerprint; open-world unsupported remains",runs:[]};for(let seed of SEEDS){let f=fixture(seed),row={seed,groups:{},results:{},aliasChanged:0};for(let u of IDS.slice(8))for(let c of CUES)if(f.alias.step(u,c)!==f.known[0].step(u,c))row.aliasChanged++;
 for(let kind of ["chart","dense","graph"]){let m=learn(f.ep,kind);row.groups[kind]=m.length;for(let mode of ["active","random","cheap","fixed","all"]){for(let [name,ws] of [["known",f.known],["unknown",[f.unknown]],["alias",[f.alias]],["switch",[f.known[0]]]]){let o={cases:0,correct:0,wrong:0,refused:0,unsupported:0,observedCorrectUnsupported:0,acquisitions:0,cost:0};for(let [wi,w]of ws.entries())for(let u of IDS.slice(8))for(let c of CUES){if(name==="known"&&trainCoord(w.sense(u)))continue;let q=[u,c],s=makeSource(w,name==="switch"?1:-1,f.known[1]),d=policy(m,s,q,mode,seed+u*31+wi*701+CUES.indexOf(c),mode==="all"?18:6);o.cases++;o.acquisitions+=d.count;o.cost+=d.cost;if(d.value===null)o.refused++;else if(name==="known")o[d.value===w.step(...q)?"correct":"wrong"]++;else{o.unsupported++;if(d.value===w.step(...q))o.observedCorrectUnsupported++}}row.results[[kind,mode,name].join(":")]=o}}}result.runs.push(row)}return result}
return run();