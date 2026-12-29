const fs=require("fs"),crypto=require("crypto"),zlib=require("zlib"),path=require("path");
const read=p=>fs.readFileSync(path.join(__dirname,p),"utf8");
const {BindingCore}=Function(read("role_core_FINAL2.js"))();
const raw=Function("BindingCore",read("role_harness_FINAL2.js"))(BindingCore);
const tests=Function("output",read("role_tests_FINAL.js"))(raw);
const sha=b=>crypto.createHash("sha256").update(b).digest("hex");
const manifest=JSON.parse(read("MANIFEST.json"));
for(const x of raw){const buffer=Buffer.from(JSON.stringify(x));const expected=manifest.raw.find(y=>y.seed===x.seed).sha;if(sha(buffer)!==expected)throw Error("replay bytes mismatch "+x.seed);const p=path.join(__dirname,"raw_"+x.seed+".json.gz");if(fs.existsSync(p)&&!buffer.equals(zlib.gunzipSync(fs.readFileSync(p))))throw Error("raw mismatch");console.log(x.seed,sha(buffer),buffer.length)}
console.log(tests);
