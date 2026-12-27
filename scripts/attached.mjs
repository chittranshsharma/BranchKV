// Use installed viewer tooling. Run only against scripts/attached.py.
import { createRequire } from "node:module";
import { writeFile } from "node:fs/promises";
const { chromium } = createRequire(new URL("../web/package.json", import.meta.url))("@playwright/test");
const browser = await chromium.launch({channel:"chromium"});
try {
  const viewport={width:1440,height:900};
  const page=await browser.newPage({viewport});
  const errors=[];
  page.on("pageerror", e=>errors.push(e.message));
  let outcome, events=0, writes=0;
  const runs=new Set();
  page.on("websocket",ws=>ws.on("framereceived",({payload})=>{
    for(const e of JSON.parse(payload).events??[]){
      events++;
      if(e.type==="append") {runs.add(e.run); writes++;}
      if(e.op==="measure" && e.status) outcome=e;
    }
  }));
  await page.goto("http://127.0.0.1:8767/?measure=1");
  await page.waitForFunction(()=>document.querySelector("canvas")?.frameTimes?.length>20);
  const {renderer,backend}=await page.evaluate(async()=>{
    const canvas=document.querySelector("canvas");
    const gl=canvas.getContext("webgl2");
    const ext=gl.getExtension("WEBGL_debug_renderer_info");
    const renderer=ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    const {run,config}=await (await fetch("/api/snapshot")).json();
    const res=await fetch("/api/command",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({action:"prefill",target:"measure",run,command:"measure"})});
    if(!res.ok) throw Error("Benchmark start rejected");
    canvas.frameTimes.length=0;
    return {renderer,backend:config.backend};
  });
  const deadline=Date.now()+120000;
  while(!outcome && Date.now()<deadline) await page.waitForTimeout(50);
  if(outcome?.status!=="completed" || runs.size!==7 || errors.length) throw Error(JSON.stringify({outcome,errors,events,writes,runs:runs.size}));
  const ts=await page.evaluate(()=>document.querySelector("canvas").frameTimes);
  if(ts.length<10) throw Error("Insufficient WebGL frames");
  const periods=ts.slice(1).map((t,i)=>t-ts[i]).sort((a,b)=>a-b);
  const p=q=>periods[Math.ceil(q*periods.length)-1];
  const result={backend,viewport,renderer,chromium:browser.version(),events,writes,runs:runs.size,
    frames:ts.length,p50_ms:p(.5),p95_ms:p(.95),frame_timestamps_ms:ts};
  await writeFile("artifacts/attached/browser-"+backend+".json", JSON.stringify(result,null,2));
  console.log(backend,renderer,ts.length, "frames", p(.5), p(.95));
} finally {await browser.close()}
