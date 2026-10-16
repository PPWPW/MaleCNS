import {spawn} from 'node:child_process';
import {readFile,writeFile,mkdtemp} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join,resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const profile=await mkdtemp(join(tmpdir(),'malecns-cube-qa-'));
const browser=spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',[
  '--headless=new','--disable-gpu','--no-first-run','--no-default-browser-check',
  '--remote-debugging-port=0',`--user-data-dir=${profile}`,'about:blank'
],{stdio:'ignore',windowsHide:true});
let ws;
try {
  let port;
  for(let i=0;i<100;i++){try{port=(await readFile(join(profile,'DevToolsActivePort'),'utf8')).split('\n')[0];break;}catch{await wait(100);}}
  if(!port)throw new Error('Chrome debugging endpoint did not start');
  const targets=await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  ws=new WebSocket(targets.find(t=>t.type==='page').webSocketDebuggerUrl);
  await new Promise((resolve,reject)=>{ws.addEventListener('open',resolve,{once:true});ws.addEventListener('error',reject,{once:true});});
  let id=0;const pending=new Map(),errors=[];
  ws.addEventListener('message',event=>{
    const data=JSON.parse(event.data);
    if(data.id){const handlers=pending.get(data.id);if(!handlers)return;pending.delete(data.id);data.error?handlers.reject(data.error):handlers.resolve(data.result);}
    if(data.method==='Runtime.exceptionThrown')errors.push(data.params.exceptionDetails);
  });
  const send=(method,params={})=>new Promise((resolve,reject)=>{const call=++id;pending.set(call,{resolve,reject});ws.send(JSON.stringify({id:call,method,params}));});
  const evaluate=async expression=>{
    const result=await send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true});
    if(result.exceptionDetails)throw new Error(JSON.stringify(result.exceptionDetails));
    return result.result.value;
  };
  await send('Runtime.enable');await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride',{width:1360,height:1080,deviceScaleFactor:1,mobile:false});
  await send('Page.navigate',{url:pathToFileURL(resolve(process.argv[2] ?? 'runs/cube-visualizer.html')).href});
  for(let i=0;i<50;i++){if(await evaluate('typeof window.cubeDemo === "object"'))break;await wait(100);}
  await wait(200);
  await writeFile('runs/visualizer-desktop.png',Buffer.from((await send('Page.captureScreenshot',{captureBeyondViewport:true})).data,'base64'));
  await evaluate("void window.cubeDemo.play(['R'])");await wait(150);
  await writeFile('runs/visualizer-turn.png',Buffer.from((await send('Page.captureScreenshot',{captureBeyondViewport:true})).data,'base64'));
  await wait(500);
  await send('Emulation.setEmulatedMedia',{features:[{name:'prefers-reduced-motion',value:'reduce'}]});
  // Reload so the page adopts the media preference at initialization.
  await send('Page.reload');await wait(300);
  const checks=await evaluate(`(async()=>{
    const demo=window.cubeDemo,boot=JSON.parse(document.getElementById('cube-bootstrap').textContent),results=[];
    const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
    const assert=(condition,label)=>{if(!condition)throw new Error(label);results.push(label);};
    const apply=(s,m)=>boot.permutations[boot.allowedMoves.indexOf(m)].map(i=>s[i]);
    const inverse=m=>m.endsWith('2')?m:m.endsWith("'")?m.slice(0,-1):m+"'";
    const settle=async()=>{for(let i=0;i<100;i++){if(!document.getElementById('reset').disabled)return;await new Promise(r=>setTimeout(r,20));}throw new Error('animation did not settle');};
    const initial=boot.episode.scramble.reduce((s,m)=>apply(s,m),boot.solved.slice());assert(equal(initial,demo.getState()),'initial scramble loads correctly');
    if(boot.episode.moves.length){await demo.play();assert(equal(demo.getState(),boot.episode.moves.reduce((s,m)=>apply(s,m),initial)),'exported model/manual path plays correctly');}
    for(const move of boot.allowedMoves){demo.reset();await demo.play([move]);assert(equal(demo.getState(),apply(boot.solved,move)),move+' uses training permutation');await demo.play([inverse(move)]);assert(equal(demo.getState(),boot.solved),move+' inverse restores state');}
    for(const face of boot.faces){demo.reset();await demo.play([face,face,face,face]);assert(equal(demo.getState(),boot.solved),face+' four quarter turns');}
    demo.loadEpisode({scramble:'R U F',moves:"F' U' R'",metadata:{source:'test',label:'QA'}});await demo.play();assert(equal(demo.getState(),boot.solved),'scramble + replay restores cube');
    document.getElementById('previous').click();await settle();assert(!equal(demo.getState(),boot.solved),'previous step undoes last action');
    document.getElementById('next').click();await settle();assert(equal(demo.getState(),boot.solved),'next step reapplies action');
    const episode=demo.getEpisode();demo.reset();demo.loadEpisode(JSON.parse(JSON.stringify(episode)));await demo.play();assert(equal(demo.getState(),boot.solved),'JSON roundtrip preserves replay');
    const before=demo.getState();try{demo.loadEpisode({scramble:'R bad',moves:[]});throw new Error('invalid move accepted');}catch(error){assert(error.message!=='invalid move accepted' && equal(before,demo.getState()),'invalid import leaves cube intact');}
    demo.reset();document.querySelector('#face-controls button').click();await settle();assert(equal(demo.getState(),apply(boot.solved,'U')),'manual face button');document.getElementById('undo').click();await settle();assert(equal(demo.getState(),boot.solved),'manual undo');
    demo.loadEpisode({scramble:[],moves:Array(30).fill('R'),metadata:{source:'test'}});const playing=demo.play();await new Promise(r=>setTimeout(r,50));demo.pause();const paused=await playing;assert(equal(paused.state,demo.getState()) && !document.getElementById('reset').disabled,'pause promise waits for a consistent state');await settle();assert(Number(document.getElementById('counter').textContent.split('/')[0])<30,'pause stops before final action');await demo.play();assert(equal(demo.getState(),apply(apply(boot.solved,'R'),'R')),'resume finishes remaining actions');
    demo.reset();document.getElementById('reset').focus();document.getElementById('reset').dispatchEvent(new KeyboardEvent('keydown',{key:'R',bubbles:true}));await settle();assert(equal(demo.getState(),apply(boot.solved,'R')),'keyboard face turn works after button focus');
    demo.reset();document.getElementById('scramble-length').value='5';document.getElementById('scramble').click();await settle();const scrambled=demo.getState();assert(!equal(scrambled,boot.solved),'scramble animates a mixed cube');document.getElementById('restore').click();await settle();assert(equal(demo.getState(),boot.solved),'inverse-history restoration');
    assert(document.documentElement.scrollWidth<=innerWidth,'desktop has no horizontal overflow');
    demo.loadEpisode({scramble:[],moves:[],metadata:{source:'manual/demo',label:'手动动作演示'}});
    return results;
  })()`);
  await send('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});await wait(200);
  const mobile=await evaluate('({overflow:document.documentElement.scrollWidth>innerWidth,width:innerWidth,canvas:document.getElementById("cube").getBoundingClientRect().width})');
  if(mobile.overflow)throw new Error('Mobile horizontal overflow');
  await writeFile('runs/visualizer-mobile.png',Buffer.from((await send('Page.captureScreenshot',{captureBeyondViewport:true})).data,'base64'));
  if(errors.length)throw new Error('Browser errors: '+JSON.stringify(errors));
  console.log(JSON.stringify({passed:checks.length,checks,mobile,screenshots:['runs/visualizer-desktop.png','runs/visualizer-mobile.png']},null,2));
  await send('Browser.close').catch(()=>{});
} finally {if(ws)ws.close();browser.kill();}
