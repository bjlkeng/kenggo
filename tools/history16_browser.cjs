// Chromium DevTools over pipes keeps this offline check free of a web server.
const fs = require('node:fs/promises');
const {spawn} = require('node:child_process');
const {pathToFileURL} = require('node:url');
const [chrome, page, profile, width, theme, screenshot] = process.argv.slice(2);
const child = spawn(chrome, ['--headless', '--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage',
  '--disable-background-networking', '--no-first-run', '--no-default-browser-check',
  '--host-resolver-rules=MAP * ~NOTFOUND', '--remote-debugging-pipe', '--user-data-dir='+profile],
  {stdio:['ignore','ignore','pipe','pipe','pipe']});
let next=0, buffer='', session;
const pending=new Map(), errors=[];
child.stderr.resume();
child.stdio[4].on('data',chunk=>{
  buffer+=chunk.toString();
  for(let end;(end=buffer.indexOf('\0'))>=0;){
    const message=JSON.parse(buffer.slice(0,end));buffer=buffer.slice(end+1);
    if(message.id&&pending.has(message.id)){const {resolve,reject}=pending.get(message.id);pending.delete(message.id);message.error?reject(Error(JSON.stringify(message.error))):resolve(message.result);}
    if(message.method==='Runtime.exceptionThrown')errors.push(message.params.exceptionDetails.text);
  }
});
const send=(method,params={},target=session)=>new Promise((resolve,reject)=>{
  const id=++next;pending.set(id,{resolve,reject});child.stdio[3].write(JSON.stringify({id,method,params,...(target?{sessionId:target}:{})})+'\0');
});
const deadline=setTimeout(()=>{child.kill('SIGKILL');process.exitCode=1;},80000);
(async()=>{
 try{
  const {targetId}=await send('Target.createTarget',{url:'about:blank'});
  session=(await send('Target.attachToTarget',{targetId,flatten:true})).sessionId;
  await send('Page.enable');await send('Runtime.enable');
  await send('Emulation.setDeviceMetricsOverride',{width:Number(width),height:1000,deviceScaleFactor:1,mobile:false});
  await send('Emulation.setEmulatedMedia',{features:[{name:'prefers-color-scheme',value:theme}]});
  await send('Page.navigate',{url:pathToFileURL(page).href});
  const result=await send('Runtime.evaluate',{expression:`new Promise((resolve,reject)=>{const started=Date.now();function read(){const node=document.getElementById('browser-check-result');if(node)resolve(node.textContent);else if(Date.now()-started>60000)reject(Error('No browser result'));else setTimeout(read,100);}read();})`,awaitPromise:true,returnByValue:true});
  if(result.exceptionDetails)throw Error(JSON.stringify(result.exceptionDetails));
  const checks=JSON.parse(result.result.value);checks.console_errors=errors;
  if(errors.length)checks.status='failed';
  await send('Runtime.evaluate',{expression:"document.getElementById('browser-check-result').remove();document.getElementById('replay-title').scrollIntoView()"});
  const png=await send('Page.captureScreenshot',{format:'png'});await fs.writeFile(screenshot,Buffer.from(png.data,'base64'));
  process.stdout.write(JSON.stringify(checks));
 }catch(error){process.stderr.write(String(error));process.exitCode=1;}
 finally{clearTimeout(deadline);child.kill('SIGTERM');}
})();
