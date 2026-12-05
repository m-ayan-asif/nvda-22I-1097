"""Single-page demo UI served at ``/`` (inline so packaging cannot drop it)."""

PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NVDA market intelligence - 22I-1097</title>
<style>
:root{--bg:#0f1115;--card:#171a21;--line:#2a2f3a;--fg:#e6e8ee;--mute:#9aa3b2;--ok:#3fb950;--warn:#d29922;--bad:#f85149;--acc:#4c8dff}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--fg)}
header{padding:16px 24px;border-bottom:1px solid var(--line);display:flex;gap:16px;align-items:center;flex-wrap:wrap}
header h1{font-size:17px;margin:0}header .sp{flex:1}
main{padding:20px 24px;display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(320px,1fr))}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px}
.card h2{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--mute);margin:0 0 10px}
dl{display:grid;grid-template-columns:max-content 1fr;gap:6px 14px;margin:0}dt{color:var(--mute)}dd{margin:0;word-break:break-all;font-variant-numeric:tabular-nums}
.pill{display:inline-block;padding:2px 9px;border-radius:99px;font-size:12px;font-weight:600;border:1px solid var(--line)}
.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}
button{background:var(--acc);color:#fff;border:0;border-radius:7px;padding:9px 14px;font-weight:600;cursor:pointer}
button.sec{background:transparent;border:1px solid var(--line);color:var(--fg)}button:disabled{opacity:.5;cursor:default}
table{width:100%;border-collapse:collapse;font-size:12.5px}td,th{padding:5px 6px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{color:var(--mute);font-weight:500}
.wide{grid-column:1/-1}a{color:var(--acc)}code{font-size:12px}
#modal{position:fixed;inset:0;background:rgba(0,0,0,.6);display:flex;align-items:center;justify-content:center;padding:16px}
#modal.hidden{display:none}
.dlg{background:var(--card);border:1px solid var(--line);border-radius:12px;max-width:480px;width:100%;padding:22px}
.dlg h2{margin:0 0 4px;font-size:18px}.dlg p{color:var(--mute);margin:0 0 16px}
label{display:block;font-size:12.5px;color:var(--mute);margin:10px 0 4px}
input{width:100%;padding:9px 10px;border-radius:7px;border:1px solid var(--line);background:#0c0e12;color:var(--fg);font:inherit}
.row{display:flex;gap:10px;justify-content:flex-end;margin-top:18px}#err{color:var(--bad);min-height:1.2em;margin-top:10px;font-size:13px}
pre{white-space:pre-wrap;word-break:break-all;margin:0;font-size:12px;max-height:260px;overflow:auto}
</style></head><body>
<header><h1>NVDA next-session direction service</h1><span class="pill" id="mode">-</span>
<span class="sp"></span><button class="sec" id="openBtn">Connect market API</button><button class="sec" id="stopBtn" disabled>Stop replay</button></header>
<main>
 <section class="card"><h2>Agent</h2><dl id="agent"></dl></section>
 <section class="card"><h2>Latest prediction</h2><pre id="pred">none yet</pre></section>
 <section class="card"><h2>Endpoints</h2><dl>
  <dt>Status</dt><dd><a href="/agent/status" target="_blank">/agent/status</a></dd>
  <dt>Prediction</dt><dd><a href="/prediction/latest" target="_blank">/prediction/latest</a></dd>
  <dt>Readiness</dt><dd><a href="/ready" target="_blank">/ready</a> &middot; <a href="/health" target="_blank">/health</a></dd>
  <dt>Metrics</dt><dd><a href="/metrics" target="_blank">/metrics</a> (Prometheus)</dd>
  <dt>API docs</dt><dd><a href="/docs" target="_blank">/docs</a></dd></dl>
  <p style="color:var(--mute);font-size:12.5px;margin:12px 0 0">The agent polls the market API on its own: it predicts once per event, abstains on invalid data, checks drift and data quality, retrains and gates new models without manual steps.</p></section>
 <section class="card wide"><h2>Recent agent events</h2><table><thead><tr><th>time (UTC)</th><th>event</th><th>action</th><th>outcome</th><th>model</th></tr></thead><tbody id="events"></tbody></table></section>
</main>
<div id="modal"><form class="dlg" id="form" autocomplete="off">
 <h2>Connect the market API</h2>
 <p>Enter the market API base URL. The service checks it with <code>/v1/session</code>, picks up the active session, switches to replay mode and runs the full loop on its own.</p>
 <label for="url">Market API base URL</label><input id="url" placeholder="https://market-api.example" required>
 <details style="margin-top:10px"><summary style="color:var(--mute);cursor:pointer;font-size:12.5px">Advanced (optional)</summary>
 <label for="token">Bearer token (blank = server default / none)</label><input id="token" type="password">
 <label for="sid">Session ID (blank = use the API's active session)</label><input id="sid"></details>
 <div id="keyrow" style="display:none"><label for="ckey">Control key</label><input id="ckey" type="password"></div>
 <div id="err"></div>
 <div class="row"><button type="button" class="sec" id="cancel">Just browse</button><button type="submit" id="go">Validate and start</button></div>
</form></div>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s==null?'-':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let info={};
async function j(u,o){const r=await fetch(u,o);let b={};try{b=await r.json()}catch(e){}return [r.status,b]}
function show(m){$('modal').classList.toggle('hidden',!m);if(m)$('url').focus()}
async function refresh(){
 const [,i]=await j('/control/info');info=i;
 $('mode').textContent=i.mode==='replay'?'replay: '+(i.session_id||''):'offline';
 $('mode').className='pill '+(i.mode==='replay'?'ok':'warn');
 $('stopBtn').disabled=i.mode!=='replay';$('keyrow').style.display=i.control_key_required?'block':'none';
 const [,s]=await j('/agent/status');
 const keys=['state','data_mode','session_id','last_event_id','last_action','last_receipt_id','model_version','serving_kind','drift_detected','retrain_running','retrain_pending','config_error','agent_error'];
 $('agent').innerHTML=keys.filter(k=>k in s).map(k=>{let v=s[k];let c='';
  if(k==='drift_detected')c=v?'warn':'ok';if(k==='state')c=/ERROR/.test(v)?'bad':'ok';
  return `<dt>${esc(k)}</dt><dd class="${c}">${esc(v)}</dd>`}).join('');
 const [ps,p]=await j('/prediction/latest');$('pred').textContent=ps===200?JSON.stringify(p,null,2):'none yet';
 const [,e]=await j('/control/events');
 $('events').innerHTML=(e.events||[]).slice().reverse().map(r=>`<tr><td>${esc(r.timestamp_utc)}</td><td>${esc(r.event_id)}</td><td>${esc(r.action)}</td><td>${esc(r.outcome)}</td><td>${esc(r.model_version)}</td></tr>`).join('');
}
$('form').onsubmit=async ev=>{ev.preventDefault();$('err').textContent='';$('go').disabled=true;$('go').textContent='Checking...';
 const h={'Content-Type':'application/json'};if($('ckey').value)h['X-Control-Key']=$('ckey').value;
 const [st,b]=await j('/control/start',{method:'POST',headers:h,body:JSON.stringify({market_api_url:$('url').value,market_api_token:$('token').value,session_id:$('sid').value})});
 $('go').disabled=false;$('go').textContent='Validate and start';
 if(st===200){$('token').value='';show(false);refresh()}else{$('err').textContent=b.detail||b.message||('HTTP '+st)}};
$('cancel').onclick=()=>show(false);$('openBtn').onclick=()=>show(true);
$('stopBtn').onclick=async()=>{if(!confirm('Stop the replay agent and return to offline mode?'))return;
 const h={};if($('ckey').value)h['X-Control-Key']=$('ckey').value;const [st,b]=await j('/control/stop',{method:'POST',headers:h});
 if(st!==200)alert(b.detail||('HTTP '+st));refresh()};
(async()=>{await refresh();show(info.mode!=='replay');setInterval(refresh,3000)})();
</script></body></html>
"""
