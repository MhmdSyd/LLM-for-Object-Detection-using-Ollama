const $ = id => document.getElementById(id);
let current = null, selected = null, timer = null;
// Built-in prompts live only on the server (app/prompts.py); the UI fetches them once.
const EXTRA_IDS = ['ground_prompt', 'falcon_query', 'falcon_backend'];  // sent as one JSON object (extra_json)
let PD = {};
const PROMPT_DEFAULT_KEY = {system_prompt: 'system', agent_prompt: 'agent', ground_prompt: 'ground', falcon_query: 'falcon_query'};
function defaultFor(id){ return id === 'falcon_backend' ? 'auto' : (PD[PROMPT_DEFAULT_KEY[id]] || ''); }
function applyPD(){ Object.keys(PROMPT_DEFAULT_KEY).forEach(id => { $(id).value = defaultFor(id); }); }
function resetPrompts(){ applyPD(); }
fetch('/api/prompt-defaults').then(r=>r.json()).then(d=>{ PD = d; applyPD(); }).catch(()=>{});
function showFiles(){
  const fs = [...$('file').files];
  $('fileInfo').textContent = fs.length ? `${fs.length} file(s) = one run: ` + fs.map(f=>f.name).join(', ')
    : 'Everything you choose becomes ONE run: every PDF page and every image is one page.';
}
async function checkFalcon(){
  const h = $('falconHint'); h.textContent = 'Checking... (the first load can take a minute)';
  try {
    const r = await (await fetch('/api/falcon/check', {method:'POST'})).json();
    h.textContent = r.loaded ? `Falcon is ready (${r.model}).`
      : `Falcon cannot run: ${r.error || (r.torch_installed ? 'unknown reason' : 'PyTorch is not installed')}. Auto mode will use Gemma grounding.`;
  } catch(e){ h.textContent = 'Check failed: ' + e.message; }
}
function modeChanged(){
  const f = $('mode').value === 'falcon';
  $('falconBox').style.display = f ? 'block' : 'none';
  $('agent_prompt').disabled = f; $('coord_mode').disabled = f; $('extract_text').disabled = f;
}
resetPrompts();

async function loadModels(){
  const sel = $('model'); $('modelHint').textContent = 'Loading models...';
  try {
    const r = await fetch('/api/models'); if(!r.ok) throw new Error((await r.json()).detail);
    const models = await r.json(); const prev = sel.value;
    sel.innerHTML = '';
    models.forEach(m => { const o = document.createElement('option'); o.value = m.name; o.textContent = m.name + (m.vision ? '  (vision)' : ''); sel.appendChild(o); });
    if (prev) sel.value = prev;
    $('modelHint').textContent = models.some(m=>m.vision) ? 'Vision-capable models are listed first.' : 'No capability info from Ollama - make sure you pick a vision model.';
  } catch(e){ $('modelHint').textContent = 'Error: ' + e.message; }
}

async function refreshHistory(){
  const runs = await (await fetch('/api/runs')).json();
  runsCache = runs; fillCompare();
  $('history').innerHTML = '';
  if(!runs.length){ $('history').innerHTML = '<div class="hint">No runs yet.</div>'; return; }
  runs.forEach(r => {
    const d = document.createElement('div');
    d.className = 'history-item' + (current && current.id===r.id ? ' active':'');
    d.innerHTML = `<div><b></b><small></small></div><div style="text-align:right"><span class="pill ${r.status}">${r.status}</span><br><a href="#" style="color:#c0392b;font-size:11px">delete</a></div>`;
    d.querySelector('b').textContent = `#${r.id} ${r.filename}`; d.title = r.filename;
    d.querySelector('small').textContent = `${r.model} · ${r.processed}/${r.total_pages} pages · ${r.created_at}`;
    d.onclick = () => openRun(r.id);
    d.querySelector('a').onclick = async e => { e.preventDefault(); e.stopPropagation(); if(!confirm('Delete run #'+r.id+'?')) return;
      await fetch('/api/runs/'+r.id,{method:'DELETE'}); if(current&&current.id===r.id){ current=null; $('runCard').style.display=$('viewCard').style.display='none'; } refreshHistory(); };
    $('history').appendChild(d);
  });
}

async function startRun(){
  $('formErr').textContent = '';
  const files = [...$('file').files];
  if(!files.length){ $('formErr').textContent = 'Choose at least one PDF, JPG or PNG file.'; return; }
  if(!$('model').value){ $('formErr').textContent = 'Choose a model.'; return; }
  const fd = new FormData();
  files.forEach(f => fd.append('files', f)); fd.append('model', $('model').value);
  fd.append('system_prompt', $('system_prompt').value); fd.append('agent_prompt', $('agent_prompt').value);
  fd.append('temperature', $('temperature').value); fd.append('extract_text', $('extract_text').checked);
  fd.append('dpi', $('dpi').value); fd.append('coord_mode', $('coord_mode').value);
  fd.append('max_tokens', $('max_tokens').value); fd.append('page_timeout', $('page_timeout').value);
  fd.append('mode', $('mode').value);
  const extra = {}; EXTRA_IDS.forEach(id => extra[id] = $(id).value); fd.append('extra_json', JSON.stringify(extra));
  $('runBtn').disabled = true;
  try {
    const r = await fetch('/api/runs', {method:'POST', body:fd});
    if(!r.ok) throw new Error((await r.json()).detail || r.statusText);
    const {run_id} = await r.json(); selected = null; openRun(run_id);
  } catch(e){ $('formErr').textContent = e.message; }
  $('runBtn').disabled = false;
}

async function openRun(id){
  clearTimeout(timer);
  const r = await fetch('/api/runs/'+id); if(!r.ok) return;
  const first = !current || current.id !== id;
  current = await r.json();
  if (first) { selected = null; cmp = null; clearTimeout(cmpTimer); $('view_mode').value = current.coord_mode; }
  renderRun(); refreshHistory();
  if(['pending','running'].includes(current.status)) timer = setTimeout(()=>openRun(id), 1500);
}

function renderRun(){
  const r = current, done = r.pages.filter(p=>['done','error'].includes(p.status)).length;
  $('runCard').style.display = 'block';
  $('runTitle').textContent = `Run #${r.id} — ${r.filename}`;
  $('bar').style.width = (r.total_pages ? done/r.total_pages*100 : 0) + '%';
  const stamped = r.pages.filter(p=>p.result && p.result.has_stamp).length;
  $('runMeta').textContent = `${r.status} · ${done}/${r.total_pages||'?'} pages · ${stamped} with stamps · model ${r.model} · temp ${r.temperature} · ${r.dpi} dpi`;
  $('runErr').textContent = r.error || '';
  $('stopBtn').style.display = ['pending','running'].includes(r.status) ? 'inline-block' : 'none';
  const grid = $('grid'); grid.innerHTML = '';
  r.pages.forEach(p => {
    const t = document.createElement('div'); t.className = 'thumb' + (selected===p.page_no?' active':'');
    const has = p.result && p.result.has_stamp;
    const cls = p.status==='error' ? 'err' : p.status==='pending' ? 'wait' : p.status==='running' ? 'run' : (has ? 'yes':'no');
    const txt = p.status==='error' ? 'error' : p.status==='pending' ? '...' : p.status==='running' ? 'running' : (has ? 'stamp ('+p.result.stamp_location.length+')' : 'none');
    t.innerHTML = `<img src="${p.image_url}" loading="lazy"><span class="badge ${cls}">${txt}</span><span class="no">p${p.page_no}</span>`;
    t.onclick = () => { selected = p.page_no; renderRun(); };
    grid.appendChild(t);
  });
  renderPage();
}

// ---- compare two runs of the same PDF: B's outlines are drawn in orange over A's
let runsCache = [], cmp = null, cmpTimer = null;
function fillCompare(){
  const sel = $('cmp_run'), keep = sel.value;
  sel.innerHTML = '<option value="">none</option>';
  runsCache.filter(r => current && r.filename === current.filename && r.id !== current.id).forEach(r => {
    const o = document.createElement('option'); o.value = r.id; o.textContent = `#${r.id} ${r.mode || 'llm'} (${r.status})`; sel.appendChild(o);
  });
  sel.value = [...sel.options].some(o => o.value === keep) ? keep : '';
  if (!sel.value && cmp) cmp = null;
}
async function setCompare(){
  clearTimeout(cmpTimer);
  const id = $('cmp_run').value;
  if (!id) { cmp = null; renderPage(); return; }
  const r = await fetch('/api/runs/' + id); if (!r.ok) { cmp = null; return; }
  cmp = await r.json(); renderPage();
  if (['pending','running'].includes(cmp.status)) cmpTimer = setTimeout(setCompare, 2000);
}
function pagePolys(run, p){
  const r = p && p.result; if (!r) return [];
  if (r.stamp_polygon) return r.stamp_polygon;
  return (r.stamp_location || []).map(loc => {
    const a = toFrac(loc[0], p, run.coord_mode), b = toFrac(loc[1], p, run.coord_mode);
    const x1 = Math.min(a[0],b[0])*p.width, x2 = Math.max(a[0],b[0])*p.width, y1 = Math.min(a[1],b[1])*p.height, y2 = Math.max(a[1],b[1])*p.height;
    return [[x1,y1],[x2,y1],[x2,y2],[x1,y2]];
  });
}
const bboxOf = poly => { const xs = poly.map(q=>q[0]), ys = poly.map(q=>q[1]); return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]; };
function iouOf(a, b){
  const iw = Math.max(0, Math.min(a[2],b[2]) - Math.max(a[0],b[0])), ih = Math.max(0, Math.min(a[3],b[3]) - Math.max(a[1],b[1]));
  const inter = iw*ih, u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter;
  return u > 0 ? inter/u : 0;
}
function drawCompare(p, wrap){
  const info = $('cmpInfo'); info.textContent = '';
  if (!cmp) return;
  const pb = cmp.pages.find(x => x.page_no === p.page_no);
  const A = pagePolys(current, p), B = pagePolys(cmp, pb);
  let matched = 0; const used = new Set();
  A.forEach(a => { let bi = 0, bj = -1; B.forEach((b, j) => { if (used.has(j)) return; const v = iouOf(bboxOf(a), bboxOf(b)); if (v > bi) { bi = v; bj = j; } }); if (bj >= 0 && bi >= 0.5) { matched++; used.add(bj); } });
  info.textContent = `A (red) = run #${current.id} ${current.mode || 'llm'}: ${A.length} stamp(s)  |  B (orange) = run #${cmp.id} ${cmp.mode || 'llm'}: ${B.length} stamp(s)  |  matched: ${matched} (boxes overlap 50% or more)`
    + (pb && pb.status === 'error' ? '  |  B had an error on this page' : '') + (['pending','running'].includes(cmp.status) ? '  |  B still running...' : '');
  const NS = 'http://www.w3.org/2000/svg', svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${p.width} ${p.height}`); svg.setAttribute('preserveAspectRatio', 'none');
  svg.style.cssText = 'position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none';
  B.forEach((poly, i) => {
    const pg = document.createElementNS(NS, 'polygon');
    pg.setAttribute('points', poly.map(q => q.join(',')).join(' ')); pg.setAttribute('fill', 'rgba(245,158,11,.12)');
    pg.setAttribute('stroke', '#f59e0b'); pg.setAttribute('stroke-width', '2'); pg.setAttribute('vector-effect', 'non-scaling-stroke'); svg.appendChild(pg);
    const t = document.createElementNS(NS, 'text'); const bb = bboxOf(poly);
    t.setAttribute('x', bb[2]); t.setAttribute('y', bb[3] + p.width*0.02); t.setAttribute('text-anchor', 'end');
    t.setAttribute('fill', '#d97706'); t.setAttribute('font-size', p.width*0.022); t.setAttribute('font-weight', '700'); t.textContent = 'B' + (i+1); svg.appendChild(t);
  });
  wrap.appendChild(svg);
}

function toFrac(pt, p, mode){
  if(mode==='norm1000') return [pt[0]/1000, pt[1]/1000];
  if(mode==='norm1') return [pt[0], pt[1]];
  return [pt[0]/p.width, pt[1]/p.height];
}

function renderPage(){
  const p = current.pages.find(x=>x.page_no===selected);
  $('viewCard').style.display = p ? 'block' : 'none'; if(!p) return;
  $('viewTitle').textContent = `Page ${p.page_no}` + (p.source ? ` — ${p.source}` : '') + (p.seconds ? ` — ${p.seconds}s` : '');
  const wrap = $('imgwrap'); wrap.innerHTML = '';
  const img = document.createElement('img'); img.src = p.image_url; wrap.appendChild(img);
  const hasPoly = !!(p.result && p.result.stamp_polygon);
  if(hasPoly){  // boxes with pixel coordinates (Falcon + Gemma mode, and older runs)
    const NS = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('viewBox', `0 0 ${p.width} ${p.height}`); svg.setAttribute('preserveAspectRatio', 'none');
    svg.style.cssText = 'position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none';
    const add = (poly, color, dash, label, fill) => {
      const pg = document.createElementNS(NS, 'polygon');
      pg.setAttribute('points', poly.map(q => q.join(',')).join(' '));
      pg.setAttribute('fill', fill); pg.setAttribute('stroke', color); pg.setAttribute('stroke-width', '2');
      pg.setAttribute('vector-effect', 'non-scaling-stroke'); if(dash) pg.setAttribute('stroke-dasharray', '6 4');
      svg.appendChild(pg);
      const t = document.createElementNS(NS, 'text');
      t.setAttribute('x', poly[0][0]); t.setAttribute('y', poly[0][1] - p.width*0.004);
      t.setAttribute('fill', color); t.setAttribute('font-size', p.width*0.022); t.setAttribute('font-weight', '700');
      t.textContent = label; svg.appendChild(t);
    };
    p.result.stamp_polygon.forEach((poly, i) => add(poly, '#e11d48', false, String(i+1), 'rgba(225,29,72,.12)'));
    wrap.appendChild(svg);
  }
  if(!hasPoly && p.result && p.result.has_stamp){
    p.result.stamp_location.forEach((loc,i) => {
      try {
        const a = toFrac(loc[0], p, $('view_mode').value), b = toFrac(loc[1], p, $('view_mode').value);
        const x1=Math.min(a[0],b[0]), x2=Math.max(a[0],b[0]), y1=Math.min(a[1],b[1]), y2=Math.max(a[1],b[1]);
        const d = document.createElement('div'); d.className='box';
        d.style.cssText = `left:${x1*100}%;top:${y1*100}%;width:${(x2-x1)*100}%;height:${(y2-y1)*100}%`;
        d.innerHTML = `<span>${i+1}</span>`; wrap.appendChild(d);
      } catch(e){}
    });
  }
  drawCompare(p, wrap);
  $('json').textContent = p.result ? JSON.stringify(p.result, null, 2) : (p.status==='pending' ? 'Waiting...' : p.status==='running' ? 'Model is working... (live output in "Raw model response")' : '(no result)');
  $('pageErr').textContent = p.error || '';
  $('raw').textContent = p.raw_response || '';
}

async function stopRun(){
  if(!current) return;
  await fetch('/api/runs/'+current.id+'/cancel',{method:'POST'});
}

function reuseSettings(){
  const r = current; if(!r) return;
  $('model').value = r.model; $('system_prompt').value = r.system_prompt; $('agent_prompt').value = r.agent_prompt;
  $('temperature').value = r.temperature; $('tempVal').textContent = (+r.temperature).toFixed(1);
  $('mode').value = [...$('mode').options].some(o => o.value === r.mode) ? r.mode : (r.mode ? 'falcon' : 'llm');  // removed modes -> Falcon + Gemma
  let ex = {}; try { ex = JSON.parse(r.extra_json || '{}'); } catch(e) {}
  EXTRA_IDS.forEach(id => { $(id).value = ex[id] ?? defaultFor(id); });
  modeChanged();
  $('max_tokens').value = r.max_tokens || 2048; $('page_timeout').value = r.page_timeout || 180;
  $('extract_text').checked = !!r.extract_text; $('dpi').value = r.dpi;
  $('coord_mode').value = r.mode === 'llm' || !r.mode ? r.coord_mode : 'norm1000';
}

async function downloadAiCalls(){
  if(!current) return;
  const rows = await (await fetch('/api/runs/'+current.id+'/ai_calls')).json();
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(rows,null,2)],{type:'application/json'}));
  a.download = `run_${current.id}_ai_calls.json`; a.click();
}

function downloadJson(){
  const mode = $('view_mode').value;
  const data = current.pages.map(p => {
    if(!p.result) return {page:p.page_no, error:p.error};
    const r = {...p.result, page_width:p.width, page_height:p.height, coordinate_system:mode};
    if(p.result.has_stamp){
      const fr = p.result.stamp_location.map(l => { const a=toFrac(l[0],p,mode), b=toFrac(l[1],p,mode);
        return [Math.min(a[0],b[0]),Math.min(a[1],b[1]),Math.max(a[0],b[0]),Math.max(a[1],b[1])]; });
      r.stamp_location_norm = fr.map(f => f.map(v => +v.toFixed(4)));
      r.stamp_location_px = fr.map(f => [Math.round(f[0]*p.width),Math.round(f[1]*p.height),Math.round(f[2]*p.width),Math.round(f[3]*p.height)]);
    }
    return r;
  });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  a.download = `run_${current.id}_results.json`; a.click();
}

modeChanged(); loadModels(); refreshHistory();
