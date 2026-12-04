const $ = id => document.getElementById(id);
let current = null, selected = null, timer = null;

// ---- the two detection modes and their prompts. The built-in prompts live only on the server
// (app/prompts.py); the UI fetches them once. Each mode keeps its own system and user prompt.
let DEFAULTS = null;
let PROMPTS = {stamp: {system: '', agent: ''}, general: {system: '', agent: ''}};  // what the text boxes hold, per mode
let curMode = 'stamp';
const modeName = m => ({stamp: 'stamp', general: 'general'})[m] || 'older version';
function loadPrompts(){ $('system_prompt').value = PROMPTS[curMode].system; $('agent_prompt').value = PROMPTS[curMode].agent; }
function savePrompts(){ PROMPTS[curMode] = {system: $('system_prompt').value, agent: $('agent_prompt').value}; }
function setMode(m){
  savePrompts(); curMode = m; $('mode').value = m; loadPrompts();
  $('generalBox').style.display = m === 'general' ? 'block' : 'none';
  $('extract_text').disabled = m === 'general';  // text reading only exists for stamps
}
function modeChanged(){ setMode($('mode').value); }
function resetPrompts(){
  if(!DEFAULTS) return;
  PROMPTS[curMode] = {system: DEFAULTS.modes[curMode].system, agent: DEFAULTS.modes[curMode].agent}; loadPrompts();
}
fetch('/api/defaults').then(r => r.json()).then(d => {
  DEFAULTS = d;
  Object.keys(d.modes).forEach(m => { PROMPTS[m] = {system: d.modes[m].system, agent: d.modes[m].agent}; });
  loadPrompts();
  const p = d.params;
  $('max_tokens').value = p.max_tokens; $('page_timeout').value = p.page_timeout; $('dpi').value = p.dpi;
  $('temperature').value = p.temperature; $('tempVal').textContent = (+p.temperature).toFixed(1); $('coord_mode').value = p.coord_mode;
}).catch(() => {});

function showFiles(){
  const fs = [...$('file').files];
  $('fileInfo').textContent = fs.length ? `${fs.length} file(s) = one run: ` + fs.map(f=>f.name).join(', ')
    : 'Everything you choose becomes ONE run: every PDF page and every image is one page.';
}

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
    d.querySelector('small').textContent = `${modeName(r.mode)}${r.query ? ': ' + r.query : ''} · ${r.model} · ${r.processed}/${r.total_pages} pages · ${r.created_at}`;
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
  const query = $('query').value.trim();
  if(curMode === 'general' && !query){ $('formErr').textContent = 'Type what to find, for example: person, red car'; return; }
  savePrompts();
  const fd = new FormData();
  files.forEach(f => fd.append('files', f)); fd.append('model', $('model').value);
  fd.append('mode', curMode); if(curMode === 'general') fd.append('query', query);
  fd.append('system_prompt', PROMPTS[curMode].system); fd.append('agent_prompt', PROMPTS[curMode].agent);
  fd.append('temperature', $('temperature').value); fd.append('extract_text', $('extract_text').checked);
  fd.append('dpi', $('dpi').value); fd.append('coord_mode', $('coord_mode').value);
  fd.append('max_tokens', $('max_tokens').value); fd.append('page_timeout', $('page_timeout').value);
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
  const withDet = r.pages.filter(p => detectionsOf(r, p).length).length;
  $('runMeta').textContent = `${r.status} · ${modeName(r.mode)}${r.query ? ': ' + r.query : ''} · ${done}/${r.total_pages||'?'} pages · ${withDet} with detections · model ${r.model} · temp ${r.temperature} · ${r.dpi} dpi`;
  $('runErr').textContent = r.error || '';
  $('stopBtn').style.display = ['pending','running'].includes(r.status) ? 'inline-block' : 'none';
  const grid = $('grid'); grid.innerHTML = '';
  r.pages.forEach(p => {
    const t = document.createElement('div'); t.className = 'thumb' + (selected===p.page_no?' active':'');
    const n = detectionsOf(r, p).length;
    const cls = p.status==='error' ? 'err' : p.status==='pending' ? 'wait' : p.status==='running' ? 'run' : (n ? 'yes':'no');
    const txt = p.status==='error' ? 'error' : p.status==='pending' ? '...' : p.status==='running' ? 'running' : (n ? n + ' found' : 'none');
    t.innerHTML = `<img src="${p.image_url}" loading="lazy"><span class="badge ${cls}">${txt}</span><span class="no">p${p.page_no}</span>`;
    t.onclick = () => { selected = p.page_no; renderRun(); };
    grid.appendChild(t);
  });
  renderPage();
}

// ---- detections: new results store {detections: [{label, box, text?}]}; results of older versions
// (stamp_polygon / stamp_location) are still read. Everything is turned into 4-corner polygons in page pixels.
function toFrac(pt, p, mode){
  if(mode==='norm1000') return [pt[0]/1000, pt[1]/1000];
  if(mode==='norm1') return [pt[0], pt[1]];
  return [pt[0]/p.width, pt[1]/p.height];
}
function rectPoly(a, b, p, mode){
  const fa = toFrac(a, p, mode), fb = toFrac(b, p, mode);
  const x1 = Math.min(fa[0],fb[0])*p.width, x2 = Math.max(fa[0],fb[0])*p.width, y1 = Math.min(fa[1],fb[1])*p.height, y2 = Math.max(fa[1],fb[1])*p.height;
  return [[x1,y1],[x2,y1],[x2,y2],[x1,y2]];
}
function detectionsOf(run, p, mode){
  const r = p && p.result; if(!r) return [];
  mode = mode || run.coord_mode;
  try {
    if(r.detections) return r.detections.map(d => ({poly: rectPoly(d.box[0], d.box[1], p, mode), label: d.label, text: d.text}));
    if(r.stamp_polygon) return r.stamp_polygon.map(poly => ({poly, label: 'stamp'}));
    return (r.stamp_location || []).map((l, i) => ({poly: rectPoly(l[0], l[1], p, mode), label: 'stamp', text: (r.stamp_text || [])[i]}));
  } catch(e){ return []; }
}
const boxTag = (d, i) => String(i + 1) + (d.label && d.label !== 'stamp' ? ' ' + d.label : '');

// ---- compare two runs of the same files: B's boxes are drawn in orange over A's
let runsCache = [], cmp = null, cmpTimer = null;
function fillCompare(){
  const sel = $('cmp_run'), keep = sel.value;
  sel.innerHTML = '<option value="">none</option>';
  runsCache.filter(r => current && r.filename === current.filename && r.id !== current.id).forEach(r => {
    const o = document.createElement('option'); o.value = r.id; o.textContent = `#${r.id} ${modeName(r.mode)}${r.query ? ': ' + r.query : ''} (${r.status})`; sel.appendChild(o);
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
  const A = detectionsOf(current, p, $('view_mode').value), B = detectionsOf(cmp, pb);
  let matched = 0; const used = new Set();
  A.forEach(a => { let bi = 0, bj = -1; B.forEach((b, j) => { if (used.has(j)) return; const v = iouOf(bboxOf(a.poly), bboxOf(b.poly)); if (v > bi) { bi = v; bj = j; } }); if (bj >= 0 && bi >= 0.5) { matched++; used.add(bj); } });
  info.textContent = `A (red) = run #${current.id} ${modeName(current.mode)}: ${A.length} found  |  B (orange) = run #${cmp.id} ${modeName(cmp.mode)}: ${B.length} found  |  matched: ${matched} (boxes overlap 50% or more)`
    + (pb && pb.status === 'error' ? '  |  B had an error on this page' : '') + (['pending','running'].includes(cmp.status) ? '  |  B still running...' : '');
  const NS = 'http://www.w3.org/2000/svg', svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${p.width} ${p.height}`); svg.setAttribute('preserveAspectRatio', 'none');
  svg.style.cssText = 'position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none';
  B.forEach((d, i) => {
    const pg = document.createElementNS(NS, 'polygon');
    pg.setAttribute('points', d.poly.map(q => q.join(',')).join(' ')); pg.setAttribute('fill', 'rgba(245,158,11,.12)');
    pg.setAttribute('stroke', '#f59e0b'); pg.setAttribute('stroke-width', '2'); pg.setAttribute('vector-effect', 'non-scaling-stroke'); svg.appendChild(pg);
    const t = document.createElementNS(NS, 'text'); const bb = bboxOf(d.poly);
    t.setAttribute('x', bb[2]); t.setAttribute('y', bb[3] + p.width*0.02); t.setAttribute('text-anchor', 'end');
    t.setAttribute('fill', '#d97706'); t.setAttribute('font-size', p.width*0.022); t.setAttribute('font-weight', '700'); t.textContent = 'B' + boxTag(d, i); svg.appendChild(t);
  });
  wrap.appendChild(svg);
}

function renderPage(){
  const p = current.pages.find(x=>x.page_no===selected);
  $('viewCard').style.display = p ? 'block' : 'none'; if(!p) return;
  $('viewTitle').textContent = `Page ${p.page_no}` + (p.source ? ` — ${p.source}` : '') + (p.seconds ? ` — ${p.seconds}s` : '');
  const wrap = $('imgwrap'); wrap.innerHTML = '';
  const img = document.createElement('img'); img.src = p.image_url; wrap.appendChild(img);
  const dets = detectionsOf(current, p, $('view_mode').value);
  if(dets.length){
    const NS = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('viewBox', `0 0 ${p.width} ${p.height}`); svg.setAttribute('preserveAspectRatio', 'none');
    svg.style.cssText = 'position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none';
    dets.forEach((d, i) => {
      const pg = document.createElementNS(NS, 'polygon');
      pg.setAttribute('points', d.poly.map(q => q.join(',')).join(' '));
      pg.setAttribute('fill', 'rgba(225,29,72,.12)'); pg.setAttribute('stroke', '#e11d48'); pg.setAttribute('stroke-width', '2');
      pg.setAttribute('vector-effect', 'non-scaling-stroke'); svg.appendChild(pg);
      const t = document.createElementNS(NS, 'text');
      t.setAttribute('x', d.poly[0][0]); t.setAttribute('y', d.poly[0][1] - p.width*0.004);
      t.setAttribute('fill', '#e11d48'); t.setAttribute('font-size', p.width*0.022); t.setAttribute('font-weight', '700');
      t.textContent = boxTag(d, i); svg.appendChild(t);
    });
    wrap.appendChild(svg);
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
  setMode(r.mode in PROMPTS ? r.mode : 'stamp');  // runs made by older versions were stamp runs
  $('query').value = r.query || '';
  $('system_prompt').value = r.system_prompt; $('agent_prompt').value = r.agent_prompt; savePrompts();
  $('model').value = r.model;
  $('temperature').value = r.temperature; $('tempVal').textContent = (+r.temperature).toFixed(1);
  $('max_tokens').value = r.max_tokens || (DEFAULTS ? DEFAULTS.params.max_tokens : 2048);
  $('page_timeout').value = r.page_timeout || (DEFAULTS ? DEFAULTS.params.page_timeout : 60);
  $('extract_text').checked = !!r.extract_text; $('dpi').value = r.dpi;
  $('coord_mode').value = r.coord_mode;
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
    if(!p.result) return {page: p.page_no, source: p.source, error: p.error};
    const dets = detectionsOf(current, p, mode).map(d => {
      const b = bboxOf(d.poly);
      const o = {label: d.label};
      if(d.text !== undefined) o.text = d.text;
      o.box_px = b.map(Math.round);
      o.box_norm = [b[0]/p.width, b[1]/p.height, b[2]/p.width, b[3]/p.height].map(v => +v.toFixed(4));
      return o;
    });
    return {page: p.page_no, source: p.source, page_width: p.width, page_height: p.height, found: dets.length > 0, detections: dets};
  });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  a.download = `run_${current.id}_results.json`; a.click();
}

modeChanged(); loadModels(); refreshHistory();
