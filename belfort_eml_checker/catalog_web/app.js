const $ = (selector) => document.querySelector(selector);
const staticCatalog = $('body[data-static-catalog]') !== null;
let filter = 'candidates', page = 1, totalPages = 0, busy = false, loading = 0;
let searchTimer, pollTimer, scraping = false, detailRequest = 0;
let snapshot;
const labels = {'supported':'No static blockers','needs-approximation':'Needs approximation','unsupported':'Known blockers','unknown':'Unknown operations','not-analyzed':'Not verifiable'};
const escape = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const number = n => new Intl.NumberFormat('en', {notation:'compact',maximumFractionDigits:1}).format(n);
const badge = m => `<span class="status ${escape(m.verdict)}">${escape(labels[m.verdict] || 'Not verifiable')}</span>`;
const modelNote = m => m.note?.replace('compatibility is unverified','compatibility could not be verified')
  .replace('this model remains unverified','this model could not be verified');
const approximationHelp = 'Encrypted math here uses addition and multiplication. To run functions like ReLU or GELU, replace them with a polynomial fitted to the values your model sees. Test accuracy on real inputs; this verdict does not guarantee encrypted execution.';
const modelBadge = m => m.verdict==='needs-approximation'
  ? `<details class="verdict-help"><summary class="status needs-approximation">${labels[m.verdict]} <span aria-hidden="true">i</span></summary><p>${approximationHelp}</p></details>`
  : badge(m);
function summary(m) {
  if(!m.report?.counts) return modelNote(m) || 'Metadata only. This architecture has not been checked.';
  const c=m.report.counts;
  if(c.unsupported) return `${c.unsupported} unsupported operations. Inspect the report for suggested changes.`;
  if(c.unknown) return `${c.unknown} operations need more evidence. The static check could not verify this graph.`;
  if(c['needs-approximation']) return `${c['needs-approximation']} activation operations need polynomial calibration and accuracy validation.`;
  return 'No static blockers found. Backend compilation and encrypted execution are not verified.';
}
function fheCost(model, detailed=false) {
  const cost=model.report?.fhe_cost;
  const title=detailed?'<h3>Estimated FHE cost</h3>':'<h4>Estimated FHE cost</h4>';
  if(!cost) return `<section class="fhe-cost">${title}<p>Not estimated</p></section>`;
  return `<section class="fhe-cost">${title}<span class="fhe-cost-label">Static estimates</span><dl>
    <div><dt>Approximation ops</dt><dd>${escape(cost.approximation_ops)}</dd></div>
    <div><dt>Sequential depth</dt><dd>${escape(cost.sequential_depth)}</dd></div>
    <div><dt>Bootstrap risk</dt><dd class="fhe-risk">${escape(cost.bootstrap_risk)}</dd></div>
  </dl>${detailed?`<p>Depth follows the longest chain of multiplications and approximations. Total approximation count alone overstates depth when branches run in parallel. Unmodeled operations are not counted.</p><p>Heuristic risk bands: low 0–${escape(cost.low_depth_limit)}, medium ${escape(cost.low_depth_limit+1)}–${escape(cost.medium_depth_limit)}, high ${escape(cost.medium_depth_limit+1)}+. Actual CKKS parameters and bootstrapping require Belfort’s server-side compile stage; these estimates do not verify encrypted compatibility.</p>`:''}</section>`;
}
function modelMetadata(m) {
  const likes=Number.isFinite(m.likes)?`<div><strong><span aria-hidden="true">★</span> ${number(m.likes)}</strong>HF likes</div>`:'';
  const downloads=Number.isFinite(m.downloads)?`<div><strong>${number(m.downloads)}</strong>downloads / month</div>`:'';
  const license=(Array.isArray(m.license)?m.license:[m.license])
    .filter(value=>typeof value==='string'&&value&&!/^not listed/i.test(value)).join(', ');
  const modified=Date.parse(m.last_modified);
  const date=Number.isFinite(modified)?new Date(modified).toLocaleDateString('en', {dateStyle:'medium',timeZone:'UTC'}):'';
  return `<div class="model-meta"><div><strong>${m.parameters?number(m.parameters):'—'}</strong>parameters</div>${likes}${downloads}<div><strong>${m.input_shape?m.input_shape.slice(1).join(' × '):'—'}</strong>input shape</div></div>${license||date?`<dl class="model-details-meta">${license?`<div><dt>License</dt><dd>${escape(license)}</dd></div>`:''}${date?`<div><dt>Updated</dt><dd><time datetime="${escape(m.last_modified)}">${escape(date)}</time></dd></div>`:''}</dl>`:''}`;
}
function render(data) {
  const {models, total, page_size, stats, latest_checked_at: latest} = data;
  page=data.page;
  totalPages=data.total_pages;
  $('#stat-total').textContent=stats.total.toLocaleString();
  $('#stat-candidates').textContent=stats.candidates.toLocaleString();
  $('#stat-blocked').textContent=stats.blocked.toLocaleString();
  $('#stat-unverified')?.replaceChildren((stats.not_verifiable??stats.unverified).toLocaleString());
  $('#result-count').textContent=total?`${((page-1)*page_size+1).toLocaleString()}–${((page-1)*page_size+models.length).toLocaleString()} of ${total.toLocaleString()} models`:'0 models shown';
  $('#pagination')?.toggleAttribute('hidden',totalPages<=1);
  $('#previous-page')?.toggleAttribute('disabled',page<=1);
  $('#next-page')?.toggleAttribute('disabled',page>=totalPages);
  $('#page-info')?.replaceChildren(`Page ${page} of ${totalPages}`);
  $('#catalog').setAttribute('aria-busy','false');
  $('#catalog').innerHTML=models.length?models.map(m=>`<article class="model-card"><div class="card-top"><span class="source">${escape(m.source)}${m.task&&m.task!=='unlisted'?' / '+escape(m.task.replaceAll('-', ' ').toUpperCase()):''}</span>${modelBadge(m)}</div><h3>${escape(m.name||m.id.split('/').at(-1))}</h3><span class="owner">${escape(m.author||(m.id.includes('/')?m.id.split('/')[0]:m.source))} / ${escape(m.architecture||'architecture not identified')}</span>${modelMetadata(m)}<p class="model-summary">${escape(m.source==='Local reference'?'Untrained compatibility fixture. '+summary(m):summary(m))}</p>${fheCost(m)}<div class="card-bottom"><span>${m.report?.counts?Object.values(m.report.counts).reduce((a,b)=>a+b,0)+' graph ops':'Metadata imported'}</span><button class="report-button" data-id="${escape(m.id)}" data-source="${escape(m.source)}">View report ↗</button></div></article>`).join(''):`<div class="empty"><strong>${stats.total?'No models match these filters.':'Your catalog starts here.'}</strong>${stats.total?'Try all models, a different size, or a broader search.':'Refresh to discover Hugging Face, timm, ONNX Model Zoo, torchvision and local reference models.'}<br><button class="secondary" id="empty-action">${stats.total?'Clear filters':'Discover models'}</button></div>`;
  $('#empty-action')?.addEventListener('click',()=>stats.total?clearFilters():runImport(null));
  if(latest) $('#updated').textContent=`Last checked ${new Date(latest).toLocaleString([], {dateStyle:'medium',timeStyle:'short'})}`;
}
function clearFilters(query=''){filter='all';$('#search').value=query;$('#size').value='all';for(const id of ['#source','#task']){const select=$(id);if(select)select.value='all';}syncTabs();resetPage();}
function syncTabs(){document.querySelectorAll('[data-filter]').forEach(b=>b.setAttribute('aria-pressed',String(filterKey(b.dataset.filter)===filter)));}
const filterKey = value => value==='unverified'?'not-verifiable':value;
function params(){return new URLSearchParams({q:$('#search').value.trim(),size:$('#size').value,sort:$('#sort').value,source:$('#source')?.value??'all',input_type:$('#task')?.value??'all',filter});}
async function json(url, options){
  const response=await fetch(url, options);
  const data=await response.json();
  if(!response.ok)throw Object.assign(Error(typeof data.detail==='string'?data.detail:'The request could not be completed. Try again.'),{status:response.status});
  return data;
}
const candidates = m => ['supported','needs-approximation'].includes(m.verdict);
const notVerifiable = m => ['not-analyzed','unknown'].includes(m.verdict);
function catalogSnapshot(){
  return snapshot ??= json('/static/catalog.json').catch(error=>{snapshot=null;throw error;});
}
async function staticModels(query){
  const all=await catalogSnapshot();
  const q=query.get('q').toLowerCase(), source=query.get('source'), input=query.get('input_type');
  const verdict=filterKey(query.get('filter')), size=query.get('size'), sort=query.get('sort');
  const models=all.filter(m=>
    [m.id,m.name,m.architecture,m.task].map(value=>value??'').join(' ').toLowerCase().includes(q) &&
    (source==='all'||m.source===source) && (input==='all'||m.input_type===input) &&
    (verdict==='all'||(verdict==='candidates'?candidates(m):verdict==='not-verifiable'?notVerifiable(m):m.verdict===verdict)) &&
    (size==='all'||(m.parameters!=null&&m.parameters<=Number(size)*1e6)));
  const byId=(a,b)=>a.id.localeCompare(b.id);
  if(sort==='name'){
    const name=m=>m.name||m.id.split('/').at(-1);
    models.sort((a,b)=>name(a).localeCompare(name(b), 'en', {sensitivity:'base'})||byId(a,b));
  }
  if(sort==='parameters')models.sort((a,b)=>(a.parameters??Infinity)-(b.parameters??Infinity)||byId(a,b));
  if(['likes','last_modified'].includes(sort)){
    const value=m=>sort==='likes'?m.likes:Date.parse(m.last_modified);
    const rank=m=>Number.isFinite(value(m))?value(m):-Infinity;
    models.sort((a,b)=>rank(b)-rank(a)||byId(a,b));
  }
  return models;
}
async function staticPage(query){
  const all=await catalogSnapshot(), models=await staticModels(query), pageSize=48;
  const totalPages=Math.ceil(models.length/pageSize), currentPage=Math.min(Number(query.get('page')),Math.max(1,totalPages));
  const stats={total:all.length,candidates:0,blocked:0,not_verifiable:0};
  let latest=null;
  for(const m of all){
    if(candidates(m))stats.candidates++;
    if(m.verdict==='unsupported')stats.blocked++;
    if(notVerifiable(m))stats.not_verifiable++;
    if(m.checked_at && (!latest||m.checked_at>latest))latest=m.checked_at;
  }
  return {models:models.slice((currentPage-1)*pageSize,currentPage*pageSize),total:models.length,
    page:currentPage,page_size:pageSize,total_pages:totalPages,stats,latest_checked_at:latest};
}
function feedback(message, error=false){
  const el=$('#import-feedback');
  if(el){el.className=error?'error':'';el.textContent=message;}
}
function loadError(error){
  $('#load-error').hidden=false;$('#load-error').textContent=error.message;
  $('#catalog').setAttribute('aria-busy','false');
}
function resetPage(){clearTimeout(searchTimer);page=1;load();}
async function load(){
  const token=++loading;
  try{
    const query=params();query.set('page',page);
    const data=staticCatalog?await staticPage(query):await json('/api/models?'+query);
    if(token!==loading)return;
    $('#load-error').hidden=true;render(data);
    if(!scraping && data.scrape?.state==='running')showProgress(data.scrape);
  }catch(e){if(token===loading)loadError(e);}
}
function syncBusy(){
  $('#import-button').disabled=busy||scraping;
  $('#refresh').disabled=busy||scraping;
}
function showProgress(status){
  scraping=status.state==='running';
  syncBusy();clearTimeout(pollTimer);
  feedback(`${status.phase} · ${status.discovered.toLocaleString()} discovered · ${status.processed.toLocaleString()} processed · ${status.analyzed.toLocaleString()} newly analyzed · ${status.errors.toLocaleString()} errors.`,status.state==='failed');
  if(scraping)pollTimer=setTimeout(pollStatus,2000);
}
async function pollStatus(){
  try{showProgress(await json('/api/scrape/status'));load();}
  catch(e){feedback('Progress is temporarily unavailable. Retrying…',true);pollTimer=setTimeout(pollStatus,4000);}
}
async function runImport(link){
  if(staticCatalog)return;
  if(busy||scraping)return;busy=true;syncBusy();
  feedback(link?'Retrieving public metadata and checking architecture… This can take a minute per new architecture.':'Starting background discovery. The saved catalog stays available.');
  try{
    const data=await json(link?'/api/import':'/api/refresh',{method:'POST',headers:{'Content-Type':'application/json'},...(link?{body:JSON.stringify({link})}:{})});
    if(!link){showProgress(data);return;}
    clearFilters(data.imported.length===1?data.imported[0].id:'');
    const checked=data.imported.filter(m=>m.report).length;
    feedback(`${data.imported.length} ${data.imported.length===1?'entry':'entries'} imported · ${checked} locally analyzed · ${data.imported.filter(notVerifiable).length} not verifiable.${data.errors.length?' '+data.errors.length+' could not be fetched: '+data.errors.map(e=>e.id).join(', '):''}${!data.imported.length?' No public models were found for this link.':''}`);
  }catch(e){feedback(e.message,true);if(e.status===409)load();}
  finally{busy=false;syncBusy();}
}
async function details(id,source){
  const token=++detailRequest;
  let m;
  try{
    m=staticCatalog?(await catalogSnapshot()).find(model=>model.id===id&&model.source===source)
      :await json('/api/models/'+id.split('/').map(encodeURIComponent).join('/')+'?'+new URLSearchParams({source}));
    if(!m)throw Error('Model not found.');
  }
  catch(e){if(token===detailRequest)feedback(e.message,true);return;}
  if(token!==detailRequest)return;
  const ops=m.report?.operations||[];
  const order={'unsupported':0,'unknown':1,'needs-approximation':2,'supported':3};
  $('#detail-content').innerHTML=`<h2>${escape(m.id)}</h2>${badge(m)}${m.verdict==='needs-approximation'?`<p class="detail-approximation">${approximationHelp}</p>`:''}<p class="detail-meta"><a href="${escape(m.url)}" target="_blank" rel="noreferrer">Open source / ${escape(m.source)} ↗</a><br>License: ${escape(typeof m.license==='string'?m.license:JSON.stringify(m.license))} · Checked: ${escape(new Date(m.checked_at).toLocaleString())}<br>Revision: <code>${escape(m.revision||'unavailable')}</code>${m.implementation?'<br>Implementation: '+escape(m.implementation):''}${m.input_shape?'<br>Input: ['+m.input_shape.join(', ')+'] · Random weights · Eval mode':''}</p><p class="detail-note">${escape(modelNote(m)||(m.verdict==='not-analyzed'?summary(m):'This is a static check of a locally constructed architecture, not the downloaded trained model. No MLIR compilation or encrypted inference was run. CKKS depth and accuracy are not measured.'))}</p>${fheCost(m,true)}${ops.length?'<h3>Operation evidence</h3><p class="detail-meta">Repeated operations are grouped. Suggestions come directly from the checker.</p>':''}${[...ops].sort((a,b)=>order[a.status]-order[b.status]).map(op=>`<section class="operation"><div class="operation-title">${badge({verdict:op.status})}<code>${escape(op.op)}</code><small>×${op.occurrences}</small></div><p>${escape(op.reason)}</p>${op.fix?'<p><strong>Suggested change:</strong> '+escape(op.fix)+'</p>':''}${op.accuracy?'<p><strong>Accuracy:</strong> '+escape(op.accuracy)+'</p>':''}<small>Source: ${escape(op.source)}</small></section>`).join('')}`;
  $('#details').showModal();
}
$('#search').addEventListener('input',()=>{clearTimeout(searchTimer);searchTimer=setTimeout(resetPage,250);});
$('#size').addEventListener('change',resetPage);$('#sort').addEventListener('change',resetPage);
$('#source')?.addEventListener('change',resetPage);$('#task')?.addEventListener('change',resetPage);
$('#previous-page')?.addEventListener('click',()=>{if(page>1){page--;load();}});
$('#next-page')?.addEventListener('click',()=>{if(page<totalPages){page++;load();}});
document.querySelectorAll('[data-filter]').forEach(b=>{
  const value=filterKey(b.dataset.filter);
  if(value==='not-verifiable')b.textContent='Not verifiable';
  if(value==='candidates')b.textContent='Passes static check';
  b.addEventListener('click',()=>{filter=value;if(['all','not-verifiable'].includes(filter))$('#size').value='all';syncTabs();resetPage();});
});
if(staticCatalog){
  $('.import-disclosure').hidden=true;
  $('#refresh').hidden=true;
  $('#static-catalog-notice').hidden=false;
}
$('#import-form').addEventListener('submit',e=>{e.preventDefault();runImport($('#import-link').value.trim());});
$('#refresh').addEventListener('click',()=>runImport(null));
$('#catalog').addEventListener('click',e=>{const button=e.target.closest('[data-id]');if(button)details(button.dataset.id,button.dataset.source);});
$('#close-details').addEventListener('click',()=>$('#details').close());
$('#details').addEventListener('click',e=>{if(e.target===$('#details')){const r=e.target.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)e.target.close();}});
$('#export').addEventListener('click',async()=>{
  try{
    const models=staticCatalog?await staticModels(params()):await json('/api/models/export?'+params());
    const blob=new Blob([JSON.stringify(models,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');
    a.href=url;a.download='eml-model-shortlist.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  }catch(e){loadError(e);}
});
load();
