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
const providerMark = (paths, viewBox='0 0 24 24') => `<svg viewBox="${viewBox}" aria-hidden="true" focusable="false">${paths}</svg>`;
const localMark = providerMark('<path d="m12 3 8 4.5v9L12 21l-8-4.5v-9L12 3Zm0 9 8-4.5M12 12 4 7.5M12 12v9" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/>');
const providerMarks = new Map([
  ['Hugging Face', providerMark(`
    <path fill="#FFD21E" d="M47.21 76.5a34.75 34.75 0 1 0 0-69.5 34.75 34.75 0 0 0 0 69.5Z"/>
    <path fill="#FF9D0B" d="M81.96 41.75a34.75 34.75 0 1 0-69.5 0 34.75 34.75 0 0 0 69.5 0Zm-73.5 0a38.75 38.75 0 1 1 77.5 0 38.75 38.75 0 0 1-77.5 0Z"/>
    <path fill="#3A3B45" d="M58.5 32.3c1.28.44 1.78 3.06 3.07 2.38a5 5 0 1 0-6.76-2.07c.61 1.15 2.55-.72 3.7-.32ZM34.95 32.3c-1.28.44-1.79 3.06-3.07 2.38a5 5 0 1 1 6.76-2.07c-.61 1.15-2.56-.72-3.7-.32Z"/>
    <path fill="#FF323D" d="M46.96 56.29c9.83 0 13-8.76 13-13.26 0-2.34-1.57-1.6-4.09-.36-2.33 1.15-5.46 2.74-8.9 2.74-7.19 0-13-6.88-13-2.38s3.16 13.26 13 13.26Z"/>
    <path fill="#3A3B45" fill-rule="evenodd" d="M39.43 54a8.7 8.7 0 0 1 5.3-4.49c.4-.12.81.57 1.24 1.28.4.68.82 1.37 1.24 1.37.45 0 .9-.68 1.33-1.35.45-.7.89-1.38 1.32-1.25a8.61 8.61 0 0 1 5 4.17c3.73-2.94 5.1-7.74 5.1-10.7 0-2.34-1.57-1.6-4.09-.36l-.14.07c-2.31 1.15-5.39 2.67-8.77 2.67s-6.45-1.52-8.77-2.67c-2.6-1.29-4.23-2.1-4.23.29 0 3.05 1.46 8.06 5.47 10.97Z" clip-rule="evenodd"/>
    <path fill="#FF9D0B" d="M70.71 37a3.25 3.25 0 1 0 0-6.5 3.25 3.25 0 0 0 0 6.5ZM24.21 37a3.25 3.25 0 1 0 0-6.5 3.25 3.25 0 0 0 0 6.5ZM17.52 48c-1.62 0-3.06.66-4.07 1.87a5.97 5.97 0 0 0-1.33 3.76 7.1 7.1 0 0 0-1.94-.3c-1.55 0-2.95.59-3.94 1.66a5.8 5.8 0 0 0-.8 7 5.3 5.3 0 0 0-1.79 2.82c-.24.9-.48 2.8.8 4.74a5.22 5.22 0 0 0-.37 5.02c1.02 2.32 3.57 4.14 8.52 6.1 3.07 1.22 5.89 2 5.91 2.01a44.33 44.33 0 0 0 10.93 1.6c5.86 0 10.05-1.8 12.46-5.34 3.88-5.69 3.33-10.9-1.7-15.92-2.77-2.78-4.62-6.87-5-7.77-.78-2.66-2.84-5.62-6.25-5.62a5.7 5.7 0 0 0-4.6 2.46c-1-1.26-1.98-2.25-2.86-2.82A7.4 7.4 0 0 0 17.52 48Zm0 4c.51 0 1.14.22 1.82.65 2.14 1.36 6.25 8.43 7.76 11.18.5.92 1.37 1.31 2.14 1.31 1.55 0 2.75-1.53.15-3.48-3.92-2.93-2.55-7.72-.68-8.01.08-.02.17-.02.24-.02 1.7 0 2.45 2.93 2.45 2.93s2.2 5.52 5.98 9.3c3.77 3.77 3.97 6.8 1.22 10.83-1.88 2.75-5.47 3.58-9.16 3.58-3.81 0-7.73-.9-9.92-1.46-.11-.03-13.45-3.8-11.76-7 .28-.54.75-.76 1.34-.76 2.38 0 6.7 3.54 8.57 3.54.41 0 .7-.17.83-.6.79-2.85-12.06-4.05-10.98-8.17.2-.73.71-1.02 1.44-1.02 3.14 0 10.2 5.53 11.68 5.53.11 0 .2-.03.24-.1.74-1.2.33-2.04-4.9-5.2-5.21-3.16-8.88-5.06-6.8-7.33.24-.26.58-.38 1-.38 3.17 0 10.66 6.82 10.66 6.82s2.02 2.1 3.25 2.1c.28 0 .52-.1.68-.38.86-1.46-8.06-8.22-8.56-11.01-.34-1.9.24-2.85 1.31-2.85Z"/>
    <path fill="#FFD21E" d="M38.6 76.69c2.75-4.04 2.55-7.07-1.22-10.84-3.78-3.77-5.98-9.3-5.98-9.3s-.82-3.2-2.69-2.9c-1.87.3-3.24 5.08.68 8.01 3.91 2.93-.78 4.92-2.29 2.17-1.5-2.75-5.62-9.82-7.76-11.18-2.13-1.35-3.63-.6-3.13 2.2.5 2.79 9.43 9.55 8.56 11-.87 1.47-3.93-1.71-3.93-1.71s-9.57-8.71-11.66-6.44c-2.08 2.27 1.59 4.17 6.8 7.33 5.23 3.16 5.64 4 4.9 5.2-.75 1.2-12.28-8.53-13.36-4.4-1.08 4.11 11.77 5.3 10.98 8.15-.8 2.85-9.06-5.38-10.74-2.18-1.7 3.21 11.65 6.98 11.76 7.01 4.3 1.12 15.25 3.49 19.08-2.12Z"/>
    <path fill="#FF9D0B" d="M77.4 48c1.62 0 3.07.66 4.07 1.87a5.97 5.97 0 0 1 1.33 3.76 7.1 7.1 0 0 1 1.95-.3c1.55 0 2.95.59 3.94 1.66a5.8 5.8 0 0 1 .8 7 5.3 5.3 0 0 1 1.78 2.82c.24.9.48 2.8-.8 4.74a5.22 5.22 0 0 1 .37 5.02c-1.02 2.32-3.57 4.14-8.51 6.1-3.08 1.22-5.9 2-5.92 2.01a44.33 44.33 0 0 1-10.93 1.6c-5.86 0-10.05-1.8-12.46-5.34-3.88-5.69-3.33-10.9 1.7-15.92 2.78-2.78 4.63-6.87 5.01-7.77.78-2.66 2.83-5.62 6.24-5.62a5.7 5.7 0 0 1 4.6 2.46c1-1.26 1.98-2.25 2.87-2.82A7.4 7.4 0 0 1 77.4 48Zm0 4c-.51 0-1.13.22-1.82.65-2.13 1.36-6.25 8.43-7.76 11.18a2.43 2.43 0 0 1-2.14 1.31c-1.54 0-2.75-1.53-.14-3.48 3.91-2.93 2.54-7.72.67-8.01a1.54 1.54 0 0 0-.24-.02c-1.7 0-2.45 2.93-2.45 2.93s-2.2 5.52-5.97 9.3c-3.78 3.77-3.98 6.8-1.22 10.83 1.87 2.75 5.47 3.58 9.15 3.58 3.82 0 7.73-.9 9.93-1.46.1-.03 13.45-3.8 11.76-7-.29-.54-.75-.76-1.34-.76-2.38 0-6.71 3.54-8.57 3.54-.42 0-.71-.17-.83-.6-.8-2.85 12.05-4.05 10.97-8.17-.19-.73-.7-1.02-1.44-1.02-3.14 0-10.2 5.53-11.68 5.53-.1 0-.19-.03-.23-.1-.74-1.2-.34-2.04 4.88-5.2 5.23-3.16 8.9-5.06 6.8-7.33-.23-.26-.57-.38-.98-.38-3.18 0-10.67 6.82-10.67 6.82s-2.02 2.1-3.24 2.1a.74.74 0 0 1-.68-.38c-.87-1.46 8.05-8.22 8.55-11.01.34-1.9-.24-2.85-1.31-2.85Z"/>
    <path fill="#FFD21E" d="M56.33 76.69c-2.75-4.04-2.56-7.07 1.22-10.84 3.77-3.77 5.97-9.3 5.97-9.3s.82-3.2 2.7-2.9c1.86.3 3.23 5.08-.68 8.01-3.92 2.93.78 4.92 2.28 2.17 1.51-2.75 5.63-9.82 7.76-11.18 2.13-1.35 3.64-.6 3.13 2.2-.5 2.79-9.42 9.55-8.55 11 .86 1.47 3.92-1.71 3.92-1.71s9.58-8.71 11.66-6.44c2.08 2.27-1.58 4.17-6.8 7.33-5.23 3.16-5.63 4-4.9 5.2.75 1.2 12.28-8.53 13.36-4.4 1.08 4.11-11.76 5.3-10.97 8.15.8 2.85 9.05-5.38 10.74-2.18 1.69 3.21-11.65 6.98-11.76 7.01-4.31 1.12-15.26 3.49-19.08-2.12Z"/>
  `, '0 0 95 88')],
  ['timm', providerMark(`
    <path fill="#55A4A1" d="M9 0h9v6H9z"/>
    <path fill="#6DC5C0" d="M9 8h7v4H9z"/>
    <path fill="#87D1D8" d="M3 0h2.6v2.6H3zm3 0h2.6v2.6H6zM0 3.3h2.6v2.6H0zm6 0h2.6v2.6H6zM3 6.6h2.6v2.6H3zM0 9.9h2.6v2.6H0zm3 0h2.6v2.6H3zm3 3.3h2.6v2.6H6zM0 16.5h2.6v2.6H0zm3 0h2.6v2.6H3zm3 3.3h2.6v2.6H6zm-3 3.3h2.6v2.6H3zm3 0h2.6v2.6H6z"/>
  `, '0 0 18 26')],
  ['torchvision', providerMark('<path fill="#EE4C2C" d="M12.005 0 4.952 7.053a9.865 9.865 0 0 0 0 14.022 9.866 9.866 0 0 0 14.022 0c3.984-3.9 3.986-10.205.085-14.023l-1.744 1.743c2.904 2.905 2.904 7.634 0 10.538s-7.634 2.904-10.538 0-2.904-7.634 0-10.538l4.647-4.646.582-.665Zm3.568 3.899a1.327 1.327 0 1 0 0 2.654 1.327 1.327 0 0 0 0-2.654Z"/>')],
  ['torchaudio', providerMark(`
    <path fill="#EE4C2C" d="M0 15h3v3H0zm4-4h3v7H4zm4-3h3v10H8zm4-3h3v17h-3zm4 8h3v5h-3zm4 2h3v3h-3z"/>
    <g fill="#EE4C2C"><circle cx="5.5" cy="7.8" r="1.5"/><circle cx="13.5" cy="2.5" r="1.5"/><circle cx="17.5" cy="9.5" r="1.5"/></g>
  `)],
  ['ONNX Model Zoo', providerMark(`
    <path d="m1.5 11.8 7-10.3 9.2 2.2 4.8 8.8-5.8 10L5.5 21.4 1.5 11.8 6.7 8.5l11-4.8-1.4 13.7 6.2-4.9M8.5 1.5l-1.8 7 9.6 8.9-10.8 4 1.2-12.9m10 14-.4-5.1" fill="none" stroke="#005CED" stroke-linejoin="round"/>
    <path d="M1.5 11.8h0m7-10.3h0m9.2 2.2h0m4.8 8.8h0m-5.8 10h0m-11.2-1.1h0M6.7 8.5h0m9.6 8.9h0" stroke="#005CED" stroke-width="2.3" stroke-linecap="round"/>
  `)],
]);
function providerIcon(m) {
  const mark = providerMarks.get(m.source) ?? localMark;
  if(typeof m.url !== 'string' || !/^https?:\/\//i.test(m.url)) return `<span class="provider-icon">${mark}</span>`;
  const label = `View on ${escape(m.source)}`;
  return `<a class="provider-icon" href="${escape(m.url)}" target="_blank" rel="noopener" aria-label="${label}" title="${label}">${mark}</a>`;
}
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
  $('#catalog').innerHTML=models.length?models.map(m=>`<article class="model-card"><div class="card-top"><span class="card-source">${providerIcon(m)}<span class="source">${escape(m.source)}${m.task&&m.task!=='unlisted'?' / '+escape(m.task.replaceAll('-', ' ').toUpperCase()):''}</span></span>${modelBadge(m)}</div><h3>${escape(m.name||m.id.split('/').at(-1))}</h3><span class="owner">${escape(m.author||(m.id.includes('/')?m.id.split('/')[0]:m.source))} / ${escape(m.architecture||'architecture not identified')}</span>${modelMetadata(m)}<p class="model-summary">${escape(m.source==='Local reference'?'Untrained compatibility fixture. '+summary(m):summary(m))}</p>${fheCost(m)}<div class="card-bottom"><span>${m.report?.counts?Object.values(m.report.counts).reduce((a,b)=>a+b,0)+' graph ops':'Metadata imported'}</span><button class="report-button" data-id="${escape(m.id)}" data-source="${escape(m.source)}">View report ↗</button></div></article>`).join(''):`<div class="empty"><strong>${stats.total?'No models match these filters.':'Your catalog starts here.'}</strong>${stats.total?'Try all models, a different size, or a broader search.':'Refresh to discover Hugging Face, timm, ONNX Model Zoo, torchvision and local reference models.'}<br><button class="secondary" id="empty-action">${stats.total?'Clear filters':'Discover models'}</button></div>`;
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
