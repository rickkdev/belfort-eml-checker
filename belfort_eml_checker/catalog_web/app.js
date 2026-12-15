const $ = (selector) => document.querySelector(selector);
let filter = 'candidates', page = 1, totalPages = 0, busy = false, loading = 0;
let searchTimer, pollTimer, scraping = false, detailRequest = 0;
const labels = {'supported':'No static blockers','needs-approximation':'Needs approximation','unsupported':'Known blockers','unknown':'Unknown operations','not-analyzed':'Not analyzed'};
const escape = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const number = n => new Intl.NumberFormat('en', {notation:'compact',maximumFractionDigits:1}).format(n);
const badge = m => `<span class="status ${escape(m.verdict)}">${escape(labels[m.verdict] || 'Unverified')}</span>`;
function summary(m) {
  if(!m.report?.counts) return m.note || 'Metadata only. This architecture has not been checked.';
  const c=m.report.counts;
  if(c.unsupported) return `${c.unsupported} unsupported operations. Inspect the report for suggested changes.`;
  if(c.unknown) return `${c.unknown} operations need more evidence. Not a verified candidate.`;
  if(c['needs-approximation']) return `${c['needs-approximation']} activation operations need polynomial calibration and accuracy validation.`;
  return 'No static blockers found. Backend compilation and encrypted execution are not verified.';
}
function render(data) {
  const {models, total, page_size, stats, latest_checked_at: latest} = data;
  page=data.page;
  totalPages=data.total_pages;
  $('#stat-total').textContent=stats.total.toLocaleString();
  $('#stat-candidates').textContent=stats.candidates.toLocaleString();
  $('#stat-blocked').textContent=stats.blocked.toLocaleString();
  $('#stat-unverified')?.replaceChildren(stats.unverified.toLocaleString());
  $('#result-count').textContent=total?`${((page-1)*page_size+1).toLocaleString()}–${((page-1)*page_size+models.length).toLocaleString()} of ${total.toLocaleString()} models`:'0 models shown';
  $('#pagination')?.toggleAttribute('hidden',totalPages<=1);
  $('#previous-page')?.toggleAttribute('disabled',page<=1);
  $('#next-page')?.toggleAttribute('disabled',page>=totalPages);
  $('#page-info')?.replaceChildren(`Page ${page} of ${totalPages}`);
  $('#catalog').setAttribute('aria-busy','false');
  $('#catalog').innerHTML=models.length?models.map(m=>`<article class="model-card"><div class="card-top"><span class="source">${escape(m.source)} / ${escape(m.task==='image-classification'?'VISION':(m.task||'unlisted').toUpperCase())}</span>${badge(m)}</div><h3>${escape(m.name||m.id.split('/').at(-1))}</h3><span class="owner">${escape(m.id.includes('/')?m.id.split('/')[0]:m.source)} / ${escape(m.architecture||'architecture unverified')}</span><div class="model-meta"><div><strong>${m.parameters?number(m.parameters):'—'}</strong>parameters</div><div><strong>${m.downloads==null?'—':number(m.downloads)}</strong>downloads / month</div><div><strong>${m.input_shape?m.input_shape.slice(1).join(' × '):'—'}</strong>input shape</div></div><p class="model-summary">${escape(m.source==='Local reference'?'Untrained compatibility fixture. '+summary(m):summary(m))}</p><div class="card-bottom"><span>${m.report?.counts?Object.values(m.report.counts).reduce((a,b)=>a+b,0)+' graph ops':'Metadata imported'}</span><button class="report-button" data-id="${escape(m.id)}" data-source="${escape(m.source)}">View report ↗</button></div></article>`).join(''):`<div class="empty"><strong>${stats.total?'No models match these filters.':'Your catalog starts here.'}</strong>${stats.total?'Try all models, a different size, or a broader search.':'Refresh to discover Hugging Face, timm, ONNX Model Zoo, torchvision and local reference models.'}<br><button class="secondary" id="empty-action">${stats.total?'Clear filters':'Discover models'}</button></div>`;
  $('#empty-action')?.addEventListener('click',()=>stats.total?clearFilters():runImport(null));
  if(latest) $('#updated').textContent=`Last checked ${new Date(latest).toLocaleString([], {dateStyle:'medium',timeStyle:'short'})}`;
}
function clearFilters(query=''){filter='all';$('#search').value=query;$('#size').value='all';for(const id of ['#source','#task']){const select=$(id);if(select)select.value='all';}syncTabs();resetPage();}
function syncTabs(){document.querySelectorAll('[data-filter]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.filter===filter)));}
function params(){return new URLSearchParams({q:$('#search').value.trim(),size:$('#size').value,sort:$('#sort').value,source:$('#source')?.value??'all',input_type:$('#task')?.value??'all',filter});}
async function json(url, options){
  const response=await fetch(url, options);
  const data=await response.json();
  if(!response.ok)throw Object.assign(Error(typeof data.detail==='string'?data.detail:'The request could not be completed. Try again.'),{status:response.status});
  return data;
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
    const data=await json('/api/models?'+query);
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
  if(busy||scraping)return;busy=true;syncBusy();
  feedback(link?'Retrieving public metadata and checking architecture… This can take a minute per new architecture.':'Starting background discovery. The saved catalog stays available.');
  try{
    const data=await json(link?'/api/import':'/api/refresh',{method:'POST',headers:{'Content-Type':'application/json'},...(link?{body:JSON.stringify({link})}:{})});
    if(!link){showProgress(data);return;}
    clearFilters(data.imported.length===1?data.imported[0].id:'');
    const checked=data.imported.filter(m=>m.report).length;
    feedback(`${data.imported.length} ${data.imported.length===1?'entry':'entries'} imported · ${checked} locally analyzed · ${data.imported.length-checked} unverified.${data.errors.length?' '+data.errors.length+' could not be fetched: '+data.errors.map(e=>e.id).join(', '):''}${!data.imported.length?' No public models were found for this link.':''}`);
  }catch(e){feedback(e.message,true);if(e.status===409)load();}
  finally{busy=false;syncBusy();}
}
async function details(id,source){
  const token=++detailRequest;
  let m;
  try{m=await json('/api/models/'+id.split('/').map(encodeURIComponent).join('/')+'?'+new URLSearchParams({source}));}
  catch(e){if(token===detailRequest)feedback(e.message,true);return;}
  if(token!==detailRequest)return;
  const ops=m.report?.operations||[];
  const order={'unsupported':0,'unknown':1,'needs-approximation':2,'supported':3};
  $('#detail-content').innerHTML=`<h2>${escape(m.id)}</h2>${badge(m)}<p class="detail-meta"><a href="${escape(m.url)}" target="_blank" rel="noreferrer">Open source / ${escape(m.source)} ↗</a><br>License: ${escape(typeof m.license==='string'?m.license:JSON.stringify(m.license))} · Checked: ${escape(new Date(m.checked_at).toLocaleString())}<br>Revision: <code>${escape(m.revision||'unavailable')}</code>${m.implementation?'<br>Implementation: '+escape(m.implementation):''}${m.input_shape?'<br>Input: ['+m.input_shape.join(', ')+'] · Random weights · Eval mode':''}</p><p class="detail-note">${escape(m.note||'This is a static check of a locally constructed architecture, not the downloaded trained model. No MLIR compilation or encrypted inference was run. CKKS depth and accuracy are not measured.')}</p>${ops.length?'<h3>Operation evidence</h3><p class="detail-meta">Repeated operations are grouped. Suggestions come directly from the checker.</p>':''}${[...ops].sort((a,b)=>order[a.status]-order[b.status]).map(op=>`<section class="operation"><div class="operation-title">${badge({verdict:op.status})}<code>${escape(op.op)}</code><small>×${op.occurrences}</small></div><p>${escape(op.reason)}</p>${op.fix?'<p><strong>Suggested change:</strong> '+escape(op.fix)+'</p>':''}${op.accuracy?'<p><strong>Accuracy:</strong> '+escape(op.accuracy)+'</p>':''}<small>Source: ${escape(op.source)}</small></section>`).join('')}`;
  $('#details').showModal();
}
$('#search').addEventListener('input',()=>{clearTimeout(searchTimer);searchTimer=setTimeout(resetPage,250);});
$('#size').addEventListener('change',resetPage);$('#sort').addEventListener('change',resetPage);
$('#source')?.addEventListener('change',resetPage);$('#task')?.addEventListener('change',resetPage);
$('#previous-page')?.addEventListener('click',()=>{if(page>1){page--;load();}});
$('#next-page')?.addEventListener('click',()=>{if(page<totalPages){page++;load();}});
document.querySelectorAll('[data-filter]').forEach(b=>b.addEventListener('click',()=>{filter=b.dataset.filter;if(['all','unverified'].includes(filter))$('#size').value='all';syncTabs();resetPage();}));
$('#import-form').addEventListener('submit',e=>{e.preventDefault();runImport($('#import-link').value.trim());});
$('#refresh').addEventListener('click',()=>runImport(null));
$('#catalog').addEventListener('click',e=>{const button=e.target.closest('[data-id]');if(button)details(button.dataset.id,button.dataset.source);});
$('#close-details').addEventListener('click',()=>$('#details').close());
$('#details').addEventListener('click',e=>{if(e.target===$('#details')){const r=e.target.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)e.target.close();}});
$('#export').addEventListener('click',async()=>{
  try{
    const models=await json('/api/models/export?'+params());
    const blob=new Blob([JSON.stringify(models,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');
    a.href=url;a.download='eml-model-shortlist.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  }catch(e){loadError(e);}
});
load();
