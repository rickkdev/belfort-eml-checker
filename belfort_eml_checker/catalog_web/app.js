const $ = (selector) => document.querySelector(selector);
let models = [], filter = 'candidates', visible = [], busy = false;
const labels = {'supported':'No static blockers','needs-approximation':'Needs approximation','unsupported':'Known blockers','unknown':'Unknown operations','not-analyzed':'Not analyzed'};
const candidate = m => ['supported','needs-approximation'].includes(m.verdict);
const escape = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const number = n => new Intl.NumberFormat('en', {notation:'compact',maximumFractionDigits:1}).format(n);
const badge = m => `<span class="status ${escape(m.verdict)}">${escape(labels[m.verdict] || 'Unverified')}</span>`;
function summary(m) {
  if(m.verdict === 'not-analyzed') return 'Metadata only. This architecture has not been checked.';
  const c=m.report.counts;
  if(c.unsupported) return `${c.unsupported} unsupported operations. Inspect the report for suggested changes.`;
  if(c.unknown) return `${c.unknown} operations need more evidence. Not a verified candidate.`;
  if(c['needs-approximation']) return `${c['needs-approximation']} activation operations need polynomial calibration and accuracy validation.`;
  return 'No static blockers found. Backend compilation and encrypted execution are not verified.';
}
function render() {
  $('#stat-total').textContent=models.length;
  $('#stat-candidates').textContent=models.filter(candidate).length;
  $('#stat-blocked').textContent=models.filter(m=>m.verdict==='unsupported').length;
  const query=$('#search').value.trim().toLowerCase(), size=$('#size').value;
  // A cached page from before these filters existed must still load its catalog.
  const source=$('#source')?.value ?? 'all', task=$('#task')?.value ?? 'all';
  visible=models.filter(m=>(`${m.id} ${m.architecture||''} ${m.task}`).toLowerCase().includes(query))
    .filter(m=>source==='all'||m.source===source)
    .filter(m=>task==='all'||m.input_type===task)
    .filter(m=>filter==='all'||(filter==='candidates'?candidate(m):filter==='unverified'?['not-analyzed','unknown'].includes(m.verdict):m.verdict===filter))
    .filter(m=>size==='all'||(m.parameters && m.parameters<=Number(size)*1e6));
  const sort=$('#sort').value;
  visible.sort((a,b)=>sort==='name'?a.id.localeCompare(b.id):sort==='parameters'?(a.parameters??Infinity)-(b.parameters??Infinity):(b.downloads||0)-(a.downloads||0));
  $('#result-count').textContent=`${visible.length} ${visible.length===1?'model':'models'} shown`;
  $('#catalog').setAttribute('aria-busy','false');
  $('#catalog').innerHTML=visible.length?visible.map(m=>`<article class="model-card"><div class="card-top"><span class="source">${escape(m.source)} / ${escape(m.task==='image-classification'?'VISION':m.task.toUpperCase())}</span>${badge(m)}</div><h3>${escape(m.id.split('/')[1])}</h3><span class="owner">${escape(m.id.split('/')[0])} / ${escape(m.architecture||'architecture unverified')}</span><div class="model-meta"><div><strong>${m.parameters?number(m.parameters):'—'}</strong>parameters</div><div><strong>${m.downloads==null?'—':number(m.downloads)}</strong>downloads / month</div><div><strong>${m.input_shape?m.input_shape.slice(1).join(' × '):'—'}</strong>input shape</div></div><p class="model-summary">${escape(m.source==='Local reference'?'Untrained compatibility fixture. '+summary(m):summary(m))}</p><div class="card-bottom"><span>${m.report?Object.values(m.report.counts).reduce((a,b)=>a+b,0)+' graph ops':'Metadata imported'}</span><button class="report-button" data-id="${escape(m.id)}">View report ↗</button></div></article>`).join(''):`<div class="empty"><strong>${models.length?'No models match these filters.':'Your catalog starts here.'}</strong>${models.length?'Try all models, a different size, or a broader search.':'Refresh to discover Hugging Face and torchvision architectures plus local tabular and 1D fixtures.'}<br><button class="secondary" id="empty-action">${models.length?'Clear filters':'Discover models'}</button></div>`;
  $('#empty-action')?.addEventListener('click',()=>models.length?clearFilters():runImport(null));
  const latest=models.map(m=>m.checked_at).sort().at(-1);
  if(latest) $('#updated').textContent=`Last checked ${new Date(latest).toLocaleString([], {dateStyle:'medium',timeStyle:'short'})} · Hugging Face, torchvision & local fixtures`;
}
function clearFilters(){filter='all';$('#search').value='';$('#size').value='all';for(const id of ['#source','#task']){const select=$(id);if(select)select.value='all';}syncTabs();render();}
function syncTabs(){document.querySelectorAll('[data-filter]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.filter===filter)));}
async function load(){try{const response=await fetch('/api/models');if(!response.ok)throw Error('The catalog could not be loaded. Refresh the page to try again.');models=(await response.json()).models;$('#load-error').hidden=true;render();}catch(e){$('#load-error').hidden=false;$('#load-error').textContent=e.message;$('#catalog').setAttribute('aria-busy','false');}}
async function runImport(link){
  if(busy)return;busy=true;$('#import-button').disabled=true;$('#refresh').disabled=true;$('#import-feedback').className='';
  $('#import-feedback').textContent=link?'Retrieving public metadata and checking architecture… This can take a minute per new architecture.':'Refreshing Hugging Face, torchvision, and local reference models… This can take several minutes. The saved catalog stays available.';
  try{
    const response=await fetch(link?'/api/import':'/api/refresh',{method:'POST',headers:{'Content-Type':'application/json'},...(link?{body:JSON.stringify({link})}:{})});
    const data=await response.json();if(!response.ok)throw Error(typeof data.detail==='string'?data.detail:'Please provide a valid Hugging Face link.');
    await load();
    if(link){clearFilters();const ids=data.imported.map(m=>m.id);if(ids.length===1){$('#search').value=ids[0];render();}}
    const checked=data.imported.filter(m=>m.report).length;
    $('#import-feedback').textContent=`${data.imported.length} ${data.imported.length===1?'entry':'entries'} imported · ${checked} locally analyzed · ${data.imported.length-checked} unverified.${data.errors.length?' '+data.errors.length+' could not be fetched: '+data.errors.map(e=>e.id).join(', '):''}${!data.imported.length?' No public models were found for this link.':''}`;
  }catch(e){$('#import-feedback').className='error';$('#import-feedback').textContent=e.message;}
  finally{busy=false;$('#import-button').disabled=false;$('#refresh').disabled=false;}
}
function details(id){
  const m=models.find(m=>m.id===id);if(!m)return;
  const ops=m.report?.operations||[];
  const order={'unsupported':0,'unknown':1,'needs-approximation':2,'supported':3};
  $('#detail-content').innerHTML=`<h2>${escape(m.id)}</h2>${badge(m)}<p class="detail-meta"><a href="${escape(m.url)}" target="_blank" rel="noreferrer">Open source / ${escape(m.source)} ↗</a><br>License: ${escape(typeof m.license==='string'?m.license:JSON.stringify(m.license))} · Checked: ${escape(new Date(m.checked_at).toLocaleString())}<br>Revision: <code>${escape(m.revision||'unavailable')}</code>${m.implementation?'<br>Implementation: '+escape(m.implementation):''}${m.input_shape?'<br>Input: ['+m.input_shape.join(', ')+'] · Random weights · Eval mode':''}</p><p class="detail-note">${escape(m.note||'This is a static check of a locally constructed architecture, not the downloaded trained model. No MLIR compilation or encrypted inference was run. CKKS depth and accuracy are not measured.')}</p>${ops.length?'<h3>Operation evidence</h3><p class="detail-meta">Repeated operations are grouped. Suggestions come directly from the checker.</p>':''}${[...ops].sort((a,b)=>order[a.status]-order[b.status]).map(op=>`<section class="operation"><div class="operation-title">${badge({verdict:op.status})}<code>${escape(op.op)}</code><small>×${op.occurrences}</small></div><p>${escape(op.reason)}</p>${op.fix?'<p><strong>Suggested change:</strong> '+escape(op.fix)+'</p>':''}${op.accuracy?'<p><strong>Accuracy:</strong> '+escape(op.accuracy)+'</p>':''}<small>Source: ${escape(op.source)}</small></section>`).join('')}`;
  $('#details').showModal();
}
$('#search').addEventListener('input',render);$('#size').addEventListener('change',render);$('#sort').addEventListener('change',render);
$('#source')?.addEventListener('change',render);$('#task')?.addEventListener('change',render);
document.querySelectorAll('[data-filter]').forEach(b=>b.addEventListener('click',()=>{filter=b.dataset.filter;if(filter==='unverified')$('#size').value='all';syncTabs();render();}));
$('#import-form').addEventListener('submit',e=>{e.preventDefault();runImport($('#import-link').value.trim());});
$('#refresh').addEventListener('click',()=>runImport(null));
$('#catalog').addEventListener('click',e=>{const button=e.target.closest('[data-id]');if(button)details(button.dataset.id);});
$('#close-details').addEventListener('click',()=>$('#details').close());
$('#details').addEventListener('click',e=>{if(e.target===$('#details')){const r=e.target.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)e.target.close();}});
$('#export').addEventListener('click',()=>{const blob=new Blob([JSON.stringify(visible,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='eml-model-shortlist.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
load();
