'use strict';
const $ = id => document.getElementById(id);
const agents = [...document.querySelectorAll('.agent')];
let timer, started, completed = false;
function active(name) {
  agents.forEach(el => {
    const on = el.dataset.agent === name;
    el.classList.toggle('active', on);
    el.querySelector('.status').textContent = on ? 'Running' : el.dataset.done ? 'Done' : 'Idle';
  });
}
function score(value) {
  $('score').textContent = value == null ? '—' : `${value}/10`;
  $('score-bar').style.width = `${value == null ? 0 : Math.max(0, Math.min(10, value))*10}%`;
}
function addEvent(e) {
  const node = agents.find(el => el.dataset.agent === e.agent);
  if (node) node.dataset.done = 'true';
  active(null);
  const d = document.createElement('details'); d.className = 'event';
  const heading = document.createElement('summary');
  const name = e.agent.charAt(0).toUpperCase()+e.agent.slice(1);
  heading.textContent = `${e.step}. ${name}${e.agent==='reviewer' ? ` · ${e.decision} · ${e.score}/10` : ''}`;
  const meta = document.createElement('small'); meta.textContent = `Revision ${e.revision_count} · ${e.elapsed_time}s · ${e.model || 'Unknown request model'}`;
  const body = document.createElement('pre'); body.textContent = e.draft || e.feedback || e.revision_instructions || (e.decision==='PASS' ? 'Review approved.' : 'Node completed.');
  d.append(heading,meta,body); d.open = e.agent !== 'writer'; $('events').append(d);
  $('calls').textContent = e.step; $('revisions').textContent = e.revision_count;
  if (e.agent==='reviewer') score(e.score);
}
function handle(type,data) {
  if (type==='active') { active(data.agent); $('run-status').textContent = `${data.agent} running…`; }
  if (type==='agent') addEvent(data);
  if (type==='failure') throw new Error(data.message || 'Workflow failed.');
  if (type==='complete') {
    completed = true; active(null); score(data.final_score);
    $('answer').textContent = data.final_answer; $('answer').classList.remove('empty');
    $('approval').hidden=false; $('approval').classList.toggle('warn',!data.approved);
    $('approval').textContent = data.approved ? '✓ Approved by reviewer' : 'Not approved — '+(data.termination_reason==='maximum_revisions_reached'?'revision limit reached':'workflow ended');
    $('final-feedback').textContent=data.final_feedback || ''; $('final-feedback').hidden=!data.final_feedback;
    $('copy').disabled=!data.final_answer; $('run-status').textContent=data.approved?'Completed':'Completed · unapproved';
    $('elapsed').textContent=`${data.execution_time}s`;
    $('calls').textContent=data.total_agent_calls; $('revisions').textContent=data.revision_count;
  }
}
function consume(frame) {
  let type='message'; const data=[];
  for(const line of frame.split(/\r?\n/)) {
    if(line.startsWith('event:')) type=line.slice(6).trim();
    if(line.startsWith('data:')) data.push(line.slice(5).trimStart());
  }
  if(data.length) handle(type,JSON.parse(data.join('\n')));
}
$('query-form').addEventListener('submit',async ev=>{
  ev.preventDefault(); const topic=$('topic').value.trim(); if(!topic)return;
  $('run').disabled=true; $('copy').disabled=true; $('error').hidden=true; $('approval').hidden=true; $('final-feedback').hidden=true;
  $('events').replaceChildren(); $('answer').textContent='Waiting for the final reviewed answer…'; $('answer').classList.add('empty');
  agents.forEach(el=>delete el.dataset.done); active(null); score(null); $('calls').textContent='0'; $('revisions').textContent='0'; $('elapsed').textContent='0s';
  completed=false; started=performance.now(); $('run-status').textContent='Connecting…';
  timer=setInterval(()=>{$('elapsed').textContent=`${((performance.now()-started)/1000).toFixed(1)}s`;},150);
  let reader;
  try {
    const response=await fetch('/api/stream',{method:'POST',headers:{'Content-Type':'application/json','Accept':'text/event-stream'},body:JSON.stringify({topic})});
    if(!response.ok) {const err=await response.json().catch(()=>({}));throw new Error(typeof err.detail==='string'?err.detail:`HTTP ${response.status}`);}
    if(!response.body)throw new Error('Streaming is not supported by this browser.');
    reader=response.body.getReader(); const decoder=new TextDecoder(); let buffer='';
    while(true) {
      const {done,value}=await reader.read(); if(done)break;
      buffer+=decoder.decode(value,{stream:true}); let match;
      while((match=/\r?\n\r?\n/.exec(buffer))) {const frame=buffer.slice(0,match.index);buffer=buffer.slice(match.index+match[0].length);consume(frame);}
    }
    buffer+=decoder.decode(); if(buffer.trim())consume(buffer);
    if(!completed)throw new Error('The stream ended before the workflow completed.');
  } catch(err) {
    $('error').textContent=err.message; $('error').hidden=false; $('run-status').textContent='Failed'; $('answer').textContent='No completed answer. See execution history and error details.'; active(null);
  } finally {if(reader)await reader.cancel().catch(()=>{});clearInterval(timer);$('run').disabled=false;}
});
$('copy').addEventListener('click',async()=>{try{await navigator.clipboard.writeText($('answer').textContent);$('copy').textContent='Copied';setTimeout(()=>$('copy').textContent='Copy',1500);}catch{ $('copy').textContent='Select text to copy'; }});
