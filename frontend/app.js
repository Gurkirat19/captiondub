const $=s=>document.querySelector(s);
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const ts=s=>{const m=Math.floor(s/60),x=(s%60).toFixed(1).padStart(4,"0");return m+":"+x};
let jobId=null;

const STAGE_META=[
 ["asr","01 · ASR","Whisper speech-to-text","WER · confidence"],
 ["translation","02 · NLP","Gemini / Llama-3.3 translation","segment coverage"],
 ["nlp-analytics","03 · Analytics","Summary · chapters · sentiment","extractive NLP"],
 ["tts","04 · TTS","Neural voice dub","alignment coverage"]];
function renderPipeline(done={}){
  $("#pipeline").innerHTML=STAGE_META.map(([key,title,model,metric])=>{
    const d=done[key];
    return `<div class="stage ${d?"on":""}"><b>${title}</b><span class="model">${model}</span>
    <span class="metric">${metric}${d?` · ${d.latency_ms} ms`:""}</span></div>`}).join("");
}
renderPipeline();

fetch("/api/models").then(r=>r.json()).then(d=>{
  $("#model-cards").innerHTML=d.models.map(m=>
   `<article class="model-card"><span class="tag">${esc(m.stage.toUpperCase())}</span>
    <h3>${esc(m.name)}</h3><p><b>${esc(m.task)}</b> — ${esc(m.role)}</p>
    <p class="fallback">Fallback: ${esc(m.fallback)}</p><code>${esc(m.install)}</code></article>`).join("");
}).catch(()=>{});

$("#job-form").addEventListener("submit",async e=>{
  e.preventDefault();
  const btn=$("#go"),status=$("#status");
  btn.disabled=true;btn.textContent="Running ML pipeline…";renderPipeline();
  try{
    const r=await fetch("/api/jobs",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({url:$("#url").value,translate:$("#translate").checked,
        reference_text:$("#reference").value})});
    const data=await r.json();
    if(!r.ok)throw new Error(data.detail||"Request failed");
    jobId=data.id;
    renderPipeline(Object.fromEntries(data.pipeline_stages.map(s=>[s.stage,s])));
    $("#result").hidden=false;
    $("#source").textContent="Source: "+data.source+" · video "+data.video_id;
    const m=data.analysis.metrics, wer=m.wer||{};
    const cards=[
      ["Avg confidence",m.avg_confidence_proxy,"heuristic proxy"],
      ["WER",wer.wer==null?"—":wer.wer,wer.wer==null?"needs reference":"word error rate"],
      ["Speech coverage",Math.round(m.speech_coverage*100)+"%","alignment"],
      ["Words / min",m.words_per_minute,m.words+" words · "+m.segments+" segments"],
      ["Sentiment",data.analysis.sentiment.overall_label,"score "+data.analysis.sentiment.overall_score],
      ["Duration",m.duration_s+"s","avg gap "+m.avg_gap_s+"s"]];
    $("#metrics").innerHTML=cards.map(([k,v,sub])=>
      `<div class="metric-card"><span>${k}</span><b>${esc(v)}</b><small>${esc(sub)}</small></div>`).join("");
    $("#summary").textContent=data.analysis.summary||"—";
    $("#chapters").innerHTML=data.analysis.chapters.map(c=>
      `<li><span class="time">${ts(c.start)}</span> ${esc(c.title)} <small>(${c.segments} segments)</small></li>`).join("");
    const s=data.analysis.sentiment;
    $("#sentiment").textContent=`Overall ${s.overall_label} (${s.overall_score}) · ${s.positive_hits} positive / ${s.negative_hits} negative signals`;
    const labels={srt:"Captions .srt",vtt:"Captions .vtt",srt_en:"English .srt",
      vtt_en:"English .vtt",audio:"Dubbed audio .wav",video:"Dubbed video .mp4"};
    $("#downloads").innerHTML=Object.entries(data.downloads).filter(([,u])=>u)
      .map(([k,u])=>`<a href="${u}" download>${labels[k]}</a>`).join("");
    $("#segments").innerHTML=data.segments.map(sg=>
      `<tr><td class="time">${ts(sg.start)} → ${ts(sg.end)}</td><td>${esc(sg.text)}</td>
       <td>${esc(sg.translated||"—")}</td><td class="conf">${sg.confidence??"—"}</td></tr>`).join("");
    if(data.downloads.audio)$("#audio").src=data.downloads.audio;
    if(data.downloads.video)$("#video").src=data.downloads.video;
    status.textContent="Pipeline done — ASR, translation, analytics and TTS complete.";
    $("#result").scrollIntoView({behavior:"smooth"});
  }catch(err){status.textContent="Error: "+err.message}
  btn.disabled=false;btn.textContent="Run pipeline";
});

$("#search-form").addEventListener("submit",async e=>{
  e.preventDefault();
  if(!jobId)return;
  const r=await fetch(`/api/jobs/${jobId}/search`,{method:"POST",
    headers:{"Content-Type":"application/json"},
    body:JSON.stringify({query:$("#query").value,top_k:3})});
  const d=await r.json();
  $("#hits").innerHTML=(d.hits||[]).map(h=>
    `<li><span class="time">${ts(h.start)}</span> ${esc(h.text)} <small>cosine ${h.score}</small></li>`).join("")
    ||"<li>No matching segment.</li>";
});
