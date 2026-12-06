const $ = (s) => document.querySelector(s);
let lastRows = []; let lastInput = ""; let lastPrediction = null;
async function send(url, options) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || "Terjadi kesalahan. Coba lagi.");
  return data;
}
function showError(el, msg) { el.textContent = msg || ""; el.hidden = !msg; }
const pct = (x) => x == null ? "—" : Math.round(x * 100) + "%";
const textarea = $("#text");
textarea.addEventListener("input", () => $("#count").textContent = `${textarea.value.length.toLocaleString("id-ID")} / 2.000 karakter`);
document.querySelectorAll(".ex").forEach(b => b.addEventListener("click", () => {
  textarea.value = b.dataset.text; textarea.dispatchEvent(new Event("input")); analyse();
}));
$("#clear").addEventListener("click", () => {
  textarea.value = ""; textarea.dispatchEvent(new Event("input")); showError($("#err"), "");
  $("#verdict").hidden = true; $("#probability").hidden = true; $("#words").hidden = true;
  $("#clean-wrap").hidden = true; $("#word-empty").hidden = false; $("#empty").hidden = false;
});
$("#go").addEventListener("click", analyse);
textarea.addEventListener("keydown", e => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) analyse(); });

async function analyse() {
  const btn = $("#go"); showError($("#err"), "");
  if (!textarea.value.trim()) { showError($("#err"), "Tulis ulasan terlebih dahulu."); textarea.focus(); return; }
  btn.disabled = true; btn.innerHTML = "Menganalisis...";
  try { render(await send("/api/predict", {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({text:textarea.value})})); }
  catch(e) { showError($("#err"), e.message); }
  finally { btn.disabled = false; btn.innerHTML = 'Analisis ulasan <span>↗</span>'; }
}
function render(r) {
  $("#empty").hidden = true; $("#verdict").hidden = false; $("#probability").hidden = false;
  const v = $("#verdict"); v.className = "verdict-card " + (r.label === "Positif" ? "positive" : "negative");
  v.replaceChildren();
  const icon = document.createElement("div"); icon.className = "verdict-icon"; icon.textContent = r.label === "Positif" ? "✓" : "!";
  const copy = document.createElement("div"); const h = document.createElement("h3"); h.textContent = "Sentimen " + r.label;
  const p = document.createElement("p"); p.textContent = "Keyakinan model " + pct(r.confidence) + ".";
  copy.append(h,p); v.append(icon,copy);
  if (r.needs_review) { const note=document.createElement("p"); note.className="review-note"; note.textContent="Keyakinan model masih rendah. Periksa ulasan secara manual."; v.append(note); }
  $("#p-pos").textContent = pct(r.p_pos); $("#p-neg").textContent = pct(r.p_neg);
  $("#bar-pos").style.width = pct(r.p_pos); $("#bar-neg").style.width = pct(r.p_neg);
  const chips=$("#words"); chips.replaceChildren(); $("#word-empty").hidden = r.words.length > 0; chips.hidden = !r.words.length;
  r.words.forEach(w => {
    const c=document.createElement("span"); c.className="word-chip "+(w.skor>=0?"word-positive":"word-negative");
    c.textContent=w.kata; c.title="Skor kontribusi "+w.skor; chips.append(c);
  });
  $("#clean").textContent=r.clean || "(kosong)"; $("#clean-wrap").hidden=false;
  addHistory(lastInput, r);
  $("#result-section").scrollIntoView({behavior:"smooth",block:"start"});
}

// Riwayat lokal: disimpan di browser pengguna.
const HISTORY_KEY = "maskerlens_history_v2";
function readHistory(){ try{return JSON.parse(localStorage.getItem(HISTORY_KEY)||"[]");}catch(e){return [];} }
function addHistory(text, result){
  const items=readHistory();
  items.unshift({text, label:result.label, confidence:result.confidence, time:new Date().toLocaleString("id-ID")});
  localStorage.setItem(HISTORY_KEY,JSON.stringify(items.slice(0,20)));
  renderHistory();
}
function renderHistory(){
  const box=$("#history-list"), items=readHistory(); box.replaceChildren();
  if(!items.length){const e=document.createElement("div");e.className="history-empty";e.textContent="Belum ada riwayat analisis.";box.append(e);return;}
  items.forEach(item=>{
    const card=document.createElement("div");card.className="history-item";
    const body=document.createElement("div"), txt=document.createElement("p"), meta=document.createElement("small");
    txt.textContent=item.text;meta.textContent=item.time+" · Keyakinan "+pct(item.confidence);
    const tag=document.createElement("span");tag.className="badge "+(item.label==="Positif"?"positive":"negative");tag.textContent=item.label;
    body.append(txt,meta);card.append(body,tag);box.append(card);
  });
}
renderHistory();
$("#clear-history").addEventListener("click",()=>{localStorage.removeItem(HISTORY_KEY);renderHistory();});
document.querySelectorAll(".correct-btn").forEach(btn=>btn.addEventListener("click",async()=>{
  if(!lastInput)return;
  const status=$("#feedback-status");status.textContent="Menyimpan koreksi...";
  try{
    const r=await send("/api/feedback",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({text:lastInput,label:btn.dataset.label})});
    status.textContent=r.message+" Jalankan python train.py agar model mempelajarinya.";
  }catch(e){status.textContent=e.message;}
}));

// Batch upload
const file=$("#file"), drop=$("#drop");
file.addEventListener("change",()=>file.files[0]&&upload(file.files[0]));
["dragover","dragenter"].forEach(t=>drop.addEventListener(t,e=>{e.preventDefault();drop.classList.add("over");}));
["dragleave","drop"].forEach(t=>drop.addEventListener(t,e=>{e.preventDefault();drop.classList.remove("over");}));
drop.addEventListener("drop",e=>{if(e.dataTransfer.files[0])upload(e.dataTransfer.files[0]);});
async function upload(f) {
  showError($("#berr"),"");
  if (!/\.(csv|xlsx)$/i.test(f.name)) { showError($("#berr"),"Pilih file dengan format CSV atau XLSX."); return; }
  if (f.size > 5*1024*1024) { showError($("#berr"),"Ukuran file maksimal 5 MB."); return; }
  $("#fileName").textContent="Memproses "+f.name+"...";
  const fd=new FormData(); fd.append("file",f);
  try {
    const r=await send("/api/batch",{method:"POST",body:fd}); lastRows=r.rows;
    $("#nPos").textContent=r.n_pos; $("#nNeg").textContent=r.n_neg; $("#nReview").textContent=r.n_review;
    const tb=$("#rows"); tb.replaceChildren();
    r.rows.forEach(x=>{
      const tr=document.createElement("tr"), a=document.createElement("td"); a.textContent=x.ulasan;
      const b=document.createElement("td"), badge=document.createElement("span");
      badge.className="badge "+(x.label==="Positif"?"positive":x.label==="Negatif"?"negative":"neutral"); badge.textContent=x.label;b.append(badge);
      const c=document.createElement("td"); c.textContent=pct(x.p_pos); tr.append(a,b,c);tb.append(tr);
    });
    $("#trunc").hidden=!r.truncated; $("#batch-results").hidden=false;
    $("#fileName").textContent=`${f.name} · ${r.rows.length} ulasan berhasil diproses`;
  } catch(e) { showError($("#berr"),e.message); $("#fileName").textContent="Pilih file atau seret ke area ini"; }
}
$("#dl").addEventListener("click",()=>{
  const q=s=>'"'+String(s??"").replace(/"/g,'""')+'"';
  const csv="Ulasan,Sentimen,Probabilitas_Positif,Keyakinan\n"+lastRows.map(r=>[q(r.ulasan),q(r.label),r.p_pos??"",r.confidence??""].join(",")).join("\n");
  const url=URL.createObjectURL(new Blob(["\ufeff"+csv],{type:"text/csv;charset=utf-8"}));
  const a=document.createElement("a");a.href=url;a.download="hasil_sentimen_masker.csv";a.click();URL.revokeObjectURL(url);
});
