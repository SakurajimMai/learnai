---
layout: default
title: 搜尋
---

## 搜尋

<input id="q" type="search" placeholder="輸入關鍵詞搜尋標題、標籤或正文…" aria-label="搜尋文章" autocomplete="off">
<p id="searchMeta" class="search-meta" aria-live="polite"></p>
<ul id="results"></ul>
<script>
const q = document.getElementById('q'), meta = document.getElementById('searchMeta'), box = document.getElementById('results');
let data = [], ready = false, loadErr = false;
fetch('search.json')
  .then(r => { if (!r.ok) throw new Error(r.status); return r.json(); })
  .then(d => { data = d; ready = true; if (q.value.trim()) run(); })
  .catch(() => { loadErr = true; if (q.value.trim()) run(); else meta.textContent = '搜尋索引載入失敗，請稍後重試。'; });
function run() {
  const s = q.value.trim().toLowerCase();
  box.innerHTML = '';
  if (!s) { meta.textContent = ''; return; }
  if (loadErr) { meta.textContent = '搜尋索引載入失敗，請稍後重試。'; return; }
  if (!ready) { meta.textContent = '正在載入搜尋索引…'; return; }
  const hits = data.filter(p => (p.title + ' ' + (p.tags || []).join(' ') + ' ' + (p.topic || '') + ' ' + p.content).toLowerCase().includes(s));
  meta.textContent = hits.length ? '找到 ' + hits.length + ' 篇匹配文章' : '沒有找到匹配的文章';
  hits.forEach(p => {
    const li = document.createElement('li');
    li.appendChild(document.createTextNode(p.date + ' · '));
    const a = document.createElement('a');
    a.href = p.url;
    a.textContent = p.title;
    li.appendChild(a);
    if (p.tags && p.tags.length) {
      const span = document.createElement('span');
      span.className = 'result-tags';
      span.textContent = p.tags.map(t => '#' + t).join(' ');
      li.appendChild(span);
    }
    box.appendChild(li);
  });
}
q.addEventListener('input', run);
</script>
