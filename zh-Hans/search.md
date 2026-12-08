---
layout: default
title: 搜索
---

## 搜索

<input id="q" type="search" placeholder="输入关键词搜索标题、标签或正文…" aria-label="搜索文章" autocomplete="off">
<p id="searchMeta" class="search-meta" aria-live="polite"></p>
<ul id="results"></ul>
<script>
const q = document.getElementById('q'), meta = document.getElementById('searchMeta'), box = document.getElementById('results');
let data = [], ready = false, loadErr = false;
fetch('search.json')
  .then(r => { if (!r.ok) throw new Error(r.status); return r.json(); })
  .then(d => { data = d; ready = true; if (q.value.trim()) run(); })
  .catch(() => { loadErr = true; if (q.value.trim()) run(); else meta.textContent = '搜索索引加载失败，请稍后重试。'; });
function run() {
  const s = q.value.trim().toLowerCase();
  box.innerHTML = '';
  if (!s) { meta.textContent = ''; return; }
  if (loadErr) { meta.textContent = '搜索索引加载失败，请稍后重试。'; return; }
  if (!ready) { meta.textContent = '正在加载搜索索引…'; return; }
  const hits = data.filter(p => (p.title + ' ' + (p.tags || []).join(' ') + ' ' + (p.topic || '') + ' ' + p.content).toLowerCase().includes(s));
  meta.textContent = hits.length ? '找到 ' + hits.length + ' 篇匹配文章' : '没有找到匹配的文章';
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
