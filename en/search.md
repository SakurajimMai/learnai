---
layout: default
title: Search
---

## Search

<input id="q" type="search" placeholder="Search titles, tags, or content…" aria-label="Search posts" autocomplete="off">
<p id="searchMeta" class="search-meta" aria-live="polite"></p>
<ul id="results"></ul>
<script>
const q = document.getElementById('q'), meta = document.getElementById('searchMeta'), box = document.getElementById('results');
let data = [], ready = false, loadErr = false;
fetch('search.json')
  .then(r => { if (!r.ok) throw new Error(r.status); return r.json(); })
  .then(d => { data = d; ready = true; if (q.value.trim()) run(); })
  .catch(() => { loadErr = true; if (q.value.trim()) run(); else meta.textContent = 'Failed to load search index. Please try again later.'; });
function run() {
  const s = q.value.trim().toLowerCase();
  box.innerHTML = '';
  if (!s) { meta.textContent = ''; return; }
  if (loadErr) { meta.textContent = 'Failed to load search index. Please try again later.'; return; }
  if (!ready) { meta.textContent = 'Loading search index…'; return; }
  const hits = data.filter(p => (p.title + ' ' + (p.tags || []).join(' ') + ' ' + (p.topic || '') + ' ' + p.content).toLowerCase().includes(s));
  meta.textContent = hits.length ? hits.length + (hits.length === 1 ? ' result' : ' results') : 'No results';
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
