---
layout: default
title: Search
---

## Search

<input id="q" type="search" placeholder="Search posts…" autocomplete="off">
<ul id="results"></ul>
<script>
const q = document.getElementById('q'), box = document.getElementById('results');
let data = [];
fetch('search.json').then(r => r.json()).then(d => { data = d; });
function run() {
  const s = q.value.trim().toLowerCase();
  box.innerHTML = '';
  if (!s) return;
  const hits = data.filter(p => (p.title + ' ' + (p.tags || []).join(' ') + ' ' + (p.topic || '') + ' ' + p.content).toLowerCase().includes(s));
  if (!hits.length) { box.innerHTML = '<li>No results</li>'; return; }
  hits.forEach(p => {
    const li = document.createElement('li');
    li.textContent = p.date + ' · ';
    const a = document.createElement('a');
    a.href = p.url;
    a.textContent = p.title;
    li.appendChild(a);
    box.appendChild(li);
  });
}
q.addEventListener('input', run);
</script>
