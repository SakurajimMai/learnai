---
layout: default
title: Search
description: "Search English AI learning notes and hands-on training experiment records on LearnAI."
robots: "noindex, follow"
sitemap: false
---

## Search

<input id="q" type="search" aria-label="Search posts" placeholder="Search posts…" autocomplete="off">
<ul id="results" aria-live="polite"></ul>
<script>
const q = document.getElementById('q'), box = document.getElementById('results');
let data = [];
fetch('search.json').then(r => r.json()).then(d => {
  data = d;
  const initQ = new URLSearchParams(location.search).get('q');
  if (initQ && !q.value) q.value = initQ;
  if (q.value.trim()) run();
});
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
