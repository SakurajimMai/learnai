---
layout: default
title: 検索
description: "LearnAI 日本語版の AI 学習ノート・実験記録を全文検索します。"
robots: "noindex, follow"
sitemap: false
---

## 検索

<input id="q" type="search" aria-label="記事を検索" placeholder="記事を検索…" autocomplete="off">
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
  if (!hits.length) { box.innerHTML = '<li>結果がありません</li>'; return; }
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
