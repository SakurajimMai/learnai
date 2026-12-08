---
layout: default
title: 搜尋
description: "全文檢索 LearnAI 站內的繁體中文 AI 學習筆記與訓練實錄。"
robots: "noindex, follow"
sitemap: false
---

## 搜尋

<input id="q" type="search" aria-label="搜尋文章" placeholder="搜尋文章…" autocomplete="off">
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
  if (!hits.length) { box.innerHTML = '<li>沒有找到結果</li>'; return; }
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
