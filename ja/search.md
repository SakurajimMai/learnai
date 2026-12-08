---
layout: default
title: 検索
---

## 検索

<input id="q" type="search" placeholder="タイトル・タグ・本文から記事を検索…" aria-label="記事を検索" autocomplete="off">
<p id="searchMeta" class="search-meta" aria-live="polite"></p>
<ul id="results"></ul>
<script>
const q = document.getElementById('q'), meta = document.getElementById('searchMeta'), box = document.getElementById('results');
let data = [], ready = false, loadErr = false;
fetch('search.json')
  .then(r => { if (!r.ok) throw new Error(r.status); return r.json(); })
  .then(d => { data = d; ready = true; if (q.value.trim()) run(); })
  .catch(() => { loadErr = true; if (q.value.trim()) run(); else meta.textContent = '検索インデックスの読み込みに失敗しました。後ほど再試行してください。'; });
function run() {
  const s = q.value.trim().toLowerCase();
  box.innerHTML = '';
  if (!s) { meta.textContent = ''; return; }
  if (loadErr) { meta.textContent = '検索インデックスの読み込みに失敗しました。後ほど再試行してください。'; return; }
  if (!ready) { meta.textContent = '検索インデックスを読み込み中…'; return; }
  const hits = data.filter(p => (p.title + ' ' + (p.tags || []).join(' ') + ' ' + (p.topic || '') + ' ' + p.content).toLowerCase().includes(s));
  meta.textContent = hits.length ? hits.length + ' 件の記事が見つかりました' : '該当する記事はありません';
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
