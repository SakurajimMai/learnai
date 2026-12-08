---
layout: default
title: 標籤
---

## 標籤

<p class="back-link"><a href="browse.html">← 返回瀏覽</a></p>

{% assign posts = site.pages | where: "article", true | where: "dir", "/zh-Hant/" | sort: "date" | reverse %}{% assign alltags = posts | map: "tags" | join: "," | split: "," | uniq | sort %}{% for t in alltags %}### #{{ t }}

{% for p in posts %}{% if p.tags contains t %}- {{ p.date | date: "%Y-%m-%d" }} · [{{ p.title }}]({{ p.url | relative_url }})
{% endif %}{% endfor %}
{% endfor %}
