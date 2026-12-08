---
layout: default
title: 年份
---

## 年份

<p class="back-link"><a href="browse.html">← 返回瀏覽</a></p>

{% assign posts = site.pages | where: "article", true | where: "dir", "/zh-Hant/" | sort: "date" | reverse %}{% capture yrs %}{% for p in posts %}{% unless forloop.first %},{% endunless %}{{ p.date | date: "%Y" }}{% endfor %}{% endcapture %}{% assign years = yrs | split: "," | uniq | sort | reverse %}{% for y in years %}### {{ y }}

{% for p in posts %}{% assign py = p.date | date: "%Y" %}{% if py == y %}- {{ p.date | date: "%Y-%m-%d" }} · [{{ p.title }}]({{ p.url | relative_url }})
{% endif %}{% endfor %}
{% endfor %}
