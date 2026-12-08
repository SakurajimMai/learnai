---
layout: default
title: タグ
---

## タグ

<p class="back-link"><a href="browse.html">← 一覧に戻る</a></p>

{% assign posts = site.pages | where: "article", true | where: "dir", "/ja/" | sort: "date" | reverse %}{% assign alltags = posts | map: "tags" | join: "," | split: "," | uniq | sort %}{% for t in alltags %}### #{{ t }}

{% for p in posts %}{% if p.tags contains t %}- {{ p.date | date: "%Y-%m-%d" }} · [{{ p.title }}]({{ p.url | relative_url }})
{% endif %}{% endfor %}
{% endfor %}
