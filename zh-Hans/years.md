---
layout: default
title: 年份归档
description: "按发布年份时间线归档 LearnAI 的全部简体中文 AI 学习与训练实验文章。"
---

## Years

{% assign posts = site.pages | where: "article", true | where: "dir", "/zh-Hans/" | sort: "date" | reverse %}{% capture yrs %}{% for p in posts %}{% unless forloop.first %},{% endunless %}{{ p.date | date: "%Y" }}{% endfor %}{% endcapture %}{% assign years = yrs | split: "," | uniq | sort | reverse %}{% for y in years %}## {{ y }}

{% for p in posts %}{% assign py = p.date | date: "%Y" %}{% if py == y %}- {{ p.date | date: "%d %b %Y" }} · [{{ p.title }}]({{ p.url | relative_url }})
{% endif %}{% endfor %}
{% endfor %}
