---
layout: default
title: 年份歸檔
description: "按發佈年份時間線歸檔 LearnAI 的全部繁體中文 AI 學習與訓練實驗文章。"
---

## Years

{% assign posts = site.pages | where: "article", true | where: "dir", "/zh-Hant/" | sort: "date" | reverse %}{% capture yrs %}{% for p in posts %}{% unless forloop.first %},{% endunless %}{{ p.date | date: "%Y" }}{% endfor %}{% endcapture %}{% assign years = yrs | split: "," | uniq | sort | reverse %}{% for y in years %}## {{ y }}

{% for p in posts %}{% assign py = p.date | date: "%Y" %}{% if py == y %}- {{ p.date | date: "%d %b %Y" }} · [{{ p.title }}]({{ p.url | relative_url }})
{% endif %}{% endfor %}
{% endfor %}
