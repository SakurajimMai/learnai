---
layout: default
title: 瀏覽
---

## 瀏覽

按結構化維度發現文章。

{% assign posts = site.pages | where: "article", true | where: "dir", "/zh-Hant/" %}{% assign tagcount = posts | map: "tags" | join: "," | split: "," | uniq | size %}{% assign topiccount = posts | map: "topic" | uniq | size %}{% capture yrs %}{% for p in posts %}{% unless forloop.first %},{% endunless %}{{ p.date | date: "%Y" }}{% endfor %}{% endcapture %}{% assign yearcount = yrs | split: "," | uniq | size %}
- [標籤](tags.md) —— {{ tagcount }} 項
- [年份](years.md) —— {{ yearcount }} 項
- [主題](topics.md) —— {{ topiccount }} 項
