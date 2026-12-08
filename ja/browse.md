---
layout: default
title: 一覧
---

## 一覧

構造化された軸から記事を探せます。

{% assign posts = site.pages | where: "article", true | where: "dir", "/ja/" %}{% assign tagcount = posts | map: "tags" | join: "," | split: "," | uniq | size %}{% assign topiccount = posts | map: "topic" | uniq | size %}{% capture yrs %}{% for p in posts %}{% unless forloop.first %},{% endunless %}{{ p.date | date: "%Y" }}{% endfor %}{% endcapture %}{% assign yearcount = yrs | split: "," | uniq | size %}
- [タグ](tags.md) —— {{ tagcount }} 件
- [年別](years.md) —— {{ yearcount }} 件
- [テーマ](topics.md) —— {{ topiccount }} 件
