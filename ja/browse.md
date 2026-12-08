---
layout: default
title: 記事一覧
description: "タグ・公開年・技術トピックの軸から LearnAI の AI 学習・実験記事を一覧できます。"
---

## 一覧

構造化された次元から記事を探せます。

{% assign posts = site.pages | where: "article", true | where: "dir", "/ja/" %}{% assign tagcount = posts | map: "tags" | join: "," | split: "," | uniq | size %}{% assign topiccount = posts | map: "topic" | uniq | size %}{% capture yrs %}{% for p in posts %}{% unless forloop.first %},{% endunless %}{{ p.date | date: "%Y" }}{% endfor %}{% endcapture %}{% assign yearcount = yrs | split: "," | uniq | size %}
- [タグ](tags.md) — {{ tagcount }} 件
- [年別](years.md) — {{ yearcount }} 件
- [トピック](topics.md) — {{ topiccount }} 件
