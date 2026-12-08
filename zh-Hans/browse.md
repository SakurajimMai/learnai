---
layout: default
title: 浏览
---

## 浏览

按结构化维度发现文章。

{% assign posts = site.pages | where: "article", true | where: "dir", "/zh-Hans/" %}{% assign tagcount = posts | map: "tags" | join: "," | split: "," | uniq | size %}{% assign topiccount = posts | map: "topic" | uniq | size %}{% capture yrs %}{% for p in posts %}{% unless forloop.first %},{% endunless %}{{ p.date | date: "%Y" }}{% endfor %}{% endcapture %}{% assign yearcount = yrs | split: "," | uniq | size %}
- [标签](tags.md) —— {{ tagcount }} 项
- [年份](years.md) —— {{ yearcount }} 项
- [主题](topics.md) —— {{ topiccount }} 项
