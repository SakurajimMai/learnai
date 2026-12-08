---
layout: default
title: 浏览目录
description: "按标签、年份与技术主题结构化浏览 LearnAI 的全部 AI 学习与实验文章。"
---

## 浏览

按结构化的维度发现文章。

{% assign posts = site.pages | where: "article", true | where: "dir", "/zh-Hans/" %}{% assign tagcount = posts | map: "tags" | join: "," | split: "," | uniq | size %}{% assign topiccount = posts | map: "topic" | uniq | size %}{% capture yrs %}{% for p in posts %}{% unless forloop.first %},{% endunless %}{{ p.date | date: "%Y" }}{% endfor %}{% endcapture %}{% assign yearcount = yrs | split: "," | uniq | size %}
- [标签](tags.md) — {{ tagcount }} 个
- [年份](years.md) — {{ yearcount }} 个
- [主题](topics.md) — {{ topiccount }} 个
