---
layout: default
title: Browse
---

## Browse

按结构化的维度发现文章。

{% assign posts = site.pages | where: "article", true | where: "dir", "/zh-Hans/" %}{% assign tagcount = posts | map: "tags" | join: "," | split: "," | uniq | size %}{% assign topiccount = posts | map: "topic" | uniq | size %}{% capture yrs %}{% for p in posts %}{% unless forloop.first %},{% endunless %}{{ p.date | date: "%Y" }}{% endfor %}{% endcapture %}{% assign yearcount = yrs | split: "," | uniq | size %}
- [Tags](tags.md) — {{ tagcount }} entries
- [Years](years.md) — {{ yearcount }} entries
- [Topics](topics.md) — {{ topiccount }} entries
