---
layout: default
title: 主题
---

## 主题

<p class="back-link"><a href="browse.html">← 返回浏览</a></p>

{% assign posts = site.pages | where: "article", true | where: "dir", "/zh-Hans/" | sort: "date" | reverse %}{% assign alltopics = posts | map: "topic" | uniq | sort %}{% for t in alltopics %}### {{ t }}

{% for p in posts %}{% if p.topic == t %}- {{ p.date | date: "%Y-%m-%d" }} · [{{ p.title }}]({{ p.url | relative_url }})
{% endif %}{% endfor %}
{% endfor %}
