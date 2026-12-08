---
layout: default
title: Browse
---

## Browse

Discover writing across structured dimensions.

{% assign posts = site.pages | where: "article", true | where: "dir", "/en/" %}{% assign tagcount = posts | map: "tags" | join: "," | split: "," | uniq | size %}{% assign topiccount = posts | map: "topic" | uniq | size %}{% capture yrs %}{% for p in posts %}{% unless forloop.first %},{% endunless %}{{ p.date | date: "%Y" }}{% endfor %}{% endcapture %}{% assign yearcount = yrs | split: "," | uniq | size %}
- [Tags](tags.md) — {{ tagcount }} {% if tagcount == 1 %}entry{% else %}entries{% endif %}
- [Years](years.md) — {{ yearcount }} {% if yearcount == 1 %}entry{% else %}entries{% endif %}
- [Topics](topics.md) — {{ topiccount }} {% if topiccount == 1 %}entry{% else %}entries{% endif %}
