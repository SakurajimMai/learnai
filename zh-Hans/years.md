---
layout: default
title: Years
---

## Years

{% assign posts = site.pages | where: "article", true | where: "dir", "/zh-Hans/" | sort: "date" | reverse %}{% capture yrs %}{% for p in posts %}{% unless forloop.first %},{% endunless %}{{ p.date | date: "%Y" }}{% endfor %}{% endcapture %}{% assign years = yrs | split: "," | uniq | sort | reverse %}{% for y in years %}## {{ y }}

{% for p in posts %}{% assign py = p.date | date: "%Y" %}{% if py == y %}- {{ p.date | date: "%d %b %Y" }} · [{{ p.title }}]({{ p.url | relative_url }})
{% endif %}{% endfor %}
{% endfor %}
