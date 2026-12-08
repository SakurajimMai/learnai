---
layout: default
title: Topics
---

## Topics

<p class="back-link"><a href="browse.html">← Back to Browse</a></p>

{% assign posts = site.pages | where: "article", true | where: "dir", "/en/" | sort: "date" | reverse %}{% assign alltopics = posts | map: "topic" | uniq | sort %}{% for t in alltopics %}### {{ t }}

{% for p in posts %}{% if p.topic == t %}- {{ p.date | date: "%Y-%m-%d" }} · [{{ p.title }}]({{ p.url | relative_url }})
{% endif %}{% endfor %}
{% endfor %}
