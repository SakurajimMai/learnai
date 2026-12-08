---
layout: default
title: LearnAI
---

## Welcome

**LearnAI** is a minimalist, content-first notebook on AI learning and hands-on experiments, made for careful note-taking.

Each entry covers exactly one thing — a concept, or a real experiment: what it is, how to do it, the parameters, the results, and the pitfalls. Explore connections in [Browse](browse.md), or read more [about this site](about.md).

## Writing

{% assign posts = site.pages | where: "article", true | sort: "date" | reverse %}{% for p in posts %}{% if p.dir == "/en/" %}- {{ p.date | date: "%Y-%m-%d" }} · [{{ p.title }}]({{ p.url | relative_url }}) · {% for t in p.tags %}#{{ t }} {% endfor %}
{% endif %}{% endfor %}
[Browse directory →](browse.md)
