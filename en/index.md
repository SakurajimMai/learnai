---
layout: default
title: LearnAI
---

## Welcome

**LearnAI** is a minimalist, content-first notebook on AI learning and hands-on experiments, made for careful note-taking.

Each entry covers exactly one thing — a concept, or a real experiment: what it is, how to do it, the parameters, the results, and the pitfalls. Explore connections in [Browse](browse.md), or read more [about this site](about.md).

## Writing

{% assign posts = site.pages | where: "article", true | sort: "date" | reverse %}{% for p in posts %}{% if p.dir == "/en/" %}- {{ p.date | date: "%d %b %Y" }} · [{{ p.title }}]({{ p.url | relative_url }}) · {% for t in p.tags %}#{{ t }} {% endfor %}
{% endif %}{% endfor %}
[All posts →](index.html) · [Browse directory →](browse.md)

[简体中文](../zh-Hans/) · [繁體中文](../zh-Hant/) · [English](../en/) · [日本語](../ja/)
