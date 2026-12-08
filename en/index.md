---
layout: default
title: LearnAI
---

## Welcome

**LearnAI** is a minimalist, content-first notebook on AI learning and hands-on experiments, made for careful note-taking.

We don't stop playing because we grow old; we grow old because we stop playing.

I am always thinking — thinking about the origin of humanity, the paradoxes of dimensions, and the fate of the Coulomb force. Yet I know all too well the sorrow of being a low-dimensional creature. In the eyes of higher-dimensional beings, I am nothing more than a drawn-out organism stretched across length, width, height, and time. If I spent my days thinking only about what to eat next, what to wear tomorrow, and when my work is due, I would live quite happily too. Yet I simply cannot stop thinking — not even in death.

## Writing

{% assign posts = site.pages | where: "article", true | sort: "date" | reverse %}{% for p in posts %}{% if p.dir == "/en/" %}- {{ p.date | date: "%d %b %Y" }} · [{{ p.title }}]({{ p.url | relative_url }}) · {% for t in p.tags %}#{{ t }} {% endfor %}
{% endif %}{% endfor %}
