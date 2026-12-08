---
layout: default
title: LearnAI
---

## 欢迎

**LearnAI** 是一个极简的、以内容为先的 AI 学习笔记站,为认真做记录的人设计。

我们不是因为变老才停止游戏，我们是因为停止游戏才变老。

我总是在思考，总是思考着人类的起源，次元的悖论，库仑力的去从。然而我深知作为一个低维度生物的悲哀。我在高维度生命眼中，不过是一条有着长度、宽度、高度、时间的冗长的生物。要是我每天思考着下一顿吃什么，明天穿什么，工作几时交，我也会过得很愉快。可我就是停不住思考，死也停不下来。

## 文章

{% assign posts = site.pages | where: "article", true | sort: "date" | reverse %}{% for p in posts %}{% if p.dir == "/zh-Hans/" %}- {{ p.date | date: "%d %b %Y" }} · [{{ p.title }}]({{ p.url | relative_url }}) · {% for t in p.tags %}#{{ t }} {% endfor %}
{% endif %}{% endfor %}
