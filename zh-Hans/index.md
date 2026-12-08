---
layout: default
title: LearnAI
---

## 简介

**LearnAI** 是一个极简的、以内容为先的 AI 学习笔记站，为认真做记录的人设计。

在这里只讲一件事：一个概念，或一次真实实验——是什么、怎么做、参数、结果和踩过的坑。可以去[浏览](browse.md)按维度查找，或了解[关于](about.md)。

## 文章

{% assign posts = site.pages | where: "article", true | sort: "date" | reverse %}{% for p in posts %}{% if p.dir == "/zh-Hans/" %}- {{ p.date | date: "%Y-%m-%d" }} · [{{ p.title }}]({{ p.url | relative_url }}) · {% for t in p.tags %}#{{ t }} {% endfor %}
{% endif %}{% endfor %}
[按标签 / 年份 / 主题浏览 →](browse.md)
