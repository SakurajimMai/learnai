---
layout: default
title: LearnAI
---

## Welcome

**LearnAI** 是一个极简的、以内容为先的 AI 学习笔记站,为认真做记录的人设计。

在这里只讲一件事:一个概念,或一次真实实验 —— 是什么、怎么做、参数、结果和踩过的坑。去 [Browse](browse.md) 按标签逛逛,或读读 [About](about.md)。

## Writing

{% assign posts = site.pages | where: "article", true | sort: "date" | reverse %}{% for p in posts %}{% if p.dir == "/zh-Hans/" %}- {{ p.date | date: "%d %b %Y" }} · [{{ p.title }}]({{ p.url | relative_url }}) · {% for t in p.tags %}#{{ t }} {% endfor %}
{% endif %}{% endfor %}
[全部文章 →](index.html) · [Browse 目录 →](browse.md)

[简体中文](../zh-Hans/) · [繁體中文](../zh-Hant/) · [English](../en/) · [日本語](../ja/)
