---
layout: default
title: LearnAI
---

## Welcome

**LearnAI** は、AI の学習と実験の記録のために作られた、ミニマルでコンテンツ第一のノートサイトです。

記事ごとにテーマは1つだけ ―― 1つの概念、あるいは1回の実際の実験について、それが何か、どうやるか、パラメータ、結果、そして落とし穴まで書きます。[Browse](browse.md) でタグから辿るか、[About](about.md) をご覧ください。

## Writing

{% assign posts = site.pages | where: "article", true | sort: "date" | reverse %}{% for p in posts %}{% if p.dir == "/ja/" %}- {{ p.date | date: "%d %b %Y" }} · [{{ p.title }}]({{ p.url | relative_url }}) · {% for t in p.tags %}#{{ t }} {% endfor %}
{% endif %}{% endfor %}
[全記事 →](index.html) · [Browse ディレクトリ →](browse.md)

[简体中文](../zh-Hans/) · [繁體中文](../zh-Hant/) · [English](../en/) · [日本語](../ja/)
