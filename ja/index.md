---
layout: default
title: LearnAI
---

## はじめに

**LearnAI** は、AI の学習と実験の記録のために作られた、ミニマルでコンテンツ第一のノートサイトです。

記事ごとにテーマは1つだけ——1つの概念、あるいは1回の実際の実験について、それが何か、どうやるか、パラメータ、結果、そして落とし穴まで書きます。[一覧](browse.md)からタグやテーマ別に辿るか、[紹介](about.md)をご覧ください。

## 記事

{% assign posts = site.pages | where: "article", true | sort: "date" | reverse %}{% for p in posts %}{% if p.dir == "/ja/" %}- {{ p.date | date: "%Y-%m-%d" }} · [{{ p.title }}]({{ p.url | relative_url }}) · {% for t in p.tags %}#{{ t }} {% endfor %}
{% endif %}{% endfor %}
[タグ・年別・テーマ別の一覧 →](browse.md)
