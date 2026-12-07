---
layout: default
title: LearnAI
---

## Welcome

**LearnAI** 是一個極簡的、以內容為先的 AI 學習筆記站,為認真做記錄的人設計。

在這裡只講一件事:一個概念,或一次真實實驗 —— 是什麼、怎麼做、參數、結果和踩過的坑。去 [Browse](browse.md) 按標籤逛逛,或讀讀 [About](about.md)。

## Writing

{% assign posts = site.pages | where: "article", true | sort: "date" | reverse %}{% for p in posts %}{% if p.dir == "/zh-Hant/" %}- {{ p.date | date: "%d %b %Y" }} · [{{ p.title }}]({{ p.url | relative_url }}) · {% for t in p.tags %}#{{ t }} {% endfor %}
{% endif %}{% endfor %}
[全部文章 →](index.html) · [Browse 目錄 →](browse.md)

[簡體中文](../zh-Hans/) · [繁體中文](../zh-Hant/) · [English](../en/) · [日本語](../ja/)
