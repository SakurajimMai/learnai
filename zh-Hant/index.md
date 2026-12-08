---
layout: default
title: LearnAI
---

## 簡介

**LearnAI** 是一個極簡的、以內容為先的 AI 學習筆記站，為認真做記錄的人設計。

在這裡只講一件事：一個概念，或一次真實實驗——是什麼、怎麼做、參數、結果和踩過的坑。可以去[瀏覽](browse.md)按維度查找，或閱讀[關於](about.md)。

## 文章

{% assign posts = site.pages | where: "article", true | sort: "date" | reverse %}{% for p in posts %}{% if p.dir == "/zh-Hant/" %}- {{ p.date | date: "%Y-%m-%d" }} · [{{ p.title }}]({{ p.url | relative_url }}) · {% for t in p.tags %}#{{ t }} {% endfor %}
{% endif %}{% endfor %}
[按標籤 / 年份 / 主題瀏覽 →](browse.md)
