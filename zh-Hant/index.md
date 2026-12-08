---
layout: default
title: LearnAI
---

## 歡迎

**LearnAI** 是一個極簡的、以內容為先的 AI 學習筆記站,為認真做記錄的人設計。

我們不是因為變老才停止遊戲，我們是因為停止遊戲才變老。

我總是在思考，總是思考著人類的起源，次元的悖論，庫侖力的去從。然而我深知作為一個低維度生物的悲哀。我在高維度生命眼中，不過是一條有著長度、寬度、高度、時間的冗長的生物。要是我每天思考著下一頓吃什麼，明天穿什麼，工作幾時交，我也會過得很愉快。可我就是停不住思考，死也停不下來。

## 文章

{% assign posts = site.pages | where: "article", true | sort: "date" | reverse %}{% for p in posts %}{% if p.dir == "/zh-Hant/" %}- {{ p.date | date: "%d %b %Y" }} · [{{ p.title }}]({{ p.url | relative_url }}) · {% for t in p.tags %}#{{ t }} {% endfor %}
{% endif %}{% endfor %}
