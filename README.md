# LearnAI

记录 AI 学习与实验的静态网站(GitHub Pages + Jekyll,全部用 Markdown 写)。版式采用 [Tiny](https://tiny.otherthings.in/) 的形式:极简、内容为先 —— 首页是 Welcome 简介 + 按日期排列的文章清单(日期 · 标题 · #标签),外加 Browse(按标签浏览)和 About 两页;布局与样式由仓库内的 `_layouts/default.html` 和 `assets/css/style.css` 提供,不使用 Jekyll 主题。

- 🌐 网站:https://sakurajimmai.github.io/learnai/

## 多语言

支持四种语言,根目录的 `index.html` 只做一件事:按浏览器语言自动跳转,没有匹配的语言时落到英语。

| 语言 | 目录 |
|---|---|
| 简体中文 | `zh-Hans/` |
| 繁體中文 | `zh-Hant/` |
| English(默认回退) | `en/` |
| 日本語 | `ja/` |

每个语言目录里:`index.md` 是该语言的首页(一条条列出文章),每篇文章是一个独立的 `.md` 文件,各语言版本文件名保持一致。

## 新增文章

1. 在每个语言目录里新建同名 `xxx.md`(带 Jekyll 头信息 layout / title),写好各语言版本
2. 在每个语言的 `index.md` 列表里各加一行链接
3. 推送到 main 分支,Pages 自动渲染上网
