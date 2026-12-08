/* LearnAI — article table of contents.
   Builds the sidebar TOC from the article's h2/h3 headings (generating
   slug ids where a heading has none), highlights the section currently
   being read (scrollspy), and on narrow screens moves the TOC into the
   article, directly below the abstract (i.e. just before the first h2),
   as a collapsible box. Loaded only on article pages. */
(function () {
  var body = document.querySelector(".article-body");
  var nav = document.getElementById("tocNav");
  var aside = document.getElementById("articleToc");
  var toggle = document.getElementById("tocToggle");
  var layout = document.querySelector(".article-layout");
  if (!body || !nav || !aside) return;

  var headings = body.querySelectorAll("h2, h3");
  if (!headings.length) {
    aside.style.display = "none";
    return;
  }

  function slugify(text, used) {
    var base = text.trim().toLowerCase()
      .replace(/[^\p{L}\p{N}]+/gu, "-")
      .replace(/^-+|-+$/g, "");
    if (!base) base = "section";
    var id = base, n = 2;
    while (used[id]) { id = base + "-" + n; n += 1; }
    used[id] = true;
    return id;
  }

  var used = {};
  headings.forEach(function (h) { if (h.id) used[h.id] = true; });

  var list = document.createElement("ul");
  headings.forEach(function (h) {
    if (!h.id) h.id = slugify(h.textContent, used);
    var li = document.createElement("li");
    li.className = h.tagName === "H3" ? "toc-h3" : "toc-h2";
    var a = document.createElement("a");
    a.href = "#" + h.id;
    a.textContent = h.textContent;
    li.appendChild(a);
    list.appendChild(li);
  });
  nav.appendChild(list);

  /* Mobile placement: below the abstract (= before the first h2),
     collapsible via the toggle button. Desktop: sidebar column. */
  var mq = window.matchMedia("(max-width: 900px)");
  var firstH2 = body.querySelector("h2");
  function relocate() {
    if (mq.matches) {
      if (firstH2 && aside.parentNode !== body) {
        body.insertBefore(aside, firstH2);
      }
      aside.classList.remove("open");
      if (toggle) toggle.setAttribute("aria-expanded", "false");
    } else {
      if (layout && aside.parentNode !== layout) {
        layout.appendChild(aside);
      }
      if (toggle) toggle.setAttribute("aria-expanded", "true");
    }
  }
  relocate();
  if (mq.addEventListener) mq.addEventListener("change", relocate);
  else if (mq.addListener) mq.addListener(relocate);

  if (toggle) {
    toggle.addEventListener("click", function () {
      var open = aside.classList.toggle("open");
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
    });
  }

  if ("IntersectionObserver" in window) {
    var current = null;
    var spy = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) {
          if (current) current.classList.remove("active");
          var link = nav.querySelector('a[href="#' + e.target.id + '"]');
          if (link) {
            link.classList.add("active");
            current = link;
          }
        }
      });
    }, { rootMargin: "-20% 0px -70% 0px" });
    headings.forEach(function (h) { spy.observe(h); });
  }
})();
