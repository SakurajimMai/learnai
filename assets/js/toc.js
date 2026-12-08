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

  var links = [];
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
    links.push(a);
  });
  nav.appendChild(list);

  /* --- Active link handling -------------------------------------------
     Setting .active smoothly centers the active link inside .toc-nav
     without exposing a separate scrollbar or scrolling .toc-toggle. */
  var mq = window.matchMedia("(max-width: 900px)");
  var reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  var current = null;
  function syncTocScroll(link, instant) {
    if (!link || mq.matches) return;
    var maxScroll = nav.scrollHeight - nav.clientHeight;
    if (maxScroll <= 0) {
      nav.scrollTop = 0;
      return;
    }
    var linkTop = 0;
    var el = link;
    while (el && el !== nav && nav.contains(el)) {
      linkTop += el.offsetTop;
      el = el.offsetParent;
    }
    var linkCenter = linkTop + link.offsetHeight / 2;
    var target = Math.max(0, Math.min(maxScroll, linkCenter - nav.clientHeight / 2));
    if (instant || reducedMotion.matches || !nav.scrollTo) {
      nav.scrollTop = target;
    } else {
      nav.scrollTo({ top: target, behavior: "smooth" });
    }
  }
  function setActive(link) {
    if (!link || link === current) return;
    if (current) current.classList.remove("active");
    link.classList.add("active");
    current = link;
    syncTocScroll(link, false);
  }

  /* --- Scrollspy --------------------------------------------------------
     Deterministic rule: the active heading is the LAST heading that has
     scrolled past the activation line (25% below the viewport top).
     When the page is scrolled to the very bottom, the last heading is
     forced active (its top may never cross the line). */
  var ticking = false;
  function updateSpy() {
    ticking = false;
    var line = window.innerHeight * 0.25;
    var activeHeading = headings[0];
    for (var i = 0; i < headings.length; i++) {
      if (headings[i].getBoundingClientRect().top <= line) {
        activeHeading = headings[i];
      } else {
        break;
      }
    }
    var doc = document.documentElement;
    if (window.innerHeight + window.scrollY >= doc.scrollHeight - 2) {
      activeHeading = headings[headings.length - 1];
    }
    setActive(nav.querySelector('a[href="#' + activeHeading.id + '"]'));
  }
  function onScroll() {
    if (!ticking) {
      ticking = true;
      window.requestAnimationFrame(updateSpy);
    }
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("resize", function () {
    syncTocScroll(current, true);
    onScroll();
  });

  /* Clicking a TOC link activates it immediately (no waiting for the
     scroll to settle), and on mobile collapses the box again so it does
     not cover the text the reader just jumped to. */
  nav.addEventListener("click", function (e) {
    var a = e.target.closest ? e.target.closest("a") : null;
    if (!a) return;
    setActive(a);
    if (mq.matches) {
      aside.classList.remove("open");
      if (toggle) toggle.setAttribute("aria-expanded", "false");
    }
  });

  /* Mobile placement: below the abstract (= before the first h2),
     collapsible via the toggle button. Desktop: sidebar column, where
     the toggle is a plain heading — disabled so it is not a dead,
     focusable control. */
  var firstH2 = body.querySelector("h2");
  function relocate() {
    if (mq.matches) {
      if (firstH2 && aside.parentNode !== body) {
        body.insertBefore(aside, firstH2);
      }
      aside.classList.remove("open");
      if (toggle) {
        toggle.disabled = false;
        toggle.setAttribute("aria-controls", "tocNav");
        toggle.setAttribute("aria-expanded", "false");
      }
    } else {
      if (layout && aside.parentNode !== layout) {
        layout.appendChild(aside);
      }
      if (toggle) {
        toggle.disabled = true;
        toggle.removeAttribute("aria-expanded");
        toggle.removeAttribute("aria-controls");
      }
      syncTocScroll(current, true);
    }
    onScroll();
  }
  relocate();
  if (mq.addEventListener) mq.addEventListener("change", relocate);
  else if (mq.addListener) mq.addListener(relocate);

  if (toggle) {
    toggle.addEventListener("click", function () {
      if (toggle.disabled) return;
      var open = aside.classList.toggle("open");
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
    });
  }

  updateSpy();
})();
