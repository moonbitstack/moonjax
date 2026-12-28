(function () {
  "use strict";
  var root = document.documentElement;
  var doc = document;
  var media = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  var manualTheme = false;

  /* Two states, system by default: every fresh load asks prefers-color-scheme. */
  function systemTheme() { return media && media.matches ? "dark" : "light"; }
  function applyTheme(theme) {
    root.dataset.theme = theme;
    var buttons = doc.querySelectorAll("[data-theme-toggle]");
    Array.prototype.forEach.call(buttons, function (button) {
      var next = theme === "dark" ? "Light" : "Dark";
      button.textContent = next;
      button.setAttribute("aria-label", "Switch to " + next.toLowerCase() + " theme");
      button.setAttribute("aria-pressed", theme === "dark" ? "true" : "false");
    });
  }
  applyTheme(systemTheme());

  /* Overlay page scrollbar: hides the native gutter so the header spans the
     full viewport, draws a slim thumb above the header, and lets it drag. */
  function initOverlayScrollbar() {
    var track = doc.createElement("div");
    track.className = "page-scroll";
    track.setAttribute("aria-hidden", "true");
    var thumb = doc.createElement("div");
    thumb.className = "page-scroll-thumb";
    track.appendChild(thumb);
    doc.body.appendChild(track);

    var dragging = false;
    var grab = 0;

    function metrics() {
      var vh = window.innerHeight;
      var sh = Math.max(doc.documentElement.scrollHeight, doc.body.scrollHeight);
      var max = Math.max(1, sh - vh);
      var h = Math.max(34, Math.min(vh, Math.round(vh * vh / Math.max(sh, 1))));
      var top = (window.scrollY / max) * (vh - h);
      return { vh: vh, max: max, h: h, top: Math.min(Math.max(0, top), Math.max(0, vh - h)) };
    }
    function paint() {
      var m = metrics();
      thumb.style.height = m.h + "px";
      thumb.style.transform = "translateY(" + m.top + "px)";
    }
    function scrollToPointer(clientY) {
      var m = metrics();
      var top = Math.min(Math.max(0, clientY - grab), Math.max(0, m.vh - m.h));
      var span = m.vh - m.h;
      window.scrollTo(0, span > 0 ? (top / span) * m.max : 0);
    }

    thumb.addEventListener("pointerdown", function (event) {
      event.preventDefault();
      dragging = true;
      var rect = thumb.getBoundingClientRect();
      grab = event.clientY - rect.top;
      thumb.classList.add("dragging");
      if (thumb.setPointerCapture) thumb.setPointerCapture(event.pointerId);
    });
    thumb.addEventListener("pointermove", function (event) {
      if (dragging) scrollToPointer(event.clientY);
    });
    function endDrag(event) {
      if (!dragging) return;
      dragging = false;
      thumb.classList.remove("dragging");
      if (thumb.releasePointerCapture && event.pointerId !== undefined) {
        try { thumb.releasePointerCapture(event.pointerId); } catch (err) { /* already released */ }
      }
    }
    thumb.addEventListener("pointerup", endDrag);
    thumb.addEventListener("pointercancel", endDrag);

    window.addEventListener("scroll", paint, { passive: true });
    window.addEventListener("resize", paint);
    if (window.ResizeObserver) {
      try { new ResizeObserver(paint).observe(doc.body); } catch (err) { /* older engine */ }
    }
    if (doc.fonts && doc.fonts.ready) doc.fonts.ready.then(paint);
    paint();
  }

  function ready(fn) {
    if (doc.readyState === "loading") doc.addEventListener("DOMContentLoaded", fn, { once: true });
    else fn();
  }


  /* Rare easter eggs: on about 2% of page loads the header mark and favicon
     switch to one of the two alt marks for that visit. Nothing else changes. */
  function initEasterEgg() {
    if (Math.random() >= 0.02) return;
    var eggs = ["assets/logo-egg-ink.svg", "assets/logo-egg-slab.svg"];
    var pick = eggs[Math.floor(Math.random() * eggs.length)];
    var mark = doc.querySelector(".brand-mark");
    if (!mark || !window.fetch) return;
    fetch(pick).then(function (response) {
      if (!response.ok) throw new Error("egg missing");
      return response.text();
    }).then(function (text) {
      var parsed = new DOMParser().parseFromString(text, "image/svg+xml");
      var source = parsed.documentElement;
      if (!source || source.nodeName.toLowerCase() !== "svg") return;
      var paths = Array.prototype.slice.call(source.querySelectorAll("path"));
      if (!paths.length) return;
      while (mark.firstChild) mark.removeChild(mark.firstChild);
      paths.forEach(function (node) {
        var imported = doc.importNode(node, true);
        imported.setAttribute("fill", "currentColor");
        imported.removeAttribute("style");
        mark.appendChild(imported);
      });
      mark.setAttribute("viewBox", source.getAttribute("viewBox") || "0 0 1024 1024");
      var icon = doc.querySelector('link[rel="icon"]');
      if (icon) icon.setAttribute("href", pick);
    }).catch(function () { /* keep the standard mark */ });
  }

  ready(function () {
    applyTheme(root.dataset.theme || systemTheme());
    initEasterEgg();
    Array.prototype.forEach.call(doc.querySelectorAll("[data-theme-toggle]"), function (button) {
      button.addEventListener("click", function () {
        manualTheme = true;
        applyTheme(root.dataset.theme === "dark" ? "light" : "dark");
      });
    });
    if (media) {
      var onMedia = function () { if (!manualTheme) applyTheme(systemTheme()); };
      if (media.addEventListener) media.addEventListener("change", onMedia);
      else if (media.addListener) media.addListener(onMedia);
    }

    function markTop() { root.classList.toggle("at-top", window.scrollY === 0); }
    window.addEventListener("scroll", markTop, { passive: true });
    markTop();

    initOverlayScrollbar();

    var sideLinks = Array.prototype.slice.call(doc.querySelectorAll(".toc a[href^='#'], .api-nav a[href^='#']"));
    if (sideLinks.length) {
      var targets = sideLinks.map(function (a) { return doc.getElementById(a.getAttribute("href").slice(1)); }).filter(Boolean);
      var onScroll = function () {
        var y = window.scrollY + 130;
        var activeId = targets.length ? targets[0].id : "";
        targets.forEach(function (t) { if (t.offsetTop <= y) activeId = t.id; });
        sideLinks.forEach(function (a) {
          a.classList.toggle("active", a.getAttribute("href") === "#" + activeId);
        });
      };
      window.addEventListener("scroll", onScroll, { passive: true });
      onScroll();
    }
  });

  /* No drag ghosts, no full-page selection, code-only Ctrl+A. */
  doc.addEventListener("dragstart", function (event) { event.preventDefault(); });
  doc.addEventListener("keydown", function (event) {
    if (!(event.ctrlKey || event.metaKey)) return;
    if (String(event.key).toLowerCase() !== "a") return;
    var target = event.target;
    if (target && target.closest && target.closest("input, textarea")) return;
    event.preventDefault();
    var selection = window.getSelection ? window.getSelection() : null;
    if (!selection || selection.rangeCount === 0) return;
    var node = selection.anchorNode;
    var element = node && (node.nodeType === 1 ? node : node.parentElement);
    var block = element && element.closest ? element.closest("pre") : null;
    if (block) {
      var range = doc.createRange();
      range.selectNodeContents(block);
      selection.removeAllRanges();
      selection.addRange(range);
    }
  });
})();
