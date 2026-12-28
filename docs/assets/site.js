(function () {
  "use strict";
  var root = document.documentElement;
  var doc = document;
  var media = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;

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

  function ready(fn) {
    if (doc.readyState === "loading") doc.addEventListener("DOMContentLoaded", fn, { once: true });
    else fn();
  }

  ready(function () {
    applyTheme(root.dataset.theme || systemTheme());
    Array.prototype.forEach.call(doc.querySelectorAll("[data-theme-toggle]"), function (button) {
      button.addEventListener("click", function () {
        applyTheme(root.dataset.theme === "dark" ? "light" : "dark");
      });
    });
    if (media) {
      var onMedia = function () { applyTheme(systemTheme()); };
      if (media.addEventListener) media.addEventListener("change", onMedia);
      else if (media.addListener) media.addListener(onMedia);
    }

    function markTop() { root.classList.toggle("at-top", window.scrollY === 0); }
    window.addEventListener("scroll", markTop, { passive: true });
    markTop();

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
