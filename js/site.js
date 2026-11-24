"use strict";

// The page is fully readable without JavaScript; controls are progressive enhancements.
(() => {
  const header = document.querySelector(".site-header");
  const menuToggle = document.querySelector("[data-menu-toggle]");
  const nav = document.getElementById("site-nav");
  const navLinks = [...nav.querySelectorAll('a[href^="#"]')];

  const closeMenu = () => {
    nav.classList.remove("is-open");
    menuToggle.setAttribute("aria-expanded", "false");
    menuToggle.innerHTML = 'Menu <span aria-hidden="true">+</span>';
  };

  menuToggle.hidden = false;
  document.body.classList.add("nav-enhanced");
  menuToggle.addEventListener("click", () => {
    const open = menuToggle.getAttribute("aria-expanded") !== "true";
    menuToggle.setAttribute("aria-expanded", String(open));
    nav.classList.toggle("is-open", open);
    menuToggle.innerHTML = open
      ? 'Close <span aria-hidden="true">−</span>'
      : 'Menu <span aria-hidden="true">+</span>';
  });
  nav.querySelectorAll("a").forEach((link) => link.addEventListener("click", closeMenu));
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && menuToggle.getAttribute("aria-expanded") === "true") {
      closeMenu();
      menuToggle.focus();
    }
  });
  document.addEventListener("click", (event) => {
    if (!header.contains(event.target)) closeMenu();
  });
  window.matchMedia("(max-width: 760px)").addEventListener("change", closeMenu);

  const figureDialog = document.querySelector(".figure-dialog");
  if (typeof figureDialog.showModal === "function") {
    const enlargedImage = document.createElement("img");
    const enlargedCaption = document.getElementById("enlarged-caption");
    const originalImage = figureDialog.querySelector(".original-image");
    enlargedCaption.before(enlargedImage);
    document.querySelectorAll("[data-enlarge]").forEach((link) => {
      link.addEventListener("click", (event) => {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        enlargedImage.alt = link.querySelector("img").alt;
        originalImage.href = link.href;
        enlargedImage.src = link.href;
        enlargedCaption.textContent = link.closest("figure").querySelector("figcaption").textContent;
        figureDialog.showModal();
      });
    });
    figureDialog.addEventListener("click", (event) => {
      if (event.target === figureDialog) figureDialog.close();
    });
  }

  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver((entries) => {
      const visible = entries.filter((entry) => entry.isIntersecting);
      if (!visible.length) return;
      const section = visible[0].target;
      const id = section.dataset.navSection || section.id;
      navLinks.forEach((link) => {
        if (link.hash === `#${id}`) link.setAttribute("aria-current", "location");
        else link.removeAttribute("aria-current");
      });
    }, { rootMargin: "-15% 0px -65% 0px" });
    document.querySelectorAll("main section[id]").forEach((section) => observer.observe(section));
  }

  const panels = [...document.querySelectorAll("[data-dataset]")];
  const datasetSelect = document.getElementById("dataset-select");
  const metricButtons = [...document.querySelectorAll("[data-metric]")];
  const chart = document.querySelector("[data-score-chart]");
  const chartTitle = document.getElementById("chart-title");
  const bars = document.getElementById("score-bars");
  const summary = document.getElementById("chart-summary");
  const metricNames = { f1: "Macro-F1", auc: "AUROC", acc: "Binary accuracy" };
  let metric = "f1";

  function renderResults() {
    const active = panels.find((panel) => panel.dataset.dataset === datasetSelect.value);
    const rows = [...active.querySelectorAll("tbody tr")].map((row) => ({
      name: row.querySelector("th").textContent,
      kind: row.dataset.kind,
      value: Number.parseFloat(row.querySelector(`[data-score="${metric}"]`).dataset.mean),
      sd: Number.parseFloat(row.querySelector(`[data-score="${metric}"]`).dataset.sd),
    })).filter((row) => Number.isFinite(row.value)).sort((a, b) => b.value - a.value);

    panels.forEach((panel) => { panel.hidden = panel !== active; });
    metricButtons.forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.metric === metric)));
    chartTitle.textContent = `${active.dataset.label} · ${metricNames[metric]}`;
    bars.replaceChildren();
    rows.forEach((row) => {
      const line = document.createElement("div");
      line.className = `score-bar-row is-${row.kind}`;
      const name = document.createElement("span");
      name.className = "score-bar-label";
      name.textContent = row.name;
      const track = document.createElement("span");
      track.className = "score-bar-track";
      track.setAttribute("aria-hidden", "true");
      const fill = document.createElement("span");
      fill.className = "score-bar-fill";
      fill.style.width = `${row.value}%`;
      track.append(fill);
      if (Number.isFinite(row.sd)) {
        const whisker = document.createElement("span");
        whisker.className = "score-bar-whisker";
        const lower = Math.max(0, row.value - row.sd);
        whisker.style.left = `${lower}%`;
        whisker.style.width = `${Math.min(100, row.value + row.sd) - lower}%`;
        track.append(whisker);
      }
      const value = document.createElement("span");
      value.className = "score-bar-value";
      value.textContent = row.value.toFixed(2);
      if (Number.isFinite(row.sd)) {
        const spread = document.createElement("small");
        spread.textContent = `± ${row.sd.toFixed(2)} SD`;
        value.append(spread);
      }
      line.append(name, track, value);
      bars.append(line);
    });
    const gpsnet = rows.find((row) => row.kind === "gpsnet");
    const baseline = rows.find((row) => row.kind !== "gpsnet");
    const difference = gpsnet.value - baseline.value;
    const signed = `${difference >= 0 ? "+" : "−"}${Math.abs(difference).toFixed(2)}`;
    summary.textContent = `${active.dataset.label}: GPSNet ${metricNames[metric]} ${gpsnet.value.toFixed(2)} ± ${gpsnet.sd.toFixed(2)}. ${signed} points relative to ${baseline.name}, the highest-scoring comparator using RNA inputs only.`;
  }

  datasetSelect.addEventListener("change", renderResults);
  metricButtons.forEach((button) => button.addEventListener("click", () => {
    metric = button.dataset.metric;
    renderResults();
  }));
  renderResults();
  document.querySelector("[data-result-controls]").hidden = false;
  document.querySelector("[data-metric-controls]").hidden = false;
  chart.hidden = false;
})();
