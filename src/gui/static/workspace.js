"use strict";

if (document.body.hasAttribute("data-preview")) {
  document.querySelectorAll("form[method=post] button").forEach(button => {
    button.disabled = true;
    button.title = "Read only preview";
  });
}

const active = document.querySelector("nav [aria-current]");
if (active && active.offsetLeft + active.offsetWidth > active.parentElement.clientWidth) {
  active.parentElement.scrollLeft = active.offsetLeft - 12;
}

function selectButton(button) {
  for (const other of button.parentElement.children) {
    other.setAttribute("aria-pressed", String(other === button));
  }
}

document.querySelectorAll("[data-show]").forEach(button => {
  button.onclick = () => {
    selectButton(button);
    const groups = document.querySelectorAll(".ranks tbody");
    for (const group of groups) {
      group.hidden = !group.dataset.groups.split(" ").includes(button.dataset.show);
    }
    document.querySelector("#no-matches").hidden = [...groups].some(g => !g.hidden);
  };
});

document.querySelectorAll(".ticker").forEach(button => {
  button.onclick = () => {
    const history = document.getElementById(button.getAttribute("aria-controls"));
    history.hidden = !history.hidden;
    button.setAttribute("aria-expanded", String(!history.hidden));
  };
});

// Plot actual observation dates. No synthetic points on non-trading days.
const chart = document.querySelector("#chart");
if (chart && document.querySelector("#ranges")) {
  const observations = JSON.parse(chart.dataset.nav).map(([day, value]) => ({
    day, value, time: Date.parse(day)
  }));
  const axis = new Intl.NumberFormat("en-US", {
    notation:"compact", maximumFractionDigits:3, style:"currency", currency:"USD"
  });
  const dateAxis = new Intl.DateTimeFormat("en-US", {
    month:"short", day:"numeric", timeZone:"UTC"
  });

  function render() {
    const days = Number(document.querySelector("#ranges [aria-pressed=true]").dataset.days);
    const end = observations.at(-1).time;
    const data = observations.filter(d => d.time > end - days * 86400000 && Number.isFinite(d.value));
    if (data.length < 2) {
      chart.onpointermove = chart.onpointerleave = chart.onkeydown = chart.onblur = null;
      chart.removeAttribute("tabindex");
      chart.removeAttribute("aria-label");
      chart.textContent = "Fewer than two valuations in this period.";
      return;
    }
    const width = chart.clientWidth;
    const start = data[0].time;
    const values = data.map(d => d.value);
    const low = Math.min(...values), high = Math.max(...values);
    // Keep even flat series legible at cent precision. Compact labels
    // can collapse several different valuations to the same "$1M".
    const pad = Math.max((high - low) * 0.12, 0.04);
    const levels = Array.from({length: 5}, (_, i) => high + pad - i / 4 * (high - low + 2 * pad));
    const compact = levels.map(axis.format);
    const labels = new Set(compact).size === levels.length ? compact :
      levels.map(value => value.toLocaleString("en-US", {style:"currency", currency:"USD"}));
    const gutter = Math.max(89, Math.max(...labels.map(label => label.length)) * 8 + 16);
    const x = time => 8 + (time - start) / (end - start) * (width - gutter);
    const y = value => 9 + (high + pad - value) / (high - low + pad * 2) * 149;
    const points = data.map(d => x(d.time) + "," + y(d.value)).join(" ");
    const last = data.at(-1);
    chart.innerHTML = `<svg role="img" aria-label="Net asset value from ${data[0].day} to ${last.day}">
      <defs><linearGradient id="fill" x2="0" y2="1">
        <stop stop-color="var(--accent)" stop-opacity=".23"/>
        <stop offset="1" stop-color="var(--accent)" stop-opacity=".01"/>
      </linearGradient></defs>
      <g id="axis"></g>
      <polygon points="${x(start)},158 ${points} ${x(last.time)},158" fill="url(#fill)"/>
      <polyline points="${points}" fill="none" stroke="var(--accent)" stroke-width="2.5" stroke-linejoin="round"/>
      <circle r="5" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/>
    </svg><output hidden></output>`;
    const grid = chart.querySelector("#axis");
    for (const [i, v] of levels.entries()) {
      grid.insertAdjacentHTML("beforeend", `<path d="M8 ${y(v)}H${x(end)}" stroke="var(--border-strong)" stroke-dasharray="4 4"/>
        <text x="${width-1}" y="${y(v)+4}" text-anchor="end">${labels[i]}</text>`);
    }
    const ticks = Math.max(1, Math.min(5, data.length - 1, Math.floor((width - gutter) / 70)));
    for (let i = 0; i <= ticks; i++) {
      const time = start + (end - start) * i / ticks;
      grid.insertAdjacentHTML("beforeend", `<text x="${x(time)}" y="183"
        text-anchor="${i ? 'middle' : 'start'}">${dateAxis.format(time)}</text>`);
    }
    const point = chart.querySelector("circle");
    const tip = chart.querySelector("output");
    let index = data.length - 1;
    function show(i, visible = true) {
      index = i;
      const d = data[i];
      point.setAttribute("cx", x(d.time));
      point.setAttribute("cy", y(d.value));
      tip.hidden = !visible;
      tip.textContent = d.day + " · " + d.value.toLocaleString("en-US", {style:"currency", currency:"USD"});
      tip.style.left = Math.max(0, Math.min(width-tip.offsetWidth, x(d.time)-80)) + "px";
    }
    show(index, false);
    chart.tabIndex = 0;
    chart.setAttribute("aria-label", "NAV history. Use arrow keys to inspect values.");
    chart.onkeydown = e => {
      if (!["ArrowLeft","ArrowRight"].includes(e.key)) return;
      e.preventDefault();
      show(Math.max(0, Math.min(data.length-1, index + (e.key === "ArrowLeft" ? -1 : 1))));
    };
    chart.onpointermove = e => {
      const offset = e.clientX - chart.getBoundingClientRect().left;
      const distance = i => Math.abs(x(data[i].time) - offset);
      show(data.reduce((best, _, i) => distance(i) < distance(best) ? i : best, 0));
    };
    chart.onpointerleave = chart.onblur = () => show(data.length-1, false);
  }
  document.querySelectorAll("[data-days]").forEach(button => {
    button.onclick = () => { selectButton(button); render(); };
  });
  new ResizeObserver(render).observe(chart);
}

document.querySelectorAll("[data-submit-on-change]").forEach(select => {
  select.addEventListener("change", () => select.form.requestSubmit());
});
