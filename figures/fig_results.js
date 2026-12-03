// Draws one results figure into <svg id="fig">: (a) final retrain per search, (b) mean best so far.
// Used by the fig_results_*.html pages. Data: fig2_data.js (analysis/fig2_data.py).
// Colours as Fig. 1: blue = original LIMEN, orange = ours. Shapes repeat the version for grey print.
function drawFig(task, ymax, ticks, box = false, qq = false) {
  const D = window.FIG2[task];
  const C = { off: "#2E6DB4", on: "#D9822B", ink: "#1d1f23", ink2: "#4a4f57", muted: "#6b7079", grid: "#e4e6e9", axis: "#9aa0a8" };
  const NAME = { off: "Original", on: "Ours" };
  const svg = document.getElementById("fig");
  const NS = "http://www.w3.org/2000/svg";
  function el(tag, attrs) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) { if (k === "text") e.textContent = v; else e.setAttribute(k, v); }
    svg.appendChild(e); return e;
  }
  const txt = (x, y, s, o = {}) => el("text", Object.assign({ x, y, "font-size": 8.4, fill: C.ink, text: s }, o));
  function mark(arm, x, y, r = 3.4) {
    // original = circle, ours = diamond; a white ring separates overlapping marks
    if (arm === "off") return el("circle", { cx: x, cy: y, r, fill: C.off, stroke: "#fff", "stroke-width": 1 });
    const s = r * 1.3;
    return el("path", { d: `M${x},${y - s}L${x + s},${y}L${x},${y + s}L${x - s},${y}Z`, fill: C.on, stroke: "#fff",
                        "stroke-width": 1, "stroke-linejoin": "round" });
  }
  const T = 38, B = 158;
  const y = v => B - (B - T) * v / ymax;
  function axes(x0, x1) {
    for (const t of ticks) {
      el("line", { x1: x0, x2: x1, y1: y(t), y2: y(t), stroke: C.grid, "stroke-width": 0.6 });
      txt(x0 - 4, y(t) + 3, String(t), { "text-anchor": "end", "font-size": 7.6, fill: C.ink2 });
    }
    if (ymax >= 50)  // the 50% level used by the shape measures
      el("line", { x1: x0, x2: x1, y1: y(50), y2: y(50), stroke: C.muted, "stroke-width": 0.8, "stroke-dasharray": "3 2" });
    el("line", { x1: x0, x2: x0, y1: T, y2: B, stroke: C.axis, "stroke-width": 0.8 });
    el("line", { x1: x0, x2: x1, y1: B, y2: B, stroke: C.axis, "stroke-width": 0.8 });
  }

  // legend, shared by both panels (the box/QQ figure is all black and names the versions on its axes)
  if (!box) {
    mark("off", 62, 9, 3.2); txt(70, 12, "Original LIMEN");
    mark("on", 152, 9, 3.2); txt(160, 12, "Ours (with the diagnoses)");
  }
  el("text", { x: 9, y: (T + B) / 2, "font-size": 8, fill: C.ink2, "text-anchor": "middle",
               transform: `rotate(-90 9 ${(T + B) / 2})`, text: "Task success (%)" });

  // (a) one mark per search: final retrain of its best design (10 seeds); bar = mean
  const AX0 = 30, AX1 = 160;
  txt(2, 29, "(a)", { "font-weight": "bold" });
  txt(19, 29, "Final retrain, per search", { "font-size": 8, fill: C.ink2 });
  axes(AX0, AX1);
  for (const [arm, cx] of [["off", 66], ["on", 128]]) {
    const placed = [];
    for (const v of D[arm].searches.map(q => q.final).sort((a, b) => a - b)) {
      const yy = y(v);
      let dx = 0;
      for (const off of [0, 7, -7, 14, -14, 21, -21]) {
        if (placed.every(p => Math.hypot(p.x - (cx + off), p.y - yy) >= 7.4)) { dx = off; break; }
      }
      placed.push({ x: cx + dx, y: yy });
    }
    const m = D[arm].mean_final, ym = y(m);
    if (box) {
      // plain Tukey box plot in black: box = quartiles (linear interpolation), line = median, whiskers to the
      // furthest value within 1.5 IQR; every search is still drawn as a mark in its version's colour
      const v = D[arm].searches.map(q => q.final).sort((a, b) => a - b);
      const q = p => { const h = (v.length - 1) * p, i = Math.floor(h); return v[i] + (h - i) * ((v[i + 1] ?? v[i]) - v[i]); };
      const q1 = q(0.25), med = q(0.5), q3 = q(0.75), iqr = q3 - q1;
      const lo = Math.min(...v.filter(x => x >= q1 - 1.5 * iqr)), hi = Math.max(...v.filter(x => x <= q3 + 1.5 * iqr));
      const w = 17;
      el("line", { x1: cx, x2: cx, y1: y(hi), y2: y(q3), stroke: C.ink, "stroke-width": 1 });
      el("line", { x1: cx, x2: cx, y1: y(q1), y2: y(lo), stroke: C.ink, "stroke-width": 1 });
      for (const t of [lo, hi]) el("line", { x1: cx - 7, x2: cx + 7, y1: y(t), y2: y(t), stroke: C.ink, "stroke-width": 1 });
      el("rect", { x: cx - w, y: y(q3), width: 2 * w, height: y(q1) - y(q3), fill: "#fff", stroke: C.ink, "stroke-width": 1 });
      el("line", { x1: cx - w, x2: cx + w, y1: y(med), y2: y(med), stroke: C.ink, "stroke-width": 2 });
      // no per-search marks here (Fig. 2(a) shows every search); only the outliers, as open circles
      for (const o of v.filter(x => x < lo || x > hi))
        el("circle", { cx, cy: y(o), r: 2.4, fill: "#fff", stroke: C.ink, "stroke-width": 1 });
    } else {
      el("line", { x1: cx - 15, x2: cx + 15, y1: ym, y2: ym, stroke: C.ink, "stroke-width": 1.8, "stroke-linecap": "round" });
      for (const p of placed) mark(arm, p.x, p.y);
      txt(cx + 25, ym + 3, m.toFixed(1), { "font-size": 7.6, "font-weight": "bold", class: "halo" });
    }
    txt(cx, B + 12, NAME[arm], { "text-anchor": "middle", "font-size": 8.2 });
  }

  if (qq) {
    // (b) QQ of growth over the rounds: the mean best-so-far of the 10 searches at each of the 30 rounds,
    // original (x) against ours (y). Both curves only go up, so sorting each by value pairs round r with round r:
    // this is the QQ plot of the 30 round means, and each point is one round.
    const QM = 75, QX0 = 204, QX1 = 318;
    const qx = v => QX0 + (QX1 - QX0) * v / QM, qy = v => B - (B - T) * v / QM;
    txt(176, 29, "(b)", { "font-weight": "bold" });
    txt(193, 29, "Growth over the rounds, QQ", { "font-size": 8, fill: C.ink2 });
    for (const t of [0, 25, 50, 75]) {
      el("line", { x1: QX0, x2: QX1, y1: qy(t), y2: qy(t), stroke: C.grid, "stroke-width": 0.6 });
      el("line", { x1: qx(t), x2: qx(t), y1: T, y2: B, stroke: C.grid, "stroke-width": 0.6 });
      txt(QX0 - 4, qy(t) + 3, String(t), { "text-anchor": "end", "font-size": 7.6, fill: C.ink2 });
      txt(qx(t), B + 12, String(t), { "text-anchor": "middle", "font-size": 7.6, fill: C.ink2 });
    }
    el("line", { x1: QX0, x2: QX0, y1: T, y2: B, stroke: C.axis, "stroke-width": 0.8 });
    el("line", { x1: QX0, x2: QX1, y1: B, y2: B, stroke: C.axis, "stroke-width": 0.8 });
    el("line", { x1: qx(0), x2: qx(QM), y1: qy(0), y2: qy(QM), stroke: C.muted, "stroke-width": 0.8, "stroke-dasharray": "3 2" });
    txt(qx(3), qy(68), "ours ahead", { "font-size": 7.4, fill: C.muted });
    txt(qx(73), qy(6), "original ahead", { "font-size": 7.4, fill: C.muted, "text-anchor": "end" });
    const a = D.off.mean_best, b = D.on.mean_best;
    a.forEach((v, i) => el("circle", { cx: qx(v), cy: qy(b[i]), r: 2.4, fill: C.ink, stroke: "#fff", "stroke-width": 0.8 }));
    // a few rounds named, for orientation
    txt(qx(a[0]) + 5, qy(b[0]) - 3, "round 1", { "font-size": 7.2, fill: C.ink2, class: "halo" });
    txt(qx(a[4]) - 5, qy(b[4]) + 3, "5", { "font-size": 7.2, fill: C.ink2, "text-anchor": "end", class: "halo" });
    txt(qx(a[29]) + 5, qy(b[29]) + 3, "30", { "font-size": 7.2, fill: C.ink2, class: "halo" });
    txt((QX0 + QX1) / 2, B + 24, "Original (%)", { "text-anchor": "middle", "font-size": 8, fill: C.ink2 });
    el("text", { x: 182, y: (T + B) / 2, "font-size": 8, fill: C.ink2, "text-anchor": "middle",
                 transform: `rotate(-90 182 ${(T + B) / 2})`, text: "Ours (%)" });
    return;
  }

  // (b) best screening success found so far, mean over searches (the spread is in panel a)
  const BX0 = 198, BX1 = 310;
  const xb = r => BX0 + (BX1 - BX0) * (r - 0.5) / 30;
  txt(176, 29, "(b)", { "font-weight": "bold" });
  txt(193, 29, "Best so far, mean", { "font-size": 8, fill: C.ink2 });
  axes(BX0, BX1);
  for (const r of [1, 10, 20, 30]) {
    el("line", { x1: xb(r), x2: xb(r), y1: B, y2: B + 3, stroke: C.axis, "stroke-width": 0.8 });
    txt(xb(r), B + 12, String(r), { "text-anchor": "middle", "font-size": 7.6, fill: C.ink2 });
  }
  txt((BX0 + BX1) / 2, B + 24, "Round", { "text-anchor": "middle", "font-size": 8, fill: C.ink2 });
  const step = best => {
    let d = `M${xb(0.5)},${y(best[0])}`;
    for (let i = 0; i < 30; i++) d += `L${xb(i + 0.5)},${y(best[i])}L${xb(i + 1.5)},${y(best[i])}`;
    return d;
  };
  for (const arm of ["off", "on"]) {
    el("path", { d: step(D[arm].mean_best), fill: "none", stroke: "#fff", "stroke-width": 4, "stroke-linejoin": "round" });
    el("path", { d: step(D[arm].mean_best), fill: "none", stroke: C[arm], "stroke-width": 2, "stroke-linejoin": "round" });
  }
  // end values, nudged apart if close
  let ye = { off: y(D.off.mean_best[29]), on: y(D.on.mean_best[29]) };
  if (Math.abs(ye.off - ye.on) < 9) {
    const mid = (ye.off + ye.on) / 2, up = ye.on <= ye.off ? "on" : "off";
    ye[up] = mid - 4.5; ye[up === "on" ? "off" : "on"] = mid + 4.5;
  }
  for (const arm of ["off", "on"]) {
    const v = D[arm].mean_best[29];
    txt(BX1 + 4, ye[arm] + 3, ymax > 20 ? String(Math.round(v)) : v.toFixed(1), { "font-size": 7.6, "font-weight": "bold" });
  }
}
