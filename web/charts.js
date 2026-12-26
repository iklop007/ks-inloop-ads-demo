// Canvas 手绘图表库：折线 / 柱状 / 热力 / 散点（支持悬停提示与图例）
// 设计规则：单 Y 轴；分类色固定顺序不循环；细标记；文本用墨色而非系列色。
export const COLORS = ["#FF5000", "#2563EB", "#10B981", "#7C3AED", "#F59E0B"];
export const INK = "#1F2329", INK2 = "#4E5969", INK3 = "#86909C", GRID = "#EDEDEF";

function setup(canvas, height = 260) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.parentElement.clientWidth || 640;
  canvas.width = w * dpr;
  canvas.height = height * dpr;
  canvas.style.height = height + "px";
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  return { ctx, w, h: height };
}

function pad(ctx, x, y, w, h, text, color = "rgba(31,35,41,.92)") {
  ctx.font = "12px sans-serif";
  const tw = ctx.measureText(text).width;
  const bx = Math.min(Math.max(x - tw / 2 - 8, 4), w - tw - 20);
  const by = y - 30;
  ctx.fillStyle = color;
  roundRect(ctx, bx, by, tw + 16, 22, 5);
  ctx.fillStyle = "#fff";
  ctx.textAlign = "left";
  ctx.fillText(text, bx + 8, by + 15);
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.fill();
}

function axes(ctx, w, h, pl, pr, pt, pb, yMin, yMax, xLabels, fmtY) {
  ctx.strokeStyle = GRID;
  ctx.fillStyle = INK3;
  ctx.font = "11px sans-serif";
  ctx.lineWidth = 1;
  const nTicks = 4;
  for (let i = 0; i <= nTicks; i++) {
    const y = pt + ((h - pt - pb) * i) / nTicks;
    ctx.beginPath(); ctx.moveTo(pl, y); ctx.lineTo(w - pr, y); ctx.stroke();
    const v = yMax - ((yMax - yMin) * i) / nTicks;
    ctx.textAlign = "right";
    ctx.fillText(fmtY(v), pl - 6, y + 4);
  }
  if (xLabels && xLabels.length) {
    ctx.textAlign = "center";
    const step = Math.max(1, Math.ceil(xLabels.length / 8));
    xLabels.forEach((lab, i) => {
      if (i % step) return;
      const x = pl + ((w - pl - pr) * (i + 0.5)) / xLabels.length;
      ctx.fillText(String(lab), x, h - pb + 14);
    });
  }
}

// ---------- 折线图 ----------
export function lineChart(canvas, series, opts = {}) {
  const { ctx, w, h } = setup(canvas, opts.height ?? 260);
  const pl = opts.yFmt === "pct" ? 52 : 44, pr = 14, pt = 14, pb = 26;
  let yMin = Infinity, yMax = -Infinity;
  series.forEach(s => s.values.forEach(v => {
    if (v == null) return;
    yMin = Math.min(yMin, v); yMax = Math.max(yMax, v);
  }));
  if (opts.min !== undefined) yMin = Math.min(yMin, opts.min);
  if (opts.max !== undefined) yMax = Math.max(yMax, opts.max);
  if (!isFinite(yMin)) { yMin = 0; yMax = 1; }
  if (yMin === yMax) { yMin -= 1; yMax += 1; }
  const pad = (yMax - yMin) * 0.08;
  yMin -= pad; yMax += pad;
  const fmtY = opts.yFmt === "pct"
    ? v => (v * 100).toFixed(0) + "%"
    : v => v >= 100 ? v.toFixed(0) : v.toFixed(2);
  const n = series[0].values.length;
  const X = i => pl + ((w - pl - pr) * (i + 0.5)) / n;
  const Y = v => pt + ((yMax - v) / (yMax - yMin)) * (h - pt - pb);

  axes(ctx, w, h, pl, pr, pt, pb, yMin, yMax, opts.xLabels, fmtY);

  series.forEach((s, si) => {
    const c = s.color || COLORS[si % COLORS.length];
    ctx.strokeStyle = c;
    ctx.lineWidth = 2;
    ctx.beginPath();
    let started = false;
    s.values.forEach((v, i) => {
      if (v == null) { started = false; return; }
      const x = X(i), y = Y(v);
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    });
    ctx.stroke();
    // 直接标注最后一个点（≤4 条时全部标注）
    if (series.length <= 4 && !opts.noLabels) {
      const last = s.values.map((v, i) => [v, i]).filter(([v]) => v != null).pop();
      if (last) {
        ctx.fillStyle = c;
        ctx.font = "bold 11px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(s.name, X(last[1]) + 6, Y(last[0]) - 6);
      }
    }
  });

  // 图例（≥2 条）
  if (series.length >= 2) {
    let lx = pl;
    ctx.font = "11px sans-serif";
    series.forEach((s, si) => {
      ctx.fillStyle = s.color || COLORS[si % COLORS.length];
      ctx.fillRect(lx, 4, 10, 10);
      ctx.fillStyle = INK2;
      ctx.textAlign = "left";
      const tw = ctx.measureText(s.name).width;
      ctx.fillText(s.name, lx + 14, 13);
      lx += tw + 30;
    });
  }

  // 悬停十字线
  const tip = tooltip(canvas);
  canvas.addEventListener("mousemove", ev => {
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const i = Math.round(((mx - pl) / (w - pl - pr)) * n - 0.5);
    if (i < 0 || i >= n) { tip.hide(); return; }
    const x = X(i);
    let html = opts.xName ? `${opts.xName} ${opts.xLabels?.[i] ?? i}\n` : "";
    series.forEach((s, si) => {
      const v = s.values[i];
      if (v == null) return;
      html += `${s.name}: ${fmtY(v)}\n`;
    });
    tip.show(x, 10, html);
    tip.cross(ctx, x, pt, h - pb, w, h);
    redraw();
  });
  canvas.addEventListener("mouseleave", () => { tip.hide(); redraw(); });
  return { redraw };

  function redraw() {
    // 重绘由外部再次调用 lineChart 完成；此处仅清理十字线即可
  }
}

function tooltip(canvas) {
  const el = document.createElement("div");
  el.className = "chart-tip";
  canvas.parentElement.appendChild(el);
  let crossX = null, x1 = 0, y1 = 0, x2 = 0, y2 = 0;
  return {
    show(x, y, html) {
      el.innerHTML = html.replace(/\n/g, "<br>");
      el.style.display = "block";
      const rect = canvas.parentElement.getBoundingClientRect();
      const cx = canvas.getBoundingClientRect();
      el.style.left = Math.min(x + 14, cx.width - 140) + "px";
      el.style.top = y + "px";
    },
    hide() { el.style.display = "none"; crossX = null; },
    cross(ctx, x, y1, y2, w, h) {
      crossX = x; this.y1 = y1; this.y2 = y2; this.w = w; this.h = h;
    },
    draw(ctx) {
      if (crossX == null) return;
      ctx.save();
      ctx.strokeStyle = "rgba(31,35,41,.35)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(crossX, this.y1); ctx.lineTo(crossX, this.y2); ctx.stroke();
      ctx.restore();
    },
  };
}

// ---------- 柱状图 ----------
export function barChart(canvas, cats, series, opts = {}) {
  const { ctx, w, h } = setup(canvas, opts.height ?? 260);
  const pl = opts.yFmt === "pct" ? 52 : 44, pr = 10, pt = 14, pb = 28;
  let yMax = -Infinity;
  series.forEach(s => s.values.forEach(v => { if (v != null) yMax = Math.max(yMax, v); }));
  yMax = isFinite(yMax) ? yMax * 1.12 : 1;
  const fmtY = opts.yFmt === "pct"
    ? v => (v * 100).toFixed(1) + "%"
    : v => v >= 100 ? v.toFixed(0) : v.toFixed(1);
  const n = cats.length;
  const groupW = (w - pl - pr) / n;
  const bw = Math.min(26, (groupW * 0.72) / series.length);
  const Y = v => pt + ((yMax - v) / yMax) * (h - pt - pb);

  axes(ctx, w, h, pl, pr, pt, pb, 0, yMax, cats, fmtY);

  ctx.textAlign = "center";
  cats.forEach((cat, i) => {
    series.forEach((s, si) => {
      const v = s.values[i];
      if (v == null) return;
      const x = pl + groupW * i + groupW / 2 + (si - (series.length - 1) / 2) * (bw + 2);
      const y = Y(v);
      ctx.fillStyle = s.color || COLORS[si % COLORS.length];
      roundRect(ctx, x - bw / 2, y, bw, h - pb - y, 3);
    });
  });

  if (series.length >= 2) {
    let lx = pl;
    ctx.font = "11px sans-serif";
    series.forEach((s, si) => {
      ctx.fillStyle = s.color || COLORS[si % COLORS.length];
      ctx.fillRect(lx, 4, 10, 10);
      ctx.fillStyle = INK2; ctx.textAlign = "left";
      const tw = ctx.measureText(s.name).width;
      ctx.fillText(s.name, lx + 14, 13);
      lx += tw + 28;
    });
  }

  // 悬停提示
  const tip = tooltip(canvas);
  canvas.addEventListener("mousemove", ev => {
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const i = Math.floor((mx - pl) / groupW);
    if (i < 0 || i >= n) { tip.hide(); return; }
    let html = `<b>${cats[i]}</b>\n`;
    series.forEach((s, si) => {
      const v = s.values[i];
      if (v != null) html += `${s.name}: ${fmtY(v)}\n`;
    });
    tip.show(mx, 8, html);
  });
  canvas.addEventListener("mouseleave", () => tip.hide());
}

// ---------- 水平条形（漏斗 / 对比） ----------
export function hBarChart(canvas, rows, opts = {}) {
  const { ctx, w, h } = setup(canvas, opts.height ?? rows.length * 34 + 24);
  const pl = 90, pr = 60, pt = 10, pb = 10;
  const yMax = Math.max(...rows.map(r => r.value)) * 1.1 || 1;
  const fmt = opts.fmt || (v => v.toLocaleString());
  ctx.font = "12px sans-serif";
  rows.forEach((r, i) => {
    const y = pt + i * ((h - pt - pb) / rows.length);
    const bh = Math.min(24, (h - pt - pb) / rows.length - 8);
    ctx.fillStyle = INK2; ctx.textAlign = "right";
    ctx.fillText(r.label, pl - 8, y + bh / 2 + 4);
    const bw = Math.max(2, (r.value / yMax) * (w - pl - pr));
    ctx.fillStyle = r.color || COLORS[0];
    roundRect(ctx, pl, y, bw, bh, 4);
    ctx.fillStyle = INK; ctx.textAlign = "left";
    ctx.fillText(fmt(r.value), pl + bw + 8, y + bh / 2 + 4);
  });
}

// ---------- 热力图 ----------
export function heatmap(canvas, rows, opts = {}) {
  const { ctx, w, h } = setup(canvas, opts.height ?? rows.length * 30 + 50);
  const pl = opts.rowLabels ? 96 : 24, pt = 30, pr = 10, pb = 10;
  const nCols = rows[0].length;
  const cellW = (w - pl - pr) / nCols;
  const cellH = (h - pt - pb) / rows.length;
  let vMax = -Infinity, vMin = Infinity;
  rows.forEach(r => r.forEach(v => { vMax = Math.max(vMax, v); vMin = Math.min(vMin, v); }));
  if (!isFinite(vMax)) return;
  ctx.font = "10px sans-serif";
  // 列标签
  opts.colLabels?.forEach((lab, j) => {
    ctx.fillStyle = INK3; ctx.textAlign = "center";
    ctx.fillText(String(lab), pl + cellW * (j + 0.5), 20);
  });
  rows.forEach((r, i) => {
    if (opts.rowLabels) {
      ctx.fillStyle = INK2; ctx.textAlign = "right";
      ctx.fillText(String(opts.rowLabels[i]), pl - 6, pt + cellH * (i + 0.5) + 4);
    }
    r.forEach((v, j) => {
      const t = vMax === vMin ? 0.5 : (v - vMin) / (vMax - vMin);
      ctx.fillStyle = `rgba(255,80,0,${0.08 + 0.72 * t})`;
      ctx.fillRect(pl + cellW * j + 1, pt + cellH * i + 1, cellW - 2, cellH - 2);
      ctx.fillStyle = t > 0.62 ? "#fff" : INK;
      ctx.textAlign = "center";
      ctx.fillText(v.toFixed(2), pl + cellW * (j + 0.5), pt + cellH * (i + 0.5) + 4);
    });
  });
}

// ---------- 散点图 ----------
export function scatter(canvas, points, opts = {}) {
  const { ctx, w, h } = setup(canvas, opts.height ?? 340);
  const pl = 34, pr = 16, pt = 16, pb = 26;
  const xs = points.map(p => p.x), ys = points.map(p => p.y);
  let xMin = Math.min(...xs) - 5, xMax = Math.max(...xs) + 5;
  let yMin = Math.min(...ys) - 5, yMax = Math.max(...ys) + 5;
  if (opts.xMin !== undefined) xMin = opts.xMin;
  if (opts.xMax !== undefined) xMax = opts.xMax;
  const X = x => pl + ((x - xMin) / (xMax - xMin)) * (w - pl - pr);
  const Y = y => pt + ((yMax - y) / (yMax - yMin)) * (h - pt - pb);
  axes(ctx, w, h, pl, pr, pt, pb, yMin, yMax, null, v => v.toFixed(0));
  points.forEach(p => {
    ctx.beginPath();
    ctx.arc(X(p.x), Y(p.y), p.r ?? 5, 0, Math.PI * 2);
    ctx.fillStyle = p.color || COLORS[0];
    ctx.globalAlpha = p.alpha ?? 0.85;
    ctx.fill();
    ctx.globalAlpha = 1;
  });
  // 图例
  if (opts.legend) {
    let lx = pl;
    ctx.font = "11px sans-serif";
    opts.legend.forEach(([name, color]) => {
      ctx.fillStyle = color; ctx.beginPath();
      ctx.arc(lx + 5, 9, 5, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = INK2; ctx.textAlign = "left";
      ctx.fillText(name, lx + 14, 13);
      lx += ctx.measureText(name).width + 32;
    });
  }
  // 命中检测
  const hit = (mx, my) => {
    for (const p of points) {
      const dx = mx - X(p.x), dy = my - Y(p.y);
      if (dx * dx + dy * dy <= 64) return p;
    }
    return null;
  };
  const tip = tooltip(canvas);
  canvas.addEventListener("mousemove", ev => {
    const rect = canvas.getBoundingClientRect();
    const p = hit(ev.clientX - rect.left, ev.clientY - rect.top);
    if (!p) { tip.hide(); return; }
    tip.show(ev.clientX - rect.left, ev.clientY - rect.top - 40,
      `<b>${p.label}</b>\n${p.detail || ""}`);
  });
  canvas.addEventListener("mouseleave", () => tip.hide());
  canvas.addEventListener("click", ev => {
    const rect = canvas.getBoundingClientRect();
    const p = hit(ev.clientX - rect.left, ev.clientY - rect.top);
    if (p && opts.onClick) opts.onClick(p);
  });
  return { X, Y };
}
