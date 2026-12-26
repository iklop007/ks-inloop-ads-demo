// Tab 2：数据与洞察 —— 全景指标、趋势、漏斗、机会发现器
import { get, fmt, pct } from "../api.js";
import { lineChart, barChart, hBarChart, COLORS } from "../charts.js";

let data, opp, rootEl;

export async function mount(root, { switchTab } = {}) {
  rootEl = root;
  [data, opp] = await Promise.all([get("/api/analytics/overview"), get("/api/analytics/opportunities")]);
  root.innerHTML = `
    <div class="kpi-row" style="margin-bottom:14px">
      ${tile("曝光", fmt(data.kpis.impressions, 0))}
      ${tile("点击率", pct(data.kpis.ctr))}
      ${tile("转化率", pct(data.kpis.cvr))}
      ${tile("GMV", fmt(data.kpis.gmv, 0))}
      ${tile("ROI", fmt(data.kpis.roi, 1))}
      ${tile("eCPM", fmt(data.kpis.ecpm, 2) + "元")}
    </div>
    <div class="grid grid-2">
      <div class="card">
        <div class="card-title">7 日趋势</div>
        <div class="chart-box" id="ch-daily"></div>
        <div class="card-note">每日曝光与点击率（单一 Y 轴：CTR%）。</div>
      </div>
      <div class="card">
        <div class="card-title">24 小时曝光 × CTR</div>
        <div class="chart-box" id="ch-hour"></div>
      </div>
      <div class="card">
        <div class="card-title">分品类表现（CTR / CVR / eCPM）</div>
        <div class="chart-box" id="ch-cat"></div>
      </div>
      <div class="card">
        <div class="card-title">转化漏斗</div>
        <div class="chart-box" id="ch-funnel"></div>
        <div class="card-note">曝光 → 点击 → 下单，每级转化率标注在条上。</div>
      </div>
    </div>
    <h2 class="section" style="margin-top:18px">机会发现器 · 5 类自动分析</h2>
    <div class="muted" style="margin-bottom:10px">${opp.summary} —— 每条机会都附证据数字与一键行动入口</div>
    <div id="opp-list"></div>`;

  // 7 日趋势（CTR 线 + 曝光柱分开两张图：单 Y 轴原则）
  const dailyBox = root.querySelector("#ch-daily");
  dailyBox.innerHTML = "";
  lineChart(dailyBox.appendChild(document.createElement("canvas")), [
    { name: "CTR", values: data.daily.map(d => d.ctr) },
  ], { yFmt: "pct", xLabels: data.daily.map(d => "D" + d.day), height: 180 });

  barChart(root.querySelector("#ch-hour").appendChild(document.createElement("canvas")),
    data.by_hour.map(h => h.hour + "时"),
    [{ name: "曝光", values: data.by_hour.map(h => h.impressions) }],
    { height: 200 });

  barChart(root.querySelector("#ch-cat").appendChild(document.createElement("canvas")),
    data.by_category.map(c => c.category),
    [{ name: "CTR", values: data.by_category.map(c => c.ctr) },
     { name: "CVR", values: data.by_category.map(c => c.cvr) }],
    { yFmt: "pct", height: 220 });

  hBarChart(root.querySelector("#ch-funnel").appendChild(document.createElement("canvas")),
    data.funnel.map(f => ({
      label: f.stage,
      value: f.count,
      fmt: v => v.toLocaleString() + (f.rate != null ? `（${pct(f.rate, 1)}）` : ""),
    })),
    { height: 150 });

  renderOpps(root, switchTab);
}

function renderOpps(root, switchTab) {
  const list = root.querySelector("#opp-list");
  list.innerHTML = opp.findings.map(f => `
    <div class="card opp-card sev-${f.severity}">
      <div class="opp-head">
        <span class="badge badge-${f.severity === "高" ? "err" : f.severity === "中" ? "warn" : "ok"}">${f.severity}优</span>
        <span class="opp-title">${f.title}</span>
        <span class="muted">${f.segment}</span>
        <span style="margin-left:auto" class="badge badge-src">${f.kind}</span>
      </div>
      <div class="opp-evidence">证据：${f.evidence}</div>
      <div class="row">
        <span class="muted">建议：${f.recommendation}</span>
        <button class="btn btn-sm btn-primary" data-goto="${f.action.tab}">${f.action.label} →</button>
      </div>
    </div>`).join("");

  if (opp.reallocation?.moves?.length) {
    list.insertAdjacentHTML("beforeend", `
      <div class="card">
        <div class="card-title">预算再分配明细（低 ROI → 头部商家）</div>
        <table class="tbl">
          <tr><th>商家</th><th>当前 ROI</th><th>建议迁移预算</th></tr>
          ${opp.reallocation.moves.slice(0, 10).map(m =>
            `<tr><td>${m.merchant}</td><td>${fmt(m.from_roi, 1)}</td><td>${fmt(m.move_spend, 2)} 元</td></tr>`).join("")}
        </table>
        <div class="card-note">总迁移 ${fmt(opp.reallocation.total_moved, 2)} 元 · 预计 GMV 增量 +${fmt(opp.reallocation.est_gmv_lift, 1)}（边际收益折扣 0.85）</div>
      </div>`);
  }

  list.querySelectorAll("[data-goto]").forEach(btn => {
    btn.onclick = async () => {
      const m = await import("../app.js");
      m.switchTab({ id: { "生成式创意": "creative", "数据与洞察": "insights", "智能出价RL": "rl", "拍卖与博弈": "games" }[btn.dataset.goto], name: btn.dataset.goto });
    };
  });
}

export async function refresh() {
  if (rootEl) await mount(rootEl, {});
}

function tile(k, v) {
  return `<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div></div>`;
}
