// Tab 7：拍卖与博弈 —— GSP 纳什均衡 + 生态博弈
import { post, toast, fmt } from "../api.js";
import { lineChart, hBarChart, COLORS } from "../charts.js";

let rootEl, bidders = [
  { name: "广告主A", value: 30, bid: 35 },
  { name: "广告主B", value: 28, bid: 29 },
  { name: "广告主C", value: 25, bid: 26 },
  { name: "广告主D", value: 22, bid: 20 },
  { name: "广告主E", value: 20, bid: 25 },
  { name: "广告主F", value: 15, bid: 10 },
];

export async function mount(root) {
  rootEl = root;
  root.innerHTML = `
    <div class="grid grid-2">
      <div class="card">
        <div class="card-title">GSP 拍卖：任意出价 → 最佳响应迭代求纳什均衡 → VCG 基准</div>
        <table class="tbl" id="bidder-table">
          <tr><th>竞价者</th><th>价值 v（真实收益）</th><th>出价 b（可编辑）</th></tr>
          ${bidders.map((b, i) => `
            <tr>
              <td>${b.name}</td>
              <td><input type="number" data-i="${i}" data-f="value" value="${b.value}" style="width:80px" /></td>
              <td><input type="number" data-i="${i}" data-f="bid" value="${b.bid}" style="width:80px" /></td>
            </tr>`).join("")}
        </table>
        <div class="row" style="margin-top:10px">
          <button class="btn btn-primary" id="btn-solve">求解均衡</button>
          <label class="muted">保留价</label>
          <input type="number" id="reserve" value="3" style="width:70px" />
        </div>
        <div id="gsp-result" style="margin-top:12px"></div>
      </div>
      <div class="card">
        <div class="card-title">平台 / 用户 / 广告主 三方生态博弈</div>
        <div class="hero">
          广告加载率 f 越高，平台短期收益越大，但伤害用户留存、也压缩广告主剩余。
          扫描 f ∈ [0, 0.6]，三种最优：<b style="color:${COLORS[0]}">平台近视最优</b>、
          <b style="color:${COLORS[1]}">用户留存最优</b>、<b style="color:${COLORS[2]}">社会总福利最优</b>。
        </div>
        <div class="row" style="margin:10px 0">
          <label class="muted">广告加载率 f = <b id="f-val">0.30</b></label>
          <input type="range" class="slider" id="f-slider" min="0" max="0.6" step="0.005" value="0.3" />
        </div>
        <div class="chart-box" id="ch-eco"></div>
        <div id="eco-readout" class="card-note" style="margin-top:8px"></div>
      </div>
    </div>`;

  root.querySelector("#btn-solve").onclick = async () => {
    root.querySelectorAll("#bidder-table input").forEach(inp => {
      bidders[+inp.dataset.i][inp.dataset.f] = +inp.value;
    });
    try {
      const r = await post("/api/games/gsp", {
        bidders, reserve: +root.querySelector("#reserve").value,
      });
      renderGSP(root, r);
    } catch (e) {
      toast(`求解失败：${e.message}`);
    }
  };
  root.querySelector("#btn-solve").click();

  // 生态博弈
  const eco = await post("/api/games/ecosystem", {});
  const canvas = root.querySelector("#ch-eco").appendChild(document.createElement("canvas"));
  const pts = eco.points;
  const series = [
    { name: "平台收益 R(f)", values: pts.map(p => p.platform_rev) },
    { name: "用户效用 U(f)", values: pts.map(p => p.user_utility) },
    { name: "广告主剩余 S(f)", values: pts.map(p => p.advertiser_surplus) },
    { name: "总福利 W(f)", values: pts.map(p => p.welfare) },
  ];
  lineChart(canvas, series, {
    xLabels: pts.map((_, i) => (i % 20 === 0 ? pts[i].f.toFixed(2) : "")),
    xName: "f", height: 300, noLabels: true,
  });
  // 标注三个最优点
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.width / dpr, h = canvas.height / dpr;
  const ctx = canvas.getContext("2d");
  const o = eco.optima;
  const marks = [
    [o.f_myopic, COLORS[0], "近视最优"],
    [o.f_retention, COLORS[1], "留存最优"],
    [o.f_social, COLORS[2], "社会最优"],
  ];
  const pl = 52, pr = 14, pt = 14, pb = 26;
  const allVals = series.flatMap(s => s.values);
  const yMin = 0, yMax = Math.max(...allVals) * 1.08;
  const X = f => pl + (f / 0.6) * (w - pl - pr);
  marks.forEach(([f, color, name], i) => {
    ctx.strokeStyle = color;
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(X(f), pt); ctx.lineTo(X(f), h - pb); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = color;
    ctx.font = "bold 11px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(`${name} f=${f.toFixed(3)}`, X(f), pt + 12 + i * 14);
  });

  function updateReadout() {
    const f = +root.querySelector("#f-slider").value;
    root.querySelector("#f-val").textContent = f.toFixed(3);
    const p = pts[Math.round(f / 0.005)];
    root.querySelector("#eco-readout").innerHTML = `
      f=${p.f.toFixed(3)}：平台收益 <b>${p.platform_rev.toFixed(3)}</b> · 用户效用 <b>${p.user_utility.toFixed(3)}</b>
      · 广告主剩余 <b>${p.advertiser_surplus.toFixed(3)}</b> · 总福利 <b>${p.welfare.toFixed(3)}</b>
      <br>三个最优分歧：f<sub>近视</sub>=${o.f_myopic}，f<sub>社会</sub>=${o.f_social}，f<sub>留存</sub>=${o.f_retention}
      —— 平台短期收益与长期生态存在结构性冲突，这正是广告流量治理的博弈论解释。`;
  }
  root.querySelector("#f-slider").oninput = updateReadout;
  updateReadout();
}

function renderGSP(root, r) {
  const el = root.querySelector("#gsp-result");
  const slotName = pos => ["第1坑（CTR 1.0）", "第2坑（CTR 0.75）", "第3坑（CTR 0.5）"][pos] || pos;
  const allocTable = (name, x) => `
    <table class="tbl">
      <tr><th>${name}</th><th>坑位</th><th>每次点击支付</th></tr>
      ${x.allocation.map(a => `<tr><td>${bidders[a.bidder].name}</td><td>${slotName(a.slot)}</td><td>${fmt(a.payment, 2)}</td></tr>`).join("")}
      <tr><td colspan="3" class="muted">平台收益 ${fmt(x.revenue, 2)} · 社会福利 ${fmt(x.welfare, 2)}</td></tr>
    </table>`;
  const cmp = root.querySelector("#gsp-result");
  const canvas = document.createElement("canvas");
  cmp.innerHTML = `
    <div class="row" style="margin-bottom:8px">
      ${r.nash.verified
        ? '<span class="badge badge-ok">✓ 纳什均衡已验证（无竞价者可单方改进）</span>'
        : '<span class="badge badge-err">未收敛到均衡</span>'}
      <span class="muted">最佳响应迭代 ${r.nash.rounds} 轮</span>
      <span class="muted">GSP-NE 与 VCG 收益差距 ${(r.rev_gap_pct * 100).toFixed(1)}%</span>
    </div>
    <div class="grid grid-3">
      <div>${allocTable("任意出价", r.arbitrary)}</div>
      <div>${allocTable("GSP 纳什均衡", r.nash)}</div>
      <div>${allocTable("VCG 基准", r.vcg)}</div>
    </div>
    <h3 class="sub">三种机制的收益 / 福利对比</h3>
    <div class="chart-box"></div>
    <div class="card-note">
      均衡出价：${r.nash.bids.map((b, i) => `${bidders[i].name}=${b}`).join("，")}<br>
      VCG 中「说真话」是占优策略；GSP 均衡收益高于 VCG（位置拍卖的经典结论），社会福利基本一致。
    </div>`;
  const box = cmp.querySelector(".chart-box");
  hBarChart(box.appendChild(canvas), [
    ...r.comparison.map((c, i) => ({ label: c.mechanism, value: c.revenue, color: COLORS[i] })),
  ], { height: 130, fmt: v => v.toFixed(1) });
}

export function refresh() { if (rootEl) mount(rootEl); }
