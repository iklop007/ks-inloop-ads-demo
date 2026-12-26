// Tab 4：迁移学习 —— 源域预训练 → 目标域小样本学习曲线
import { get, post, toast, fmt } from "../api.js";
import { lineChart, COLORS } from "../charts.js";

let rootEl;

export async function mount(root) {
  rootEl = root;
  const r = await get("/api/transfer/results");
  root.innerHTML = `
    <div class="grid grid-2" style="margin-bottom:14px">
      <div class="card">
        <div class="card-title">源域（廉价信号）<span class="badge badge-src">种草互动</span></div>
        <div class="hero">
          平台有海量「点赞 / 收藏 / 种草」等廉价互动信号（${fmt(r.source.rows, 0)} 条），
          与广告点击共享同一特征空间（用户 × 广告），但互动更多由兴趣与质量驱动、对价格促销不敏感。
          在源任务上预训练得到 <b>AUC ${fmt(r.source.auc, 4)}</b> 的共享表征。
        </div>
      </div>
      <div class="card">
        <div class="card-title">目标域（稀缺信号）<span class="badge badge-err">广告点击</span></div>
        <div class="hero">
          广告点击是稀缺且昂贵的信号。新广告主 / 新品类冷启动时样本极少 ——
          这正是迁移学习的用武之地：把源域学到的用户与内容表征迁移到点击任务上。
        </div>
      </div>
    </div>
    <div class="card">
      <div class="card-title">小样本学习曲线：目标域样本量 vs 测试 AUC（均值 ± 区间）</div>
      <div class="chart-box" id="ch-curve" style="margin-bottom:6px"></div>
      <div class="card-note">
        三种策略：<b style="color:${COLORS[0]}">从零训练</b> · <b style="color:${COLORS[1]}">冻结共享层</b> · <b style="color:${COLORS[2]}">微调</b>。
        小样本（n≤2000）时迁移学习显著占优；样本充足后差距收窄。
      </div>
    </div>
    <div class="card" style="margin-top:14px">
      <div class="card-title">结论卡片</div>
      <div id="conclusion" class="hero"></div>
      <button class="btn btn-sm" id="btn-rerun" style="margin-top:10px">重新运行实验</button>
    </div>`;

  drawCurve(root, r);
  drawConclusion(root, r);

  root.querySelector("#btn-rerun").onclick = async () => {
    const btn = root.querySelector("#btn-rerun");
    btn.disabled = true; btn.textContent = "运行中…（约 10s）";
    try {
      const r2 = await post("/api/transfer/run", { seed: Math.floor(Math.random() * 1e6) });
      drawCurve(root, r2);
      drawConclusion(root, r2);
      toast("迁移学习实验已重跑");
    } catch (e) {
      toast(`重跑失败：${e.message}`);
    }
    btn.disabled = false; btn.textContent = "重新运行实验";
  };
}

function drawCurve(root, r) {
  const box = root.querySelector("#ch-curve");
  box.innerHTML = "";
  const canvas = box.appendChild(document.createElement("canvas"));
  const n = r.curve.length;
  const series = [
    { name: "从零训练", values: r.curve.map(c => c.scratch.mean) },
    { name: "冻结共享层", values: r.curve.map(c => c.frozen.mean) },
    { name: "微调", values: r.curve.map(c => c.finetune.mean) },
  ];
  lineChart(canvas, series, {
    xLabels: r.curve.map(c => c.n), xName: "n",
    height: 280, noLabels: true,
  });
  // 区间标注（±范围）
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.width / dpr, h = canvas.height / dpr;
  const ctx = canvas.getContext("2d");
  // 简单起见：在图上用半透明带
  const allVals = series.flatMap(s => s.values);
  const pad0 = (Math.max(...allVals) - Math.min(...allVals)) * 0.08;
  let yMin = Math.min(...allVals) - pad0, yMax = Math.max(...allVals) + pad0;
  const pl = 44, pr = 14, pt = 14, pb = 26;
  const X = i => pl + ((w - pl - pr) * (i + 0.5)) / n;
  const Y = v => pt + ((yMax - v) / (yMax - yMin)) * (h - pt - pb);
  series.forEach((s, si) => {
    const color = COLORS[si];
    r.curve.forEach((c, i) => {
      const key = si === 0 ? "scratch" : si === 1 ? "frozen" : "finetune";
      const { lo, hi } = c[key];
      ctx.fillStyle = color + "22";
      ctx.fillRect(X(i) - 5, Y(hi), 10, Y(lo) - Y(hi));
    });
  });
}

function drawConclusion(root, r) {
  const c = r.curve;
  const first = c[0], last = c[c.length - 1];
  const best = k => Math.max(first[k].mean, last[k].mean);
  const gainFirst = Math.max(first.frozen.mean, first.finetune.mean) - first.scratch.mean;
  const gainLast = Math.max(last.frozen.mean, last.finetune.mean) - last.scratch.mean;
  root.querySelector("#conclusion").innerHTML = `
    <b>小样本（n=${first.n}）</b>：迁移学习较从零训练 AUC 提升 <b style="color:var(--ks)">+${gainFirst.toFixed(4)}</b>；
    <b>大样本（n=${last.n}）</b>：差距收窄至 <b>+${gainLast.toFixed(4)}</b>。<br>
    结论：<b>冷启动场景（新广告主 / 新品类）应默认使用源域预训练 + 微调策略</b>，
    这是「用平台海量互动信号解决广告点击稀疏」的标准解法，也是内循环广告规模化冷启动的核心技术。</div>`;
}

export function refresh() { if (rootEl) mount(rootEl); }
