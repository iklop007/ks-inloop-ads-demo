// Tab 6：智能出价 RL —— Q-learning 出价策略
import { get, post, toast, fmt } from "../api.js";
import { heatmap, lineChart, hBarChart, COLORS } from "../charts.js";

let rootEl;

export async function mount(root) {
  rootEl = root;
  const r = await get("/api/rl/policy");
  root.innerHTML = `
    <div class="card" style="margin-bottom:14px">
      <div class="card-title">Q-learning 出价智能体
        ${r.passed_gate
          ? '<span class="badge badge-ok">✓ 门控通过：学习策略利润 ≥ 固定 1.0×</span>'
          : '<span class="badge badge-err">门控未通过</span>'}
      </div>
      <div class="hero">
        状态 =（曝光份额 × ROI，3×3 分桶），动作 = 出价倍率 ${r.actions.map(a => a + "×").join(" / ")}。
        奖励 = 期望利润（eCPM 口径：期望转化价值 − 二价支付），市场对手会观察我方出价做出反应。
        训练 ${r.config.episodes} 个回合（每回合 ${r.config.steps} 次竞价），α=${r.config.alpha}，γ=${r.config.gamma}，ε-greedy 衰减。
      </div>
    </div>
    <div class="grid grid-2">
      <div class="card">
        <div class="card-title">Q 表（9 状态 × 6 动作）</div>
        <div class="chart-box" id="ch-q"></div>
        <div class="card-note">行 = 状态（低/中/高曝光 × 低/中/高 ROI），列 = 出价倍率 0.5~1.6×；■ 标记贪婪动作。</div>
      </div>
      <div>
        <div class="card" style="margin-bottom:12px">
          <div class="card-title">训练过程（回合平均奖励 / ε）</div>
          <div class="chart-box" id="ch-reward"></div>
        </div>
        <div class="card">
          <div class="card-title">评估对比（300 回合配对评估，每回合利润）</div>
          <div class="chart-box" id="ch-eval"></div>
          <div class="card-note">配对评估：所有策略面对完全相同的竞价序列，共享噪声被抵消。</div>
        </div>
      </div>
    </div>
    <div class="card" style="margin-top:14px">
      <div class="card-title">重新训练智能体</div>
      <div class="row">
        <label class="muted">回合数</label>
        <input type="number" id="episodes" value="${r.config.episodes}" min="100" max="800" style="width:100px" />
        <label class="muted">目标 ROI</label>
        <input type="number" id="target-roi" value="${r.config.target_roi}" step="0.1" style="width:90px" />
        <button class="btn btn-primary" id="btn-rl-train">重新训练智能体</button>
        <span class="muted" id="rl-time"></span>
      </div>
    </div>`;

  heatmap(root.querySelector("#ch-q").appendChild(document.createElement("canvas")),
    r.q, { rowLabels: r.states, colLabels: r.actions.map(a => a + "×"), height: 320 });

  lineChart(root.querySelector("#ch-reward").appendChild(document.createElement("canvas")),
    [{ name: "回合平均奖励", values: r.curve.map(c => c.avg_reward) }],
    { xLabels: r.curve.map(c => c.episode), xName: "回合", height: 150 });

  const rows = [
    { label: "学习策略", value: r.eval.learned.profit, color: COLORS[0] },
    ...r.eval.fixed.map((f, i) => ({ label: `固定 ${f.mult}×`, value: f.profit, color: COLORS[i + 1] })),
  ];
  hBarChart(root.querySelector("#ch-eval").appendChild(document.createElement("canvas")),
    rows, { height: 170, fmt: v => v.toFixed(4) });

  root.querySelector("#btn-rl-train").onclick = async () => {
    const btn = root.querySelector("#btn-rl-train");
    btn.disabled = true; btn.textContent = "训练中…";
    const t0 = performance.now();
    try {
      const r2 = await post("/api/rl/train", {
        episodes: +root.querySelector("#episodes").value,
        target_roi: +root.querySelector("#target-roi").value,
        seed: Math.floor(Math.random() * 1e6),
      });
      root.querySelector("#rl-time").textContent = `耗时 ${((performance.now() - t0) / 1000).toFixed(1)}s`;
      await mount(root);
      toast(`训练完成：${r2.passed_gate ? "✓ 通过门控" : "未通过门控"}`);
    } catch (e) {
      toast(`训练失败：${e.message}`);
    }
    btn.disabled = false; btn.textContent = "重新训练智能体";
  };
}

export function refresh() { if (rootEl) mount(rootEl); }
