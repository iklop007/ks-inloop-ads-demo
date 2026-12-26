// Tab 1：业务总览 —— 构建进度、KPI、数据流、JD 技术映射
import { get, fmt } from "../api.js";

const TAB_IDS = { "数据与洞察": "insights", "信息流与精排": "feed", "迁移学习": "transfer",
                  "图谱学习": "graph", "智能出价RL": "rl", "拍卖与博弈": "games", "生成式创意": "creative" };

const JD_MAP = [
  ["机器学习（精排 ESMM）", "多任务 pCTR/pCVR 精排模型（无偏置 ReLU 结构 + 精确归因），AUC/校准/消融全评估", "信息流与精排"],
  ["迁移学习", "种草互动（廉价信号）预训练 → 广告 CTR（稀缺信号）迁移，小样本学习曲线：冻结/微调 vs 从零", "迁移学习"],
  ["图学习", "LightGCN 用户-广告二部图嵌入（BPR 训练），接入精排特征 + 链接预测 + 相似检索", "图谱学习"],
  ["强化学习", "Q-learning 出价智能体：状态(曝光份额,ROI)×动作(出价倍率)，期望利润口径，对标固定出价", "智能出价RL"],
  ["LLM", "直播带货语料训练的 n-gram 生成引擎（+模板分支+远程大模型插槽），合规/新颖度/预估CTR 打分", "生成式创意"],
  ["Diffusion", "迷你 DDPM（x0 参数化，余弦调度）从纯噪声生成品类配色创意背景，可看去噪过程", "生成式创意"],
  ["多模态", "文本/图像/表格单塔 vs 早期拼接 vs 晚期融合的受控对照实验，量化融合增益", "生成式创意"],
  ["博弈论", "GSP 拍卖纳什均衡 vs VCG 对比（流量侧）+ 平台/用户/广告主三方生态博弈（加载率治理）", "拍卖与博弈"],
  ["数据分析（机会发现）", "5 类机会发现器：低CTR高出价、高CVR低曝光、时段缺口、场景缺口、ROI预算再分配", "数据与洞察"],
];

export async function mount(root) {
  const [status, overview] = await Promise.all([get("/api/status"), get("/api/analytics/overview")]);
  const k = overview.kpis;
  root.innerHTML = `
    <div class="grid" style="margin-bottom:14px">
      <div class="card">
        <div class="card-title">模型构建流水线 <span class="muted">${status.build_ms ? "总耗时 " + (status.build_ms / 1000).toFixed(1) + "s" : ""}</span></div>
        <div id="steps">${status.steps.map((s, i) => `
          <div class="row" style="justify-content:space-between;padding:4px 0;border-bottom:1px dashed #F2F3F5">
            <span>${i + 1}. ${s.name}</span>
            <span class="muted">${s.status === "ok" ? "✓ " + s.ms + "ms" : s.status === "running" ? "运行中…" : "✗ " + (s.error || "")}</span>
          </div>`).join("")}
        </div>
      </div>
      <div class="card">
        <div class="card-title">数据流：从数据到反馈的闭环</div>
        <div class="flow" style="margin:6px 0 12px">
          <div class="flow-node">合成数据</div><span class="flow-arrow">→</span>
          <div class="flow-node">特征工程</div><span class="flow-arrow">→</span>
          <div class="flow-node">召回</div><span class="flow-arrow">→</span>
          <div class="flow-node">精排 ESMM</div><span class="flow-arrow">→</span>
          <div class="flow-node">GSP 拍卖</div><span class="flow-arrow">→</span>
          <div class="flow-node">用户反馈</div>
        </div>
        <div class="card-note">信息流里的每一次点击都会触发一次真实的在线 SGD 更新（点击广告正样本、其余负样本），pCTR 与排序即时变化 —— 这就是精排模型「持续迭代」的最小闭环。</div>
        <div class="kpi-row" style="margin-top:12px;grid-template-columns:repeat(3,1fr)">
          ${kpi("用户", fmt(overview.kpis.impressions) + " 曝光")}
          ${kpi("广告", "240 个 · 8 品类")}
          ${kpi("日志", "6 万曝光 + 1.5 万种草信号")}
        </div>
      </div>
    </div>
    <div class="kpi-row" style="margin-bottom:14px">
      ${kpi("CTR", (k.ctr * 100).toFixed(2) + "%", "点击率")}
      ${kpi("CVR", (k.cvr * 100).toFixed(2) + "%", "点击→转化")}
      ${kpi("GMV", fmt(k.gmv, 0), "总成交额（合成口径）")}
      ${kpi("ROI", fmt(k.roi, 1), "GMV / 花费")}
      ${kpi("eCPM", fmt(k.ecpm, 2) + " 元", "千次曝光收益")}
      ${kpi("转化数", fmt(k.conversions, 0), "下单")}
    </div>
    <div class="card">
      <div class="card-title">JD 要求 → 技术实现 → 演示位置</div>
      <table class="tbl">
        <tr><th>JD 技术关键词</th><th>本 Demo 的实现（真实可跑）</th><th>体验入口</th></tr>
        ${JD_MAP.map(([t, d, tab]) => `
          <tr>
            <td><b>${t}</b></td>
            <td class="muted">${d}</td>
            <td><button class="btn btn-sm" data-tab="${tab}">去看看 →</button></td>
          </tr>`).join("")}
      </table>
      <div class="card-note">所有算法均为手工实现的真实训练（numpy 反向传播 / BPR / Q-learning / DDPM），非占位演示；数据为合成数据，模型在合成信号上训练并给出真实评估指标。</div>
    </div>`;

  root.querySelectorAll("[data-tab]").forEach(btn => {
    btn.onclick = async () => {
      const m = await import("../app.js");
      m.switchTab({ id: TAB_IDS[btn.dataset.tab], name: btn.dataset.tab });
    };
  });
}

function kpi(k, v, d) {
  return `<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div><div class="d">${d || ""}</div></div>`;
}
