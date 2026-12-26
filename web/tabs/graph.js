// Tab 5：图谱学习 —— 二部图嵌入、可视化、相似检索、消融
import { get, fmt } from "../api.js";
import { scatter, lineChart, COLORS } from "../charts.js";

let rootEl, nodes, edges;

const GROUP_COLORS = {
  "颜值悦己": "#FF6B9D", "家庭生活": "#F59E0B", "科技数码": "#2563EB", "兴趣收藏": "#7C3AED",
  "美妆个护": "#FF6B9D", "食品饮料": "#F59E0B", "服饰鞋包": "#FF8A5C", "家居日用": "#10B981",
  "数码家电": "#2563EB", "母婴玩具": "#F5C542", "运动户外": "#0FB5AE", "珠宝文玩": "#7C3AED",
};

export async function mount(root) {
  rootEl = root;
  const r = await get("/api/graph/overview");
  nodes = r.viz.nodes;
  edges = r.viz.edges;
  root.innerHTML = `
    <div class="grid grid-3" style="margin-bottom:14px">
      <div class="kpi"><div class="k">节点数</div><div class="v">${r.stats.n_users + r.stats.n_ads}</div><div class="d">${r.stats.n_users} 用户 + ${r.stats.n_ads} 广告</div></div>
      <div class="kpi"><div class="k">训练交互边</div><div class="v">${fmt(r.stats.n_train_pairs, 0)}</div><div class="d">点击 ${fmt(r.stats.n_clicks, 0)} 次</div></div>
      <div class="kpi"><div class="k">链接预测 AUC</div><div class="v">${fmt(r.stats.link_pred.auc, 4)}</div><div class="d">正样本 ${fmt(r.stats.link_pred.pos_mean, 3)} vs 负 ${fmt(r.stats.link_pred.neg_mean, 3)}</div></div>
    </div>
    <div class="grid" style="grid-template-columns: 1.4fr 1fr">
      <div class="card">
        <div class="card-title">用户-广告二部图（LightGCN 嵌入 PCA 投影）
          <label class="muted"><input type="checkbox" id="toggle-edges" checked /> 显示边</label>
        </div>
        <div class="chart-box" id="ch-graph"></div>
        <div class="card-note">点击节点查看相似用户 / 相似广告（图嵌入余弦相似）。圆点 = 用户（按兴趣着色），三角 = 广告（按品类着色）。</div>
      </div>
      <div>
        <div class="card" style="margin-bottom:12px">
          <div class="card-title">BPR 训练损失</div>
          <div class="chart-box" id="ch-gloss"></div>
        </div>
        <div class="card" style="margin-bottom:12px">
          <div class="card-title">图特征消融：接入精排后的 AUC 增益</div>
          <div class="hero">
            精排模型 <b>AUC ${fmt(r.rank_auc, 4)}</b>；置换掉图嵌入特征组后 AUC 下降
            <b style="color:var(--ks)">−${fmt(r.ablation.delta_auc, 4)}</b>。
            图学习把用户-广告协同信号注入精排，贡献了显著的排序能力。
          </div>
        </div>
        <div class="card">
          <div class="card-title">选中节点</div>
          <div id="node-info" class="muted">点击图中节点…</div>
          <div id="node-similar"></div>
        </div>
      </div>
    </div>`;

  // 图可视化
  const box = root.querySelector("#ch-graph");
  box.innerHTML = "";
  const canvas = box.appendChild(document.createElement("canvas"));
  drawGraph(root, canvas, r, true);

  lineChart(root.querySelector("#ch-gloss").appendChild(document.createElement("canvas")),
    [{ name: "BPR 损失", values: r.stats.loss_curve }],
    { xLabels: r.stats.loss_curve.map((_, i) => i + 1), height: 150 });

  root.querySelector("#toggle-edges").onchange = ev => {
    drawGraph(root, canvas, r, ev.target.checked);
  };
}

function drawGraph(root, canvas, r, showEdges) {
  const points = nodes.map(nd => ({
    x: nd.x, y: nd.y, label: nd.label, group: nd.group,
    detail: nd.type === "user" ? "用户 · " + nd.group : "广告 · " + nd.group,
    color: GROUP_COLORS[nd.group] || COLORS[0],
    _id: nd.id, _type: nd.type,
  }));
  const legend = [...new Set(nodes.map(n => n.group))].map(g => [g, GROUP_COLORS[g] || COLORS[0]]).slice(0, 8);
  const api = scatter(canvas, points, {
    height: 380,
    legend,
    onClick: async p => {
      const type = p._type === "user" ? "user" : "ad";
      const id = +p._id.slice(1);
      const res = await get(`/api/graph/similar?type=${type}&id=${id}&k=5`);
      root.querySelector("#node-info").innerHTML = `<b>${p.label}</b>（${p.detail}）`;
      root.querySelector("#node-similar").innerHTML = `
        <table class="tbl" style="margin-top:8px">
          <tr><th>相似${type === "user" ? "用户" : "广告"}（余弦）</th></tr>
          ${res.similar.map(s => `<tr><td>${s.label} <span class="muted">${fmt(s.cosine, 4)}</span></td></tr>`).join("")}
          <tr><th style="padding-top:10px">可能感兴趣的${type === "user" ? "广告" : "人群"}</th></tr>
          ${res.related.map(s => `<tr><td>${s.label || s.title} <span class="muted">${fmt(s.cosine, 4)}</span></td></tr>`).join("")}
        </table>`;
    },
  });
}

export function refresh() { if (rootEl) mount(rootEl); }
