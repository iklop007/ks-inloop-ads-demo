// Tab 3：信息流与精排 —— 在线学习闭环 + 模型诊断
import { get, post, toast, fmt, pct } from "../api.js";
import { lineChart, barChart, hBarChart, COLORS } from "../charts.js";

let rootEl, feedState = { requestId: null, clickedAd: null, metrics: null, users: null };

export async function mount(root, ctx = {}) {
  rootEl = root;
  const [metrics, users] = await Promise.all([get("/api/model/metrics"), get("/api/data/users")]);
  feedState.metrics = metrics;
  feedState.users = users.items;
  root.innerHTML = `
    <div class="feed-grid">
      <div>
        <div class="card" style="margin-bottom:12px">
          <div class="row">
            <label class="muted">选择用户</label>
            <select id="user-pick"></select>
            <label class="muted">时段</label>
            <select id="hour-pick">${Array.from({ length: 24 }, (_, h) => `<option value="${h}">${h} 点</option>`).join("")}</select>
            <button class="btn btn-primary" id="btn-refresh-feed">刷新信息流</button>
            <span class="muted" id="feed-version"></span>
          </div>
        </div>
        <div id="feed-list" class="feed-list"></div>
      </div>
      <div>
        <div class="card" style="margin-bottom:12px">
          <div class="card-title">模型对比（测试集 AUC）</div>
          <div id="model-cmp"></div>
        </div>
        <div class="card" style="margin-bottom:12px">
          <div class="card-title">训练损失曲线（ESMM）</div>
          <div class="chart-box" id="ch-loss"></div>
        </div>
        <div class="card" style="margin-bottom:12px">
          <div class="card-title">校准曲线（10 分桶）</div>
          <div class="chart-box" id="ch-calib"></div>
        </div>
        <div class="card" style="margin-bottom:12px">
          <div class="card-title">特征组重要性（置换法，AUC 下降）</div>
          <div id="imp-groups"></div>
        </div>
        <div class="card">
          <div class="card-title">在线学习状态
            <span class="badge badge-ok" id="onl-badge">v0 · 0 次</span>
          </div>
          <div class="muted" id="onl-note">点击信息流卡片即可触发一次真实 SGD 更新</div>
          <button class="btn btn-sm" id="btn-reset" style="margin-top:8px">重置在线参数（回离线快照）</button>
        </div>
      </div>
    </div>`;

  // 用户选择器（30 个代表用户 + 全部可输入）
  const sel = root.querySelector("#user-pick");
  const rng = new Set([7, 23, 45, 88, 120, 156, 200, 231, 300, 377, 420, 456, 500, 555, 590]);
  rng.forEach(i => {
    const u = feedState.users[i];
    sel.appendChild(new Option(`${u.name}（${u.top_interests.join("/")}）`, i));
  });
  sel.value = 7;

  // 模型对比
  const m = feedState.metrics;
  root.querySelector("#model-cmp").innerHTML = `
    <table class="tbl">
      <tr><th>模型</th><th>AUC</th><th>LogLoss</th></tr>
      <tr><td>先验 CTR</td><td>${fmt(m.baselines.prior.auc, 4)}</td><td>${fmt(m.baselines.prior.logloss, 4)}</td></tr>
      <tr><td>逻辑回归</td><td>${fmt(m.baselines.lr.auc, 4)}</td><td>${fmt(m.baselines.lr.logloss, 4)}</td></tr>
      <tr><td><b>ESMM 精排</b></td><td><b>${fmt(m.auc, 4)}</b></td><td>${fmt(m.logloss, 4)}</td></tr>
      <tr><td colspan="3" class="muted">pCVR AUC：${fmt(m.pcvr_auc, 4)} · 参数量 ${m.params} · 训练样本 ${fmt(m.samples, 0)}</td></tr>
    </table>`;

  lineChart(root.querySelector("#ch-loss").appendChild(document.createElement("canvas")),
    [{ name: "BCE 损失", values: m.loss_curve }],
    { xLabels: m.loss_curve.map((_, i) => i + 1), height: 160 });

  // 校准曲线：预测均值 vs 实际均值
  const calibCanvas = root.querySelector("#ch-calib").appendChild(document.createElement("canvas"));
  barChart(calibCanvas, m.calibration.map((_, i) => `桶${i + 1}`), [
    { name: "预测", values: m.calibration.map(c => c.pred) },
    { name: "实际", values: m.calibration.map(c => c.actual) },
  ], { yFmt: "pct", height: 170 });

  // 特征组重要性
  const groups = [...m.importance_groups].sort((a, b) => b.drop - a.drop);
  const maxDrop = Math.max(...groups.map(g => g.drop), 1e-9);
  root.querySelector("#imp-groups").innerHTML = groups.map(g => `
    <div class="exp-bar">
      <span class="lab">${g.key}</span>
      <div class="track"><div class="fill pos" style="width:${(g.drop / maxDrop) * 50}%"></div></div>
      <span class="val">−${fmt(g.drop, 4)}</span>
    </div>`).join("");

  root.querySelector("#btn-refresh-feed").onclick = () => requestFeed(root);
  root.querySelector("#btn-reset").onclick = async () => {
    await post("/api/model/reset-online");
    toast("在线参数已重置为离线快照");
    refreshOnlBadge(0, 0);
    feedState = { requestId: null, clickedAd: null, metrics: feedState.metrics, users: feedState.users };
    root.querySelector("#feed-list").innerHTML = "";
  };
  root.querySelector("#hour-pick").value = new Date().getHours();
  await requestFeed(root, ctx.prefill);
}

async function requestFeed(root, prefill) {
  const uid = +root.querySelector("#user-pick").value;
  const hour = +root.querySelector("#hour-pick").value;
  try {
    const r = await post("/api/feed/request", { user_id: uid, hour, n: 8 });
    feedState.requestId = r.request_id;
    feedState.clickedAd = null;
    root.querySelector("#feed-version").textContent = `request ${r.request_id} · bundle v${r.bundle_version}`;
    renderFeed(root, r);
  } catch (e) {
    toast(`信息流请求失败：${e.message}`);
  }
}

function renderFeed(root, r) {
  const list = root.querySelector("#feed-list");
  list.innerHTML = r.items.map(it => `
    <div class="ad-card" data-ad="${it.ad_id}">
      <div class="rank-badge">${it.rank}</div>
      <img class="ad-img" src="${it.image_url}" alt="" />
      <div class="ad-body">
        <div class="ad-title">${it.title}</div>
        <div class="ad-meta">${it.category_name} · ${it.scene_name} · ￥${fmt(it.price, 0)} · 折扣 ${pct(it.discount, 0)} · 出价 ${fmt(it.bid, 0)}元</div>
        <div class="ad-stats">
          <span>pCTR <b>${fmt(it.pctr, 4)}</b></span>
          <span>pCVR <b>${fmt(it.pcvr, 4)}</b></span>
          <span>eCPM <b>${fmt(it.ecpm, 0)}</b></span>
        </div>
        <div class="explain-bars">
          <div class="muted" style="margin-bottom:4px">逐特征归因（gradient×input 精确分解 logit = ${it.explain.groups.reduce((s, g) => s + g.contrib, 0).toFixed(4)}，bias=${it.explain.bias}）</div>
          ${it.explain.groups.slice(0, 6).map(g => {
            const mx = Math.max(...it.explain.groups.map(x => Math.abs(x.contrib)), 1e-9);
            return `<div class="exp-bar">
              <span class="lab">${g.key}</span>
              <div class="track">
                <div class="fill ${g.contrib >= 0 ? "pos" : "neg"}" style="width:${Math.abs(g.contrib) / mx * 50}%"></div>
              </div>
              <span class="val">${g.contrib >= 0 ? "+" : ""}${g.contrib.toFixed(4)}</span>
            </div>`;
          }).join("")}
          <div class="muted">Top 特征：${it.explain.top.map(t => `${t.name} ${t.contrib >= 0 ? "+" : ""}${t.contrib.toFixed(3)}`).join("　")}</div>
        </div>
      </div>
      <div class="ad-actions" style="display:flex;flex-direction:column;gap:6px;align-items:stretch">
        <button class="btn btn-sm btn-primary" data-act="click" data-ad="${it.ad_id}">点击</button>
        <button class="btn btn-sm" data-act="convert" data-ad="${it.ad_id}" disabled>立即下单</button>
        <button class="btn btn-sm" data-act="skip" data-ad="${it.ad_id}">不感兴趣</button>
      </div>
    </div>`).join("");

  list.querySelectorAll(".ad-card").forEach(card => {
    card.addEventListener("click", ev => {
      if (ev.target.closest("button")) return;
      list.querySelectorAll(".ad-card").forEach(c => c.classList.remove("expanded"));
      card.classList.toggle("expanded");
    });
  });

  list.querySelectorAll("[data-act]").forEach(btn => {
    btn.onclick = async ev => {
      ev.stopPropagation();
      const adId = +btn.dataset.ad;
      const action = btn.dataset.act;
      await feedback(root, adId, action, list);
    };
  });
}

async function feedback(root, adId, action, list) {
  if (action === "click" && feedState.clickedAd != null && feedState.clickedAd !== adId) {
    toast("该信息流已经点过一条广告了（先去下单或跳过）");
    return;
  }
  try {
    const r = await post("/api/feed/feedback", {
      request_id: feedState.requestId, ad_id: adId, action,
    });
    if (action === "click") {
      feedState.clickedAd = adId;
      toast(`<b>在线学习已更新</b>：该广告 pCTR ${fmt(r.delta_pctr, 4) >= 0 ? "+" : ""}${fmt(r.delta_pctr, 4)}` +
        (r.order_changed ? "，排序已变化" : "") + `（v${r.online.version}）`);
    } else if (action === "convert") {
      toast(`<b>下单反馈已吸收</b>：pCVR ${fmt(r.delta_pcvr, 4) >= 0 ? "+" : ""}${fmt(r.delta_pcvr, 4)}（v${r.online.version}）`);
    } else {
      toast(`<b>负反馈已吸收</b>（v${r.online.version}）`);
    }
    // 更新列表中的 pCTR/排序显示
    const before = new Map(r.before.map(x => [x.ad_id, x]));
    const after = new Map(r.after.map(x => [x.ad_id, x]));
    list.querySelectorAll(".ad-card").forEach(card => {
      const aid = +card.dataset.ad;
      const b = before.get(aid), a = after.get(aid);
      if (!b || !a) return;
      card.querySelector(".ad-stats").innerHTML = `
        <span>pCTR <b>${fmt(b.pctr, 4)}→${fmt(a.pctr, 4)}</b></span>
        <span>pCVR <b>${fmt(a.pcvr, 4)}</b></span>
        <span>排名 <b>${b.rank}→${a.rank}</b></span>`;
    });
    list.querySelectorAll('[data-act="convert"]').forEach(b => {
      b.disabled = feedState.clickedAd == null || +b.dataset.ad !== feedState.clickedAd;
    });
    if (action === "click") {
      list.querySelectorAll('[data-act="click"]').forEach(b => b.disabled = true);
      list.querySelector(`.ad-card[data-ad="${adId}"]`).classList.add("selected");
    }
    refreshOnlBadge(r.online.n_feedback, r.online.version);
  } catch (e) {
    toast(`反馈失败：${e.message}`);
  }
}

function refreshOnlBadge(n, v) {
  const badge = rootEl?.querySelector("#onl-badge");
  if (badge) badge.textContent = `v${v} · ${n} 次`;
}

export function refresh(ctx = {}) {
  if (rootEl) mount(rootEl, ctx);
}
