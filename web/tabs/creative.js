// Tab 8：生成式创意 —— LLM 文案 + Diffusion 背景 + 多模态 + 组合评估
import { get, post, toast, fmt, pct } from "../api.js";
import { hBarChart, COLORS } from "../charts.js";

let rootEl;

export async function mount(root, ctx = {}) {
  rootEl = root;
  root.innerHTML = `
    <div class="grid grid-2">
      <div class="card">
        <div class="card-title">LLM 创意文案生成 <span class="badge badge-src" id="engine-badge">本地引擎</span></div>
        <div class="row" style="margin-bottom:10px">
          <select id="copy-cat">${catOpts()}</select>
          <select id="copy-style">
            <option value="live">直播间口播</option>
            <option value="short">短视频</option>
            <option value="brand">品牌向</option>
          </select>
          <button class="btn btn-primary" id="btn-copy">生成文案</button>
        </div>
        <div id="copy-list"></div>
      </div>
      <div class="card">
        <div class="card-title">Diffusion 创意背景生成 <span class="badge badge-ok">DDPM</span></div>
        <div class="row" style="margin-bottom:10px">
          <select id="img-cat">${catOpts()}</select>
          <label class="muted"><input type="checkbox" id="trace-chk" /> 显示去噪过程</label>
          <button class="btn btn-primary" id="btn-gen-img">生成背景</button>
        </div>
        <div class="muted" id="diff-info"></div>
        <div id="img-grid" style="display:flex;gap:10px;flex-wrap:wrap;margin-top:10px"></div>
        <div id="trace-row" style="display:flex;gap:6px;flex-wrap:wrap;margin-top:10px"></div>
      </div>
    </div>
    <div class="card" style="margin-top:14px">
      <div class="card-title">多模态对照实验（同一训练/测试集）</div>
      <div id="mm-table"></div>
      <div class="chart-box" id="ch-mm" style="margin-top:8px"></div>
    </div>
    <div class="card" style="margin-top:14px">
      <div class="card-title">创意组合评估（文案 × 图像 → 精排打分）</div>
      <div class="row" style="margin-bottom:10px">
        <label class="muted">目标用户</label>
        <input type="number" id="combo-user" value="7" min="0" max="599" style="width:80px" />
        <select id="combo-cat">${catOpts()}</select>
        <button class="btn btn-primary" id="btn-combo">生成并评估组合</button>
      </div>
      <div id="combo-result"></div>
    </div>`;

  if (ctx.prefill?.category !== undefined) {
    root.querySelector("#copy-cat").value = ctx.prefill.category;
    root.querySelector("#img-cat").value = ctx.prefill.category;
    root.querySelector("#combo-cat").value = ctx.prefill.category;
  }

  // LLM 文案
  root.querySelector("#btn-copy").onclick = async () => {
    const btn = root.querySelector("#btn-copy");
    btn.disabled = true;
    try {
      const r = await post("/api/llm/copy", {
        category: +root.querySelector("#copy-cat").value,
        style: root.querySelector("#copy-style").value,
        n: 3, seed: Math.floor(Math.random() * 1e9),
      });
      root.querySelector("#engine-badge").textContent = r.engine;
      root.querySelector("#copy-list").innerHTML = r.items.map(it => `
        <div class="card" style="margin-bottom:8px;padding:10px 14px">
          <div class="spread">
            <b>${it.text}</b>
            <span class="badge ${it.source === "template" ? "badge-src" : "badge-ok"}">${it.source === "markov" ? "n-gram 生成" : it.source === "template" ? "模板分支" : "远程LLM"}</span>
          </div>
          <div class="muted" style="margin-top:4px">
            预估 CTR <b>${pct(it.pctr_est, 2)}</b> · 新颖度 ${fmt(it.novelty, 3)}
            · 合规 <span class="${it.compliance.ok ? "badge badge-ok" : "badge badge-err"}">${it.compliance.ok ? "✓ 无违禁词" : "✗ " + it.compliance.hits.join("、")}</span>
            · 综合分 <b>${fmt(it.score, 3)}</b>
          </div>
        </div>`).join("");
    } catch (e) { toast(`生成失败：${e.message}`); }
    btn.disabled = false;
  };

  // Diffusion 背景
  root.querySelector("#btn-gen-img").onclick = async () => {
    const btn = root.querySelector("#btn-gen-img");
    btn.disabled = true;
    try {
      const r = await post("/api/diffusion/generate", {
        category: +root.querySelector("#img-cat").value,
        n: 4, seed: Math.floor(Math.random() * 1e9),
        trace: root.querySelector("#trace-chk").checked,
      });
      root.querySelector("#diff-info").innerHTML =
        `训练损失 ${fmt(r.train.loss_start, 3)} → <b>${fmt(r.train.loss_end, 3)}</b>（${r.train.steps} 步 · ${(r.train.time_ms / 1000).toFixed(1)}s）`;
      root.querySelector("#img-grid").innerHTML = r.items.map(it =>
        `<img src="${it.image_url}" style="width:96px;height:96px;border-radius:8px;border:1px solid var(--line)" alt="创意背景" />`).join("");
      if (root.querySelector("#trace-chk").checked) {
        root.querySelector("#trace-row").innerHTML = r.items[0].frames_urls.map(f =>
          `<div style="text-align:center"><img src="${f.url}" style="width:64px;height:64px;border-radius:6px" /><div class="muted">t=${f.t}</div></div>`).join("");
      } else {
        root.querySelector("#trace-row").innerHTML = "";
      }
    } catch (e) { toast(`生成失败：${e.message}`); }
    btn.disabled = false;
  };

  // 多模态表
  const mm = await get("/api/multimodal/results");
  root.querySelector("#mm-table").innerHTML = `
    <table class="tbl">
      <tr><th>模型</th><th>输入</th><th>AUC</th><th>LogLoss</th><th>参数量</th></tr>
      ${mm.rows.map((r, i) => `<tr>
        <td>${i === 0 ? '<span class="badge badge-best">最优</span> ' : ""}<b>${r.model}</b></td>
        <td class="muted">${r.key}</td><td><b>${fmt(r.auc, 4)}</b></td>
        <td>${fmt(r.logloss, 4)}</td><td>${fmt(r.params, 0)}</td></tr>`).join("")}
    </table>
    <div class="card-note">融合模型 AUC 显著高于各单塔 —— 文案、图片、结构化信息互补，多模态融合是创意优化的关键增益来源。</div>`;
  hBarChart(root.querySelector("#ch-mm").appendChild(document.createElement("canvas")),
    mm.rows.map(r => ({ label: r.model, value: r.auc })),
    { height: 200, fmt: v => v.toFixed(4) });

  // 创意组合
  root.querySelector("#btn-combo").onclick = async () => {
    const btn = root.querySelector("#btn-combo");
    btn.disabled = true; btn.textContent = "生成中…（含 2 次扩散采样）";
    try {
      const r = await post("/api/creative/generate", {
        user_id: +root.querySelector("#combo-user").value,
        category: +root.querySelector("#combo-cat").value,
        seed: Math.floor(Math.random() * 1e9),
      });
      root.querySelector("#combo-result").innerHTML = `
        <div class="row" style="margin-bottom:10px">
          ${r.images.map(img => `<img src="${img.url}" style="width:64px;height:64px;border-radius:6px;border:1px solid var(--line)" alt="" />`).join("")}
          <div class="muted">候选文案：${r.copy.map((c, i) => `${i}. ${c.text.slice(0, 12)}…`).join("　")}</div>
        </div>
        <table class="tbl">
          <tr><th>组合</th><th>文案</th><th>图像</th><th>pCTR</th><th>pCVR</th><th>eCPM（元）</th></tr>
          ${r.combos.map((c, i) => `<tr ${c === r.best ? 'style="background:var(--ks-soft)"' : ""}>
            <td>${c === r.best ? '<span class="badge badge-best">最优</span>' : ""} #${i + 1}</td>
            <td>${r.copy[c.copy_idx].text.slice(0, 18)}…</td>
            <td>图${c.image_idx + 1}</td>
            <td><b>${fmt(c.pctr, 4)}</b></td><td>${fmt(c.pcvr, 4)}</td><td>${fmt(c.ecpm, 0)}</td>
          </tr>`).join("")}
        </table>
        <div class="card-note">组合评估由精排模型完成：把候选文案的文本嵌入与生成图像的图像特征替换进特征行，逐组合预测 —— 生成式创意与精排打通。</div>`;
    } catch (e) { toast(`组合生成失败：${e.message}`); }
    btn.disabled = false; btn.textContent = "生成并评估组合";
  };
}

function catOpts() {
  return ["美妆个护", "食品饮料", "服饰鞋包", "家居日用", "数码家电", "母婴玩具", "运动户外", "珠宝文玩"]
    .map((n, i) => `<option value="${i}">${n}</option>`).join("");
}

export function refresh(ctx = {}) { if (rootEl) mount(rootEl, ctx); }
