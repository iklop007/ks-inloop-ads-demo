// 应用壳：状态轮询、Tab 懒加载、全局导航
import { get, post, toast } from "./api.js";

const TABS = [
  { id: "overview", name: "业务总览", file: "./tabs/overview.js" },
  { id: "insights", name: "数据与洞察", file: "./tabs/insights.js" },
  { id: "feed", name: "信息流与精排", file: "./tabs/feed.js" },
  { id: "transfer", name: "迁移学习", file: "./tabs/transfer.js" },
  { id: "graph", name: "图谱学习", file: "./tabs/graph.js" },
  { id: "rl", name: "智能出价RL", file: "./tabs/rl.js" },
  { id: "games", name: "拍卖与博弈", file: "./tabs/games.js" },
  { id: "creative", name: "生成式创意", file: "./tabs/creative.js" },
];

const state = { status: null, mounted: new Map() };

// ---------- Tab 栏 ----------
const tabbar = document.getElementById("tabbar");
TABS.forEach(t => {
  const el = document.createElement("div");
  el.className = "tab";
  el.id = "tab-" + t.id;
  el.textContent = t.name;
  el.onclick = () => switchTab(t);
  tabbar.appendChild(el);
});

let activeTab = null;

export async function switchTab(t, prefill) {
  if (activeTab === t && !prefill) return;
  activeTab = t;
  tabbar.querySelectorAll(".tab").forEach(x => x.classList.toggle("active", x.id === "tab-" + t.id));
  const main = document.getElementById("main");
  if (!state.mounted.has(t.id)) {
    main.innerHTML = '<div class="hero">加载中…</div>';
    try {
      const mod = await import(t.file);
      const el = document.createElement("div");
      main.innerHTML = "";
      main.appendChild(el);
      state.mounted.set(t.id, { mod, el });
      await mod.mount(el, { switchTab, prefill });
    } catch (e) {
      console.error(e);
      main.innerHTML = `<div class="card"><div class="badge badge-err">加载失败</div> <span class="muted">${e.message}</span></div>`;
    }
  } else {
    const { mod, el } = state.mounted.get(t.id);
    main.innerHTML = "";
    main.appendChild(el);
    if (mod.refresh) mod.refresh({ prefill });
  }
}

// ---------- 状态轮询 ----------
const pill = document.getElementById("status-pill");
let retraining = false;

async function pollStatus() {
  try {
    const s = await get("/api/status");
    state.status = s;
    if (s.error) {
      pill.className = "pill pill-error";
      pill.textContent = `构建失败：${s.error}`;
    } else if (s.ready) {
      pill.className = "pill pill-ready";
      const on = s.online?.n_feedback || 0;
      pill.textContent = `就绪 v${s.bundle_version} · 种子 ${s.seed} · 在线学习 ${on} 次`;
    } else {
      const done = s.steps.filter(x => x.status === "ok").length;
      const cur = s.steps.find(x => x.status === "running");
      pill.className = "pill pill-building";
      pill.textContent = `初始化 ${done}/${s.steps.length}${cur ? " · " + cur.name : ""}`;
    }
    // 就绪且正在等待首次挂载 → 打开默认 tab
    if (s.ready && !state.mounted.has("overview")) {
      switchTab(TABS[0]);
    }
    if (retraining && s.ready) {
      retraining = false;
      toast("<b>模型重训完成</b>，数据与模型已更新");
      if (activeTab?.mod?.refresh) activeTab.mod.refresh({});
    }
  } catch (e) {
    pill.className = "pill pill-building";
    pill.textContent = "服务连接中…";
  }
}
pollStatus();
setInterval(pollStatus, 1500);

// ---------- 重新训练 ----------
document.getElementById("btn-retrain").addEventListener("click", async () => {
  if (retraining) return;
  try {
    const seed = Math.floor(Math.random() * 1e6);
    await post("/api/admin/retrain", { seed });
    retraining = true;
    toast("已启动<b>全量重训</b>（新种子 " + seed + "），旧模型继续服务…");
  } catch (e) {
    toast(`重训失败：${e.message}`);
  }
});

// 全局：等待就绪
export function ready() {
  return state.status?.ready;
}
