// API 工具：fetch 封装 + toast
const BASE = "";

export async function get(path) {
  const r = await fetch(BASE + path);
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail || detail; } catch {}
    throw new ApiError(r.status, detail);
  }
  return r.json();
}

export async function post(path, body) {
  const r = await fetch(BASE + path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body ?? {}),
  });
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail || detail; } catch {}
    throw new ApiError(r.status, detail);
  }
  return r.json();
}

export class ApiError extends Error {
  constructor(status, detail) {
    super(detail);
    this.status = status;
  }
}

export function toast(html, ms = 4200) {
  const wrap = document.getElementById("toast-wrap");
  const el = document.createElement("div");
  el.className = "toast";
  el.innerHTML = html;
  wrap.appendChild(el);
  setTimeout(() => { el.style.opacity = "0"; el.style.transition = "opacity .4s"; }, ms);
  setTimeout(() => el.remove(), ms + 450);
}

export function fmt(n, d = 2) {
  if (n === null || n === undefined) return "—";
  return Number(n).toLocaleString("zh-CN", { maximumFractionDigits: d });
}
export function pct(n, d = 2) { return (n * 100).toFixed(d) + "%"; }

// 品类与用户选择器
export async function categorySelect(el, value) {
  const cats = await get("/api/data/summary");
  // 用 taxonomy：从 ads 接口拿类别名更快——直接用固定 8 品类（与后端一致）
  const names = ["美妆个护", "食品饮料", "服饰鞋包", "家居日用", "数码家电", "母婴玩具", "运动户外", "珠宝文玩"];
  el.innerHTML = names.map((n, i) => `<option value="${i}">${n}</option>`).join("");
  if (value !== undefined) el.value = value;
  return names;
}
