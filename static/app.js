"use strict";

// All server text is inserted with textContent, never innerHTML, so the page is safe from XSS.

const $ = (sel) => document.querySelector(sel);
const els = {
  role: $("#role"),
  facility: $("#facility"),
  summary: $("#summary"),
  summaryText: $("#summary-text"),
  tbody: $("#risk-table tbody"),
  transfers: $("#transfers"),
  log: $("#chat-log"),
  chatForm: $("#chat-form"),
  chatInput: $("#chat-input"),
  stockForm: $("#stock-form"),
  stockMedicine: $("#stock-medicine"),
  stockStatus: $("#stock-status"),
  transferStatus: $("#transfer-status"),
};

let facilities = [];

function el(tag, props = {}, text) {
  const node = document.createElement(tag);
  Object.assign(node, props);
  if (text !== undefined) node.textContent = text;
  return node;
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = typeof body.detail === "string" ? body.detail : "Please check your input and try again.";
    throw new Error(detail);
  }
  return body;
}

function context() {
  const role = els.role.value;
  const facilityId = els.facility.value || null;
  return { role, facility_id: facilityId };
}

function renderFacilityOptions() {
  const previous = els.facility.value;
  const isDistrict = els.role.value === "district_officer";
  els.facility.replaceChildren();
  if (isDistrict) els.facility.append(el("option", { value: "" }, "All facilities"));
  for (const f of facilities) els.facility.append(el("option", { value: f.id }, f.name));
  const values = Array.from(els.facility.options, (o) => o.value);
  els.facility.value = values.includes(previous) ? previous : values[0];
  els.stockForm.closest(".panel").hidden = !els.facility.value;
}

function riskBadge(risk) {
  return el("span", { className: `badge risk-${risk}` }, risk);
}

function expiryText(f) {
  if (f.days_to_expiry === null) return "–";
  return f.days_to_expiry === 0 ? "Expired" : `${f.days_to_expiry} d`;
}

function coverCell(f) {
  const td = el("td", { className: "cover" });
  let text;
  if (f.days_to_stockout === null) text = "No recent use";
  else if (f.days_to_stockout === 0) text = "Out of stock";
  else text = `${f.days_to_stockout.toFixed(0)} days left`;
  td.append(el("span", { className: "cover-text" }, text));
  td.append(el("span", { className: "cover-sub" }, `Resupply: ${f.lead_time_days} days`));
  // Visual only (the text above carries the meaning): cover relative to twice the lead time.
  const bar = el("span", { className: "cover-bar" });
  bar.setAttribute("aria-hidden", "true");
  const fill = el("span", { className: `cover-fill risk-${f.risk}` });
  const ratio = f.days_to_stockout === null ? 1 : Math.min(1, f.days_to_stockout / (2 * f.lead_time_days));
  fill.style.width = `${Math.max(3, Math.round(ratio * 100))}%`;
  bar.append(fill);
  td.append(bar);
  return td;
}

async function refreshDashboard() {
  const { facility_id } = context();
  const qs = facility_id ? `?facility_id=${encodeURIComponent(facility_id)}` : "";
  try {
    const [forecasts, transfers] = await Promise.all([
      api(`/api/forecast${qs}`),
      api(`/api/redistribution${qs}`),
    ]);
    renderSummary(forecasts, transfers);
    renderTable(forecasts);
    renderTransfers(transfers);
  } catch (err) {
    els.summary.replaceChildren(el("p", { className: "msg msg-error" }, `Could not load data: ${err.message}`));
  }
}

function kpi(label, value, note, className) {
  const card = el("div", { className: `kpi ${className}` });
  card.append(el("p", { className: "kpi-label" }, label), el("p", { className: "kpi-value" }, value), el("p", { className: "kpi-note" }, note));
  return card;
}

function renderSummary(forecasts, transfers) {
  const counts = { critical: 0, high: 0, medium: 0, ok: 0 };
  let atExpiry = 0;
  for (const f of forecasts) {
    counts[f.risk] += 1;
    atExpiry += f.expiring_waste;
  }
  const saved = transfers.reduce((sum, t) => sum + t.prevents_waste, 0);
  els.summary.replaceChildren(
    kpi("Critical", String(counts.critical), "Runs out before resupply", "risk-critical"),
    kpi("High", String(counts.high), "Below reorder point", "risk-high"),
    kpi("Medium", String(counts.medium), "Order this cycle", "risk-medium"),
    kpi("OK", String(counts.ok), "Enough cover", "risk-ok"),
    kpi("Transfers", String(transfers.length), saved ? `${saved.toLocaleString()} units saved from expiry` : "Proposed today", "kpi-accent"),
    kpi("Expiry risk", atExpiry.toLocaleString(), "Units may expire unused", "kpi-accent"),
  );
  els.summaryText.textContent =
    `${counts.critical} critical, ${counts.high} high, ${counts.medium} medium and ${counts.ok} OK items. ` +
    `${transfers.length} transfer proposals. ${atExpiry} units at risk of expiry.`;
}

function renderTable(forecasts) {
  const showFacility = !els.facility.value;
  const rows = forecasts.map((f) => {
    const tr = el("tr");
    const name = el("td");
    name.append(el("span", { className: "med-name" }, f.medicine_name));
    if (f.cold_chain) name.append(el("span", { className: "tag tag-cold" }, "Cold chain 2–8 °C"));
    if (showFacility) name.append(el("span", { className: "med-facility" }, f.facility_name));
    // The stock-cover column already shows days left, so drop that sentence from the reason.
    const why = f.reason.replace(/^(About \d+ days of stock left; resupply takes \d+ days\.|Out of stock now\.|No recent demand recorded\.)\s*/, "");
    if (why) name.append(el("span", { className: "med-reason" }, why));
    if (f.expiry_action) name.append(el("span", { className: "expiry-note" }, `Expiry: ${f.expiry_action}`));
    const risk = el("td");
    risk.append(riskBadge(f.risk));
    tr.append(
      name,
      risk,
      coverCell(f),
      el("td", { className: "num" }, f.stock.toLocaleString()),
      el("td", { className: "num" }, expiryText(f)),
      el("td", { className: "num" }, f.recommended_order ? f.recommended_order.toLocaleString() : "–"),
    );
    return tr;
  });
  els.tbody.replaceChildren(...rows);
}

function renderTransfers(transfers) {
  if (!transfers.length) {
    els.transfers.replaceChildren(el("li", { className: "empty" }, "No transfers needed right now."));
    return;
  }
  els.transfers.replaceChildren(
    ...transfers.map((t) => {
      const li = el("li", { className: t.prevents_waste ? "transfer transfer-waste" : "transfer" });
      const top = el("div", { className: "transfer-top" });
      top.append(el("span", { className: "transfer-qty" }, `${t.quantity.toLocaleString()} ${t.unit}s of ${t.medicine_name}`));
      const route = el("div", { className: "route" });
      const arrow = el("span", { className: "route-arrow" }, "→");
      arrow.setAttribute("aria-hidden", "true");
      route.append(el("span", {}, t.from_facility_name), arrow, el("span", { className: "visually-hidden" }, " to "), el("span", {}, t.to_facility_name));
      const tags = el("div", { className: "tags" });
      tags.append(el("span", { className: "tag" }, `${t.distance_km} km`), el("span", { className: "tag" }, `~${t.travel_minutes} min by road`));
      if (t.prevents_waste) tags.append(el("span", { className: "tag tag-waste" }, `Saves ${t.prevents_waste.toLocaleString()} from expiry`));
      if (t.cold_chain) tags.append(el("span", { className: "tag tag-cold" }, "Cold chain 2–8 °C"));
      li.append(top, route, tags, el("p", { className: "transfer-reason" }, t.reason));

      const actions = el("div", { className: "transfer-actions" });
      if (els.role.value === "district_officer") {
        const approve = el("button", { type: "button", className: "btn btn-small btn-approve" }, "Approve transfer");
        approve.setAttribute("aria-label", `Approve transfer of ${t.quantity} ${t.unit}s of ${t.medicine_name} from ${t.from_facility_name} to ${t.to_facility_name}`);
        approve.addEventListener("click", () => approveTransfer(t, approve));
        actions.append(approve);
      }
      // Only allow Google Maps URLs from the server, opened safely in a new tab.
      if (typeof t.maps_url === "string" && t.maps_url.startsWith("https://www.google.com/maps/")) {
        const link = el("a", { href: t.maps_url, target: "_blank", rel: "noopener noreferrer", className: "maps-link" }, "Route on Google Maps");
        link.append(el("span", { className: "visually-hidden" }, ` from ${t.from_facility_name} to ${t.to_facility_name} (opens in a new tab)`));
        actions.append(link);
      }
      li.append(actions);
      return li;
    }),
  );
}

async function approveTransfer(t, button) {
  button.disabled = true;
  try {
    const record = await api("/api/transfers/approve", {
      method: "POST",
      body: JSON.stringify({ transfer_id: t.id, role: els.role.value, approved_by: "District health officer" }),
    });
    els.transferStatus.textContent = `Approved: ${record.quantity} ${record.unit}s of ${record.medicine_name} from ${record.from_facility_name} to ${record.to_facility_name}. Stock and forecasts updated.`;
    await refreshDashboard();
  } catch (err) {
    els.transferStatus.textContent = `Not approved: ${err.message}`;
    button.disabled = false;
  }
}

function addMessage(text, kind, meta) {
  const msg = el("p", { className: `msg msg-${kind}` }, text);
  if (meta) msg.append(el("span", { className: "msg-meta" }, meta));
  els.log.append(msg);
  els.log.scrollTop = els.log.scrollHeight;
}

async function ask(message) {
  const trimmed = message.trim();
  if (!trimmed) return;
  addMessage(trimmed, "user");
  const button = els.chatForm.querySelector("button");
  button.disabled = true;
  els.log.setAttribute("aria-busy", "true");
  try {
    const res = await api("/api/assistant", {
      method: "POST",
      body: JSON.stringify({ message: trimmed, ...context() }),
    });
    addMessage(res.reply, "bot", res.source === "gemini" ? "Answer by Gemini, using live stock data" : "Answer from stock rules");
  } catch (err) {
    addMessage(err.message, "error");
  } finally {
    button.disabled = false;
    els.log.setAttribute("aria-busy", "false");
  }
}

async function saveStock(event) {
  event.preventDefault();
  const { facility_id } = context();
  if (!facility_id) return;
  const data = new FormData(els.stockForm);
  const payload = {
    medicine_id: data.get("medicine_id"),
    consumed: Number(data.get("consumed")) || 0,
    received: Number(data.get("received")) || 0,
  };
  try {
    const item = await api(`/api/facilities/${encodeURIComponent(facility_id)}/stock`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
    els.stockStatus.textContent = `Saved. New stock: ${item.stock.toLocaleString()}. Forecast updated.`;
    els.stockForm.reset();
    await refreshDashboard();
  } catch (err) {
    els.stockStatus.textContent = `Not saved: ${err.message}`;
  }
}

async function init() {
  try {
    const [facs, meds] = await Promise.all([api("/api/facilities"), api("/api/medicines")]);
    facilities = facs;
    els.stockMedicine.replaceChildren(...meds.map((m) => el("option", { value: m.id }, m.name)));
  } catch (err) {
    addMessage(`Could not load facilities: ${err.message}`, "error");
    return;
  }
  renderFacilityOptions();
  addMessage("Hello! Pick your role and facility, then ask me about stock risks, orders, transfers or expiry.", "bot");
  await refreshDashboard();

  els.role.addEventListener("change", () => { renderFacilityOptions(); refreshDashboard(); });
  els.facility.addEventListener("change", () => { renderFacilityOptions(); refreshDashboard(); });
  els.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const value = els.chatInput.value;
    els.chatInput.value = "";
    ask(value);
  });
  document.querySelectorAll(".chip").forEach((chip) => chip.addEventListener("click", () => ask(chip.dataset.q)));
  els.stockForm.addEventListener("submit", saveStock);
}

document.addEventListener("DOMContentLoaded", init);
