"use strict";

// All server text is inserted with textContent, never innerHTML, so the page is safe from XSS.

const $ = (sel) => document.querySelector(sel);
const els = {
  role: $("#role"),
  facility: $("#facility"),
  summary: $("#summary"),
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
  els.stockForm.closest("details").hidden = !els.facility.value;
}

function riskBadge(risk) {
  return el("span", { className: `badge risk-${risk}` }, risk);
}

function expiryText(f) {
  if (f.days_to_expiry === null) return "–";
  return f.days_to_expiry === 0 ? "Expired" : `${f.days_to_expiry} d`;
}

function daysText(f) {
  if (f.days_to_stockout === null) return "–";
  return f.days_to_stockout === 0 ? "0 (out)" : f.days_to_stockout.toFixed(0);
}

async function refreshDashboard() {
  const { facility_id } = context();
  const qs = facility_id ? `?facility_id=${encodeURIComponent(facility_id)}` : "";
  try {
    const [forecasts, transfers] = await Promise.all([
      api(`/api/forecast${qs}`),
      api(`/api/redistribution${qs}`),
    ]);
    renderSummary(forecasts);
    renderTable(forecasts);
    renderTransfers(transfers);
  } catch (err) {
    els.summary.replaceChildren(el("p", { className: "msg msg-error" }, `Could not load data: ${err.message}`));
  }
}

function renderSummary(forecasts) {
  const counts = { critical: 0, high: 0, medium: 0, ok: 0 };
  for (const f of forecasts) counts[f.risk] += 1;
  els.summary.replaceChildren(
    ...Object.entries(counts).map(([risk, n]) => el("span", { className: `stat risk-${risk}` }, `${n} ${risk}`)),
  );
}

function renderTable(forecasts) {
  const rows = forecasts.map((f) => {
    const tr = el("tr");
    const name = el("td");
    name.append(el("strong", {}, f.medicine_name), el("br"), el("small", {}, f.reason));
    if (f.expiry_action) name.append(el("br"), el("small", { className: "expiry-note" }, `Expiry: ${f.expiry_action}`));
    const risk = el("td");
    risk.append(riskBadge(f.risk));
    tr.append(
      name,
      el("td", {}, f.facility_name),
      risk,
      el("td", { className: "num" }, `${f.stock.toLocaleString()}`),
      el("td", { className: "num" }, daysText(f)),
      el("td", { className: "num" }, expiryText(f)),
      el("td", { className: "num" }, f.recommended_order ? f.recommended_order.toLocaleString() : "–"),
    );
    return tr;
  });
  els.tbody.replaceChildren(...rows);
}

function renderTransfers(transfers) {
  if (!transfers.length) {
    els.transfers.replaceChildren(el("li", {}, "No transfers needed right now."));
    return;
  }
  els.transfers.replaceChildren(
    ...transfers.map((t) => {
      const li = el("li");
      li.append(
        el("strong", {}, `${t.quantity} ${t.unit}s of ${t.medicine_name}: ${t.from_facility_name} → ${t.to_facility_name}`),
        el("br"),
        el("small", {}, `${t.distance_km} km, about ${t.travel_minutes} min by road.${t.prevents_waste ? ` Saves ${t.prevents_waste} ${t.unit}s from expiry.` : ""} ${t.reason} `),
      );
      // Only allow Google Maps URLs from the server, opened safely in a new tab.
      if (typeof t.maps_url === "string" && t.maps_url.startsWith("https://www.google.com/maps/")) {
        const link = el("a", { href: t.maps_url, target: "_blank", rel: "noopener noreferrer", className: "maps-link" }, "Route on Google Maps");
        link.append(el("span", { className: "visually-hidden" }, ` from ${t.from_facility_name} to ${t.to_facility_name} (opens in a new tab)`));
        li.append(link);
      }
      if (els.role.value === "district_officer") {
        const approve = el("button", { type: "button", className: "btn btn-small" }, "Approve transfer");
        approve.setAttribute("aria-label", `Approve transfer of ${t.quantity} ${t.unit}s of ${t.medicine_name} from ${t.from_facility_name} to ${t.to_facility_name}`);
        approve.addEventListener("click", () => approveTransfer(t, approve));
        li.append(el("br"), approve);
      }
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
