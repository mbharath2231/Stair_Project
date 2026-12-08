"use strict";

const data = window.fieldPixelData;
const fills = document.body.dataset.view === "fills";
const methods = fills ? ["original", "adaptive", "ridge", "boosting"] : ["original"];
const names = ["Original Landsat", "Adaptive correction", "Ridge regression", "Neighborhood boosting"];
const query = new URLSearchParams(location.search);
const get = (id) => document.getElementById(id);
const fieldSelect = get("field");
const pixelSelect = get("pixel");
const dateSelect = get("date");
const finite = Number.isFinite;
const display = (v) => finite(v) ? v.toPrecision(9) : "";
const states = { field: 0, pixel: 0, date: 0 };

const activeField = () => data.fields[states.field];
const entry = (method, pixel = states.pixel, date = states.date) => {
  const field = activeField();
  return field.values[method][date * field.pixels.length + pixel];
};

function decode(base64) {
  return Uint8Array.from(atob(base64), (letter) => letter.charCodeAt(0)).buffer;
}

for (const field of data.fields) {
  for (const method of methods) {
    const bytes = decode(field.values[method]);
    const view = new DataView(bytes);
    field.values[method] = Float32Array.from({length: bytes.byteLength / 4},
      (_, index) => view.getFloat32(index * 4, true));
    if (field.origins[method]) field.origins[method] = new Uint8Array(decode(field.origins[method]));
  }
  const [height, width] = field.grid_shape;
  field.cellPixels = new Int16Array(height * width).fill(-1);
  field.cells.forEach((cell, index) => { field.cellPixels[cell] = index; });
}

function options(select, choices, selected) {
  select.replaceChildren(...choices.map(([key, name]) => new Option(name, key)));
  select.value = selected;
}

function setField(fieldIndex, pixelId, date) {
  states.field = fieldIndex;
  const field = activeField();
  const found = field.pixels.findIndex(([id]) => id === pixelId);
  states.pixel = found < 0 ? field.example_pixel : found;
  const available = fills ? field.gap_dates : data.dates.map((_, i) => i);
  const given = data.dates.indexOf(date);
  const example = data.dates.indexOf(field.example_date);
  states.date = available.includes(given) ? given : available.includes(example) ? example : available[0];
  options(pixelSelect, field.pixels.map(([id], index) => [index, id]), states.pixel);
  options(dateSelect, available.map((index) => [index, data.dates[index]]), states.date);
  dateSelect.disabled = !available.length;
  render();
}

function renderMap(method) {
  const field = activeField();
  const map = get(method + "-map");
  const [height, width] = field.grid_shape;
  const columns = field.cells.map((cell) => cell % width);
  const rows = field.cells.map((cell) => Math.floor(cell / width));
  const left = Math.min(...columns), right = Math.max(...columns);
  const top = Math.min(...rows), bottom = Math.max(...rows);
  const side = Math.max(right - left + 1, bottom - top + 1) + 4;
  const scale = 6;
  const x0 = Math.floor((side - (left + right + 1)) / 2) * scale;
  const y0 = Math.floor((side - (top + bottom + 1)) / 2) * scale;
  map.width = side * scale;
  map.height = side * scale;
  const ctx = map.getContext("2d");
  map.pixelGrid = {x0, y0, scale, width, height};
  for (const [index, cell] of field.cells.entries()) {
    const value = entry(method, index);
    const colorIndex = Math.round(255 * Math.max(0, Math.min(1, (value + .2) / 1.2)));
    ctx.fillStyle = finite(value) ? data.palette[colorIndex] : "#e6e9e5";
    ctx.fillRect(x0 + cell % width * scale, y0 + Math.floor(cell / width) * scale, scale, scale);
  }
  const cell = field.cells[states.pixel];
  const x = x0 + cell % width * scale;
  const y = y0 + Math.floor(cell / width) * scale;
  ctx.strokeStyle = "#142b24";
  ctx.lineWidth = 2.5;
  ctx.strokeRect(x, y, scale, scale);
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 1;
  ctx.strokeRect(x, y, scale, scale);
}

function missingDates() {
  return activeField().gap_dates.filter((i) => !finite(entry("original", states.pixel, i)));
}

function plot() {
  const dates = fills ? missingDates() : data.dates.map((_, i) => i);
  const series = (fills ? fillSeries : [observedSeries]).map((style) => ({
    ...style,
    values: data.dates.map((_, i) => entry(style.method, states.pixel, i)),
    fallbacks: fills ? data.dates.map((_, i) => sourceOf(style.method, i).toLowerCase().includes("fallback")) : null,
  }));
  drawNdviSeries(get("chart"), {year: data.year, allDates: data.dates, dates, selectedDate: states.date, series});
}

function row(values) {
  const tr = document.createElement("tr");
  for (const value of values) {
    const td = tr.insertCell();
    td.textContent = value;
  }
  return tr;
}

function sourceOf(method, date = states.date) {
  const value = entry(method, states.pixel, date);
  if (!finite(value)) return method === "original" ? "Original missing" : "Unresolved";
  if (finite(entry("original", states.pixel, date))) return "Original observation";
  if (method === "adaptive") return data.adaptive_source[date];
  const field = activeField();
  const code = field.origins[method][date * field.pixels.length + states.pixel];
  return code === 2 ? (method === "ridge" ? "Ridge estimate" : "Boosting estimate") : data.origins[code];
}

function selectDate(index) {
  states.date = index;
  dateSelect.value = index;
  render();
}

function renderMissingSeries(pixelId) {
  const dates = missingDates();
  get("series-summary").textContent = dates.length
    ? pixelId + " · Original NDVI missing on " + dates.length + " of " + data.dates.length + " acquisitions."
    : pixelId + " · Original NDVI available on all " + data.dates.length + " acquisitions.";
  get("series-content").hidden = dates.length === 0;
  get("missing-dates").replaceChildren(...dates.map((index) => {
    const tr = document.createElement("tr");
    tr.dataset.date = data.dates[index];
    const button = document.createElement("button");
    button.type = "button";
    button.className = "date-button";
    button.textContent = data.dates[index];
    if (index === states.date) button.setAttribute("aria-current", "date");
    button.addEventListener("click", () => {
      selectDate(index);
      get("missing-dates").querySelector('[aria-current="date"]').focus();
    });
    tr.insertCell().append(button);
    for (const {method} of fillSeries) {
      const cell = tr.insertCell();
      const origin = document.createElement("span");
      origin.className = "estimate-source";
      origin.textContent = sourceOf(method, index);
      cell.append(display(entry(method, states.pixel, index)), origin);
    }
    return tr;
  }));
  plot();
}

function render() {
  const field = activeField();
  const [id, east, north] = field.pixels[states.pixel];
  const day = data.dates[states.date] || "";
  const coord = id + " · " + east + " E, " + north + " N (UTM 16N)";
  const other = get("other-view");
  const opts = new URLSearchParams({field: field.id, date: day, pixel: id});
  other.href = (fills ? "observed.html?" : "cloud_fills.html?") + opts.toString();
  get("field-view").href = (fills ? "field_fills.html?" : "field_observed.html?") + new URLSearchParams({field: field.id, date: day});
  get("csv").href = "values/" + field.id + (fills ? "_gap_estimates.csv" : "_observed.csv");
  for (const method of methods) renderMap(method);
  if (fills) {
    get("coordinate").textContent = coord;
    get("estimates").replaceChildren(...methods.map((method, i) => row([names[i], display(entry(method)), sourceOf(method)])));
    renderMissingSeries(id);
  } else {
    get("chart-title").textContent = coord;
    const observed = display(entry("original"));
    get("readout").textContent = day + (observed ? " · Original NDVI " + observed : " · Original NDVI unavailable");
    get("series").replaceChildren(...data.dates.map((date, index) => row([date, display(entry("original", states.pixel, index))])));
    other.textContent = field.gap_dates.includes(states.date) ? "Compare fills for " + day : "Open cloud-fill dates";
    plot();
  }
}

fieldSelect.addEventListener("change", () => setField(Number(fieldSelect.value), null, data.dates[states.date]));
pixelSelect.addEventListener("change", () => { states.pixel = Number(pixelSelect.value); render(); });
dateSelect.addEventListener("change", () => { states.date = Number(dateSelect.value); render(); });
for (const method of methods) {
  const map = get(method + "-map");
  map.addEventListener("click", (event) => {
    const bounds = map.getBoundingClientRect();
    const {x0, y0, scale, width, height} = map.pixelGrid;
    const x = Math.floor(((event.clientX - bounds.left) / bounds.width * map.width - x0) / scale);
    const y = Math.floor(((event.clientY - bounds.top) / bounds.height * map.height - y0) / scale);
    if (x < 0 || x >= width || y < 0 || y >= height) return;
    const index = activeField().cellPixels[y * width + x];
    if (index < 0) return;
    states.pixel = index;
    pixelSelect.value = index;
    render();
  });
}
bindNdviSeries(get("chart"), selectDate, plot);

const index = Math.max(0, data.fields.findIndex((field) => field.id === query.get("field")));
options(fieldSelect, data.fields.map((field, i) => [i, field.id + " · " + field.crop]), index);
setField(index, query.get("pixel"), query.get("date"));
