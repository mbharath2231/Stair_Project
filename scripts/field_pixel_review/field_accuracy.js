"use strict";

const data = window.fieldMeanData;
const get = (id) => document.getElementById(id);
const methods = {
  adaptive: "Adaptive correction", ridge: "Ridge regression", boosting: "Neighborhood boosting",
};
const metrics = ["pixel_rmse", "pixel_mae", "field_mean_rmse"];
const fields = data.fields.filter(({id}) => data.holdouts?.[id]?.case_rows.length);

function addScore(row, value, lowest) {
  const cell = row.insertCell();
  cell.className = "score";
  if (!Number.isFinite(value)) return;
  cell.textContent = value.toFixed(5);
  if (value === lowest) cell.classList.add("lowest");
}

function addRow(body, labels) {
  const row = body.insertRow();
  for (const value of labels) row.insertCell().textContent = value;
  return row;
}

function showDates(id) {
  const {case_rows: cases, complete_dates: complete} = data.holdouts[id];
  get("coverage").textContent = complete + " of " + cases.length
    + " holdouts have full matched coverage. Partial dates show the matched pixel count.";
  get("dates").replaceChildren();
  for (const item of cases) {
    const row = addRow(get("dates"), [item.date, item.common_pixels + "/" + item.field_pixels]);
    const scores = Object.keys(methods).map((method) => item.scores[method].rmse);
    const lowest = Math.min(...scores.filter(Number.isFinite));
    for (const score of scores) addScore(row, score, lowest);
  }
  get("fill-view").href = "field_fills.html?" + new URLSearchParams({field: id});
}

get("season").textContent = "Clayton field review · March–October " + data.year;
get("accuracy-results").hidden = fields.length === 0;
get("no-results").hidden = fields.length > 0;
get("holdout-csv").hidden = fields.length === 0;
if (fields.length) {
  for (const {id} of fields) {
    const {summary, complete_dates: complete} = data.holdouts[id];
    const lowest = metrics.map((metric) => Math.min(...Object.values(summary)
      .map((scores) => scores[metric]).filter(Number.isFinite)));
    for (const [method, label] of Object.entries(methods)) {
      const row = addRow(get("summary"), [id, label, complete]);
      metrics.forEach((metric, index) => addScore(row, summary[method][metric], lowest[index]));
    }
  }
  const fieldSelect = get("field");
  const preferred = new URLSearchParams(location.search).get("field");
  fieldSelect.replaceChildren(...fields.map(({id, crop}) => new Option(id + " · " + crop, id)));
  fieldSelect.value = fields.find(({id}) => id === preferred)?.id ?? fields[0].id;
  fieldSelect.addEventListener("change", () => showDates(fieldSelect.value));
  showDates(fieldSelect.value);
}
