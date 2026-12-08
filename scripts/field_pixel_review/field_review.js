"use strict";

const data = window.fieldMeanData;
const fills = document.body.dataset.view === "field-fills";
const get = (id) => document.getElementById(id);
const fieldSelect = get("field");
const dateSelect = get("date");
const chart = get("chart");
const labels = {adaptive: "Adaptive correction", ridge: "Ridge regression", boosting: "Neighborhood boosting"};
const params = new URLSearchParams(location.search);
let dateIndices = [];
let field = data.fields.find(({id}) => id === params.get("field")) || data.fields[0];
let selectedDate;

const formatMean = (value) => Number.isFinite(value) ? value.toFixed(6) : "";

function makeRow(items) {
  const tr = document.createElement("tr");
  for (const item of items) tr.insertCell().textContent = item;
  return tr;
}

function plot() {
  const series = (fills ? fillSeries : [observedSeries]).map((style) => ({
    ...style,
    values: field.rows.map((row) => row[style.method + "_mean_ndvi"]),
    fallbacks: fills ? field.rows.map((row) => row[style.method + "_fallback_pixels"] > 0) : null,
  }));
  drawNdviSeries(chart, {
    year: data.year, allDates: data.dates, dates: dateIndices, selectedDate, series, axisTitle: "Mean NDVI",
  });
}

function selectDate(index) {
  selectedDate = index;
  const row = field.rows[index];
  dateSelect.value = index;
  const links = new URLSearchParams({field: field.id, date: row?.date || ""});
  get("other-view").href = (fills ? "field_observed.html?" : "field_fills.html?") + links;
  get("pixel-view").href = (fills ? "cloud_fills.html?" : "observed.html?") + links;
  if (!row) {
    get("readout").textContent = "This field has an observed mean on every acquisition.";
    get("estimates")?.replaceChildren();
    plot();
    return;
  }

  if (fills) {
    get("readout").textContent = row.date + " · " + row.original_missing_pixels + " of " + row.field_pixels + " original pixels missing.";
    get("estimates").replaceChildren(...fillSeries.map(({method}) => makeRow([
      labels[method], formatMean(row[method + "_mean_ndvi"]),
      row[method + "_valid_pixels"] + "/" + row.field_pixels,
      row[method + "_fallback_pixels"],
    ])));
  } else {
    const value = formatMean(row.original_mean_ndvi);
    get("readout").textContent = row.date + (value
      ? " · Observed mean NDVI " + value
      : " · Mean blank · " + row.original_valid_pixels + " of " + row.field_pixels + " original pixels available.");
  }
  get("acquisitions").querySelector('[aria-current="date"]')?.removeAttribute("aria-current");
  get("acquisitions").querySelector('button[data-index="' + index + '"]')?.setAttribute("aria-current", "date");
  plot();
}

function changeField(id, preferredDate) {
  field = data.fields.find((item) => item.id === id);
  const gapDates = field.rows.flatMap((row, i) => row.original_missing_pixels ? [i] : []);
  dateIndices = fills ? gapDates : field.rows.map((_, i) => i);
  const coverage = (fills ? gapDates.length : field.rows.length - gapDates.length) + " of " + field.rows.length;
  get("series-summary").textContent = field.id + " · " + field.rows[0].field_pixels + " field pixels · " + coverage
    + (fills ? " acquisitions have gaps." : " acquisitions have complete observations.");
  dateSelect.replaceChildren(...dateIndices.map((i) => new Option(field.rows[i].date, i)));
  dateSelect.disabled = !dateIndices.length;

  get("acquisitions").replaceChildren(...dateIndices.map((i) => {
    const row = field.rows[i];
    const values = fills ? fillSeries.map(({method}) => formatMean(row[method + "_mean_ndvi"])) : [
      formatMean(row.original_mean_ndvi), row.original_valid_pixels + "/" + row.field_pixels,
    ];
    const tr = makeRow(["", ...values]);
    const button = document.createElement("button");
    button.type = "button";
    button.className = "date-button";
    button.dataset.index = i;
    button.textContent = row.date;
    button.addEventListener("click", () => selectDate(i));
    tr.cells[0].append(button);
    return tr;
  }));

  const preferred = data.dates.indexOf(preferredDate);
  const example = fills ? data.dates.indexOf(field.example_date)
    : field.rows.findIndex((row) => Number.isFinite(row.original_mean_ndvi));
  const chosen = [preferred, example, dateIndices[0]].find((i) => dateIndices.includes(i));
  selectDate(chosen);
}

get("season").textContent = "Clayton field review · March–October " + data.year;
fieldSelect.replaceChildren(...data.fields.map(({id, crop}) => new Option(id + " · " + crop, id)));
fieldSelect.value = field.id;
fieldSelect.addEventListener("change", () => changeField(fieldSelect.value, data.dates[selectedDate]));
dateSelect.addEventListener("change", () => selectDate(Number(dateSelect.value)));
bindNdviSeries(chart, selectDate, plot);
changeField(field.id, params.get("date"));
