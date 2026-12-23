"use strict";

const fillSeries = [
  {method: "adaptive", color: "--adaptive", shape: "circle", radius: 5},
  {method: "ridge", color: "--ridge", shape: "square", radius: 3.5},
  {method: "boosting", color: "--boosting", shape: "diamond", radius: 4},
];
const observedSeries = {method: "original", color: "--green", shape: "circle", radius: 2.75};
const toTime = (date) => Date.parse(date + "T00:00:00Z");
const monthLabel = new Intl.DateTimeFormat("en", {month: "short", timeZone: "UTC"});

function marker(ctx, x, y, shape, radius, color, fallback) {
  ctx.beginPath();
  if (shape === "square") {
    ctx.rect(x - radius, y - radius, radius * 2, radius * 2);
  } else if (shape === "diamond") {
    ctx.moveTo(x, y - radius);
    ctx.lineTo(x + radius, y);
    ctx.lineTo(x, y + radius);
    ctx.lineTo(x - radius, y);
    ctx.closePath();
  } else {
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
  }
  ctx.fillStyle = fallback ? "#fff" : color;
  ctx.fill();
  if (fallback) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.lineWidth = 1;
  }
}

function drawNdviSeries(chart, {year, allDates, dates, selectedDate, series, axisTitle = "NDVI"}) {
  const w = chart.clientWidth;
  const h = chart.clientHeight;
  if (!w || !h) return;
  const resolution = window.devicePixelRatio || 1;
  chart.width = Math.round(w * resolution);
  chart.height = Math.round(h * resolution);
  const ctx = chart.getContext("2d");
  ctx.scale(resolution, resolution);
  const palette = getComputedStyle(chart);
  const values = series.flatMap(({values}) => dates.map((i) => values[i])).filter(Number.isFinite);
  const times = allDates.map(toTime);
  const start = toTime(year + "-03-01");
  const end = toTime(year + "-11-01");
  const lo = Math.min(-.2, Math.floor(Math.min(...values) * 5) / 5);
  const left = 57, right = w - 17, top = 15, bottom = h - 35;
  const x = (time) => left + (time - start) / (end - start) * (right - left);
  const y = (value) => bottom - (value - lo) / (1 - lo) * (bottom - top);
  function line(a, b, c, d, color) {
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.moveTo(a, b);
    ctx.lineTo(c, d);
    ctx.stroke();
  }
  ctx.font = "12px system-ui";
  ctx.fillStyle = "#4b625a";
  ctx.textAlign = "right";
  for (let tick = Math.round(lo * 5); tick <= 5; tick++) {
    const level = y(tick / 5);
    line(left, level, right, level, "#dbe4df");
    ctx.fillText((tick / 5).toFixed(1), left - 7, level + 4);
  }
  ctx.save();
  ctx.translate(14, (top + bottom) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.fillText(axisTitle, 0, 0);
  ctx.restore();
  ctx.textAlign = "center";
  for (let month = 2; month < 10; month += w < 410 ? 2 : 1) {
    const time = Date.UTC(year, month, 1);
    ctx.fillText(monthLabel.format(time), x(time) + 12, bottom + 23);
  }
  if (dates.includes(selectedDate)) {
    ctx.setLineDash([4, 3]);
    line(x(times[selectedDate]), top, x(times[selectedDate]), bottom, "#a87839");
    ctx.setLineDash([]);
  }
  const datePositions = dates.map((index) => ({index, x: x(times[index])}));
  for (const point of datePositions) line(point.x, bottom, point.x, bottom + 4, "#91a69b");
  for (const {color, shape, radius, values, fallbacks, sharedObservations} of series) {
    const ink = palette.getPropertyValue(color).trim();
    let previous;
    for (const point of datePositions) {
      const value = values[point.index];
      if (!Number.isFinite(value)) {
        previous = undefined;
        continue;
      }
      const py = y(value);
      const shared = sharedObservations?.[point.index];
      if (previous && point.index === previous.index + 1 && !(shared && previous.shared)) {
        line(previous.x, previous.y, point.x, py, ink);
      }
      const fallback = fallbacks?.[point.index];
      const selected = point.index === selectedDate;
      if (!shared) {
        marker(ctx, point.x, py, shape, selected ? radius + 1 : radius,
          selected && series.length === 1 ? "#9c6426" : ink, fallback);
      }
      previous = {...point, y: py, shared};
    }
  }
  chart.datePositions = datePositions;
}

function bindNdviSeries(chart, onDate, redraw) {
  chart.addEventListener("click", (event) => {
    const cursor = event.clientX - chart.getBoundingClientRect().left;
    const points = chart.datePositions;
    if (!points?.length) return;
    const date = points.reduce((best, point) => Math.abs(point.x - cursor) < Math.abs(best.x - cursor) ? point : best);
    onDate(date.index);
  });
  new ResizeObserver(redraw).observe(chart);
}
