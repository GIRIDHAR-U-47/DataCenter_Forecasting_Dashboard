import {fmt, stamp, day} from './format.js';

export const colors = ['#029c89','#8751d5','#d97706','#de426a','#567185','#009cce','#7a9734','#a85632'];
export const blue = '#2b6cf1';
const clamp = (v, low, high) => Math.max(low, Math.min(high, v));
const round = v => Math.round(v * 100) / 100;

// Use monotone cubic segments so the curve passes through the samples and
// stays within their bounds. Null readings break the line.
function path(values, x, y) {
  let d = '';
  let prev = null;
  for (const [i, value] of values.entries()) {
    if (value == null) { prev = null; continue; }
    const a = round(x(i)), b = round(y(value));
    if (prev === null) d += `M${a},${b}`;
    else {
      const tangent = j => {
        const left = values[j-1], right = values[j+1];
        if (left == null || right == null) return 0;
        const rise = y(values[j]) - y(left), fall = y(right) - y(values[j]);
        return rise * fall <= 0 ? 0 : 2 * rise * fall / (rise + fall);
      };
      const dx = (a - prev.x) / 3;
      d += `C${round(prev.x+dx)},${round(prev.y+tangent(i-1)/3)} ${round(a-dx)},${round(b-tangent(i)/3)} ${a},${b}`;
    }
    prev = {x:a, y:b};
  }
  return d;
}

function gradient(id, color, opacity) {
  return `<linearGradient id="${id}" x1="0" x2="0" y1="0" y2="1">
    <stop offset="0" stop-color="${color}" stop-opacity="${opacity}"/>
    <stop offset="1" stop-color="${color}" stop-opacity=".012"/>
  </linearGradient>`;
}

export function spark(values, id, color, title, highlight = values.length-1) {
  const min = Math.min(...values), max = Math.max(...values);
  const x = i => values.length === 1 ? 52 : 4 + i * 96 / (values.length-1);
  const y = v => min === max ? 21 : 36 - 30 * (v-min) / (max-min);
  const line = path(values, x, y);
  return `<svg class="spark" viewBox="0 0 104 46" role="img" aria-label="${title}">
    <title>${title}</title><defs>${gradient(id, color, .2)}</defs>
    <path fill="url(#${id})" d="${line} L100,46 L4,46Z"/>
    <path fill="none" stroke="${color}" stroke-width="2" stroke-linecap="round" d="${line}"/>
    <circle cx="${x(highlight)}" cy="${y(values[highlight])}" r="3" stroke="white" fill="${color}"/>
  </svg>`;
}

function axis(values) {
  const min = Math.min(...values), max = Math.max(...values);
  const step = ((max - min) || Math.max(Math.abs(max)*.1, 1)) / 5;
  const magnitude = 10 ** Math.floor(Math.log10(step));
  const unit = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find(v => v * magnitude >= step) * magnitude;
  const padding = min === max ? 2 : .08;
  const low = Math.floor(min / unit - padding) * unit;
  const high = Math.ceil(max / unit + padding) * unit;
  const digits = Math.max(0, -Math.floor(Math.log10(unit)) + (Number.isInteger(unit/magnitude) ? 0 : 1));
  const labels = Array.from({length: Math.round((high-low)/unit)+1}, (_,i) => {
    const n = low + i * unit;
    return {value:n, label:fmt(Math.abs(n) < unit/1000 ? 0 : n, Math.min(digits, 9))};
  });
  return {low, high, labels};
}

// History and every forecast share the same hourly x scale. Reserve one
// common point at the last observation so the transition is explicit.
export function plot(box, {times, history, models = [], u, digits = 2, historyLabel = 'Recorded'}) {
  const W = box.clientWidth, H = box.clientHeight;
  if (!W || !H) return;
  const origin = history.length - 1;
  const all = history.concat(...models.map(s => s.values)).filter(v => v != null);
  if (!all.length) {
    box.innerHTML = '<p>No recorded values in this window.</p>';
    box.onpointermove = box.onkeydown = null;
    return;
  }
  const {low, high, labels} = axis(all);
  const L = Math.max(...labels.map(t => t.label.length)) * 7 + 13, R = W-12;
  const T = models.length ? 35 : 18, B = H-37;
  const n = times.length-1;
  const x = i => L + (R-L) * (n === 0 ? .5 : i/n);
  const y = v => B - (v-low) / (high-low) * (B-T);
  const id = box.id;
  const grid = labels.map(t => `<text x="${L-12}" y="${y(t.value)+4}" text-anchor="end">${t.label}</text>
    <path d="M${L} ${y(t.value)}H${R}" stroke="#dce4ef" stroke-dasharray="3 4"/>`).join('');
  const count = Math.max(2, Math.floor((R-L) / (n>72 ? 69 : 79)));
  const step = [1,2,3,4,6,8,12,24,48,72,96,168].find(s => s >= n/count);
  const timeLabels = [];
  const ticks = [];
  for (let i=n; i>=0; i-=step) ticks.unshift(i);
  if (x(ticks[0])-L >= 54) ticks.unshift(0);
  for (const [index,i] of ticks.entries()) {
    const label = step >= 24 ? day(times[i]) : times[i].slice(11,16);
    const date = step < 24 && (!index || times[i].slice(0,10) !== times[ticks[index-1]].slice(0,10));
    const tx = clamp(x(i),23,W-23);
    timeLabels.push(`<text x="${tx}" y="${B+19}" text-anchor="middle">${label}${date ? `<tspan x="${tx}" dy="14">${day(times[i])}</tspan>` : ''}</text>`);
  }

  const fills = [], lines = [];
  function series(values, start, color, dash, fillId, width) {
    const line = path(values, i => x(i+start), y);
    if (fillId && values.length > 1 && !values.includes(null)) {
      fills.push(`<path d="${line} L${x(start+values.length-1)},${B} L${x(start)},${B}Z" fill="url(#${fillId})"/>`);
    }
    lines.push(`<path d="${line}" stroke="${color}" stroke-width="${width}" fill="none" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="${dash}"/>`);
    if (values.length === 1 || values.includes(null)) {
      values.forEach((v, i) => {
        if (v != null && values[i-1] == null && values[i+1] == null) {
          lines.push(`<circle cx="${x(i+start)}" cy="${y(v)}" r="3" fill="${color}"/>`);
        }
      });
    }
  }
  if (history.length) series(history, 0, blue, 'none', id+'-past', 2.6);
  for (let i=models.length-1; i>=0; i--) {
    const values = history.length ? [history[origin], ...models[i].values] : models[i].values;
    series(values, Math.max(0, origin), models[i].color, i ? 'none' : '6 5', i ? null : id+'-future', i ? 1.7 : 2.6);
  }
  let marks = '';
  const point = (cx,cy,color) => `<circle cx="${cx}" cy="${cy}" fill="${color}" r="8" opacity=".13"/><circle cx="${cx}" cy="${cy}" fill="${color}" stroke="white" stroke-width="2" r="5"/>`;
  if (models.length && history.length) {
    const cx = x(origin), tx = clamp(cx, L+30, R-35);
    marks = `<path d="M${cx} 27V${B}" stroke="#8799b5" stroke-dasharray="4 4"/>
      <text class="annotation" x="${tx}" y="17" text-anchor="middle">Last reading</text>
      ${point(cx,y(history[origin]),blue)}`;
  }
  if (models.length) {
    const vals = models[0].values;
    const peak = Math.max(...vals), px = x(vals.indexOf(peak)+history.length), py = y(peak);
    if (vals.length > 1 && Math.min(...vals) < peak) {
      const caption = fmt(peak) + ' peak', w = caption.length*6.6 + 14;
      const cx = clamp(px, L+w/2, R-w/2);
      if (px !== x(n)) marks += point(px,py,colors[0]);
      if (!history.length || Math.abs(cx-x(origin)) > w/2+45) {
        marks += `<rect x="${cx-w/2}" y="${py-37}" width="${w}" height="24" rx="6" fill="#ddf6f1"/>
          <text class="annotation" style="fill:#007663" x="${cx}" y="${py-21}" text-anchor="middle">${caption}</text>`;
      }
    }
    marks += point(x(n), y(vals.at(-1)), colors[0]);
  }
  box.innerHTML = `<svg width="${W}" height="${H}" aria-hidden="true">
    <defs>${gradient(id+'-past',blue,.22)}${gradient(id+'-future',colors[0],.18)}</defs>
    ${grid}${timeLabels.join('')}${fills.join('')}${lines.join('')}${marks}<g class="cursor"></g>
    </svg><div class="tooltip" role="status" hidden></div>`;

  const tip = box.querySelector('.tooltip'), cursor = box.querySelector('.cursor');
  let active = Math.max(0, origin);
  function show(i) {
    active = clamp(i,0,n);
    const cx = x(active);
    const rows = active <= origin ? [{label:historyLabel, color:blue, value:history[active]}] :
      models.map(s => ({...s, value:s.values[active-history.length]}));
    cursor.innerHTML = `<path d="M${cx} ${T}V${B}" stroke="#74849b"/>` +
      rows.map(r => r.value == null ? '' : point(cx, y(r.value), r.color)).join('');
    tip.innerHTML = `<time>${stamp(times[active],true)}</time>` + rows.map(r =>
      `<div><i style="background:${r.color}"></i>${r.label}<b>${fmt(r.value,digits)} ${u}</b></div>`).join('');
    tip.hidden = false;
    const left = cx + tip.offsetWidth + 16 > W ? cx-tip.offsetWidth-12 : cx+12;
    tip.style.left = clamp(left, 0, W-tip.offsetWidth) + 'px';
    tip.style.top = '12px';
  }
  function hide() { tip.hidden = true; cursor.innerHTML = ''; }
  box.onpointermove = box.onpointerdown = e => show(Math.round((e.clientX-box.getBoundingClientRect().left-L)*n/(R-L)));
  box.onpointerleave = box.onblur = hide;
  box.onkeydown = e => {
    if (e.key === 'Escape') hide();
    if (['ArrowLeft','ArrowRight','Home','End'].includes(e.key)) {
      e.preventDefault();
      show(({ArrowLeft:active-1, ArrowRight:active+1, Home:0, End:n})[e.key]);
    }
  };
}
