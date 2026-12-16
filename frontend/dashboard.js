import { $, icon, fmt, signed, avg, hours, duration, unit, stamp, modelName, modelKey, readings, reading, featureName } from './format.js';
import { blue, colors, plot, spark } from './charts.js';

const pages = {forecast:'Data center power forecast', models:'Model comparison', sensors:'Facility sensors', research:'Research & explainability'};
const state = {
  page:'forecast', model:'GA', overlays:[], horizon:168, sensor:'pod1_supply_temperature',
  file:null, data:null, study:null, schema:null, expanded:false, sort:'MAE', ascending:true,
};
const series = key => state.data.models[key].forecast.slice(0,state.horizon);
const selected = () => [state.model,...state.overlays];
const option = (value, label) => `<option value="${value}">${label}</option>`;
const allKeys = () => Object.keys(state.data.models);
const forecasts = () => selected().map((key,i) => ({label:modelName(key), values:series(key), color:colors[i]}));
function families() {
  const groups = {};
  for (const key of ['GA',...allKeys().filter(k => k !== 'GA')]) {
    const category = state.data.models[key].meta.category;
    (groups[category] ??= []).push(key);
  }
  return Object.entries(groups);
}

for (const el of document.querySelectorAll('[data-icon]')) el.outerHTML = icon(el.dataset.icon);
async function fetchData(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === 'string' ? error.detail : 'Could not load data. Check the file and the local forecast service.');
  }
  return response.json();
}

async function init() {
  try {
    [state.data, state.schema, state.study] = await Promise.all(
      ['/api/dashboard','/api/schema','/api/analytics'].map(url => fetchData(url)));
    $('model-count').textContent = allKeys().length;
    $('primary-model').innerHTML = families().map(([group, keys]) =>
      `<optgroup label="${group}">${keys.map(k => option(k,modelName(k))).join('')}</optgroup>`).join('');
    $('model-family').innerHTML = option('','All families') + families().map(([g]) => option(g,g)).join('');
    const groups = new Set(Object.values(state.data.telemetry.sensors).map(s => s.group));
    $('sensor-group').innerHTML = option('', 'All readings') + [...groups].map(g => option(g, g === 'Power Target' ? 'Power' : g)).join('');
    const choices = state.schema.forecast_lengths.map(h => option(h, hours(h))).join('');
    $('model-horizon').innerHTML = $('bench-horizon').innerHTML = choices;
    $('bench-horizon').value = 168;
    $('fi-horizon').innerHTML = option('1_to_168','All 168 hours') + choices;
    $('loading').hidden = true;
    $('workspace').hidden = false;
    navigate();
    window.addEventListener('hashchange', navigate);
    const resize = new ResizeObserver(() => {
      if (state.page === 'forecast') drawPower();
      if (state.page === 'sensors') drawSensor();
    });
    resize.observe($('main-chart'));
    resize.observe($('sensor-chart'));
  } catch (err) {
    $('workspace').hidden = true;
    $('loading').hidden = false;
    $('loading').textContent = 'Unable to start the dashboard. ' + err.message;
    const retry = document.createElement('button');
    retry.className = 'button'; retry.textContent = 'Retry'; retry.onclick = () => location.reload();
    $('loading').append(retry);
    console.error(err);
  }
}

function navigate() {
  const hash = location.hash.slice(1);
  state.page = Object.hasOwn(pages, hash) ? hash : 'forecast';
  for (const key of Object.keys(pages)) {
    $(key).hidden = state.page !== key;
    const link = document.querySelector(`nav a[href="#${key}"]`);
    if (state.page === key) link.setAttribute('aria-current','page');
    else link.removeAttribute('aria-current');
  }
  $('page-heading').textContent = pages[state.page];
  document.title = pages[state.page] + ' · PowerScope';
  render();
  window.scrollTo(0,0);
}
function render() {
  const {data, file, page} = state;
  const study = page === 'research';
  document.querySelector('.actions').hidden = study;
  $('context').innerHTML = study ? `<span>${icon('book')}2019–2020 study</span><span>Historical evaluation</span>` :
    `<span>${icon('database')}<b id="filename"></b></span>
    <span>${icon('clock')}Last reading ${stamp(data.history.at(-1).timestamp,true)}</span>
    ${file ? '<button id="reset-sample-btn" class="text-link">Use sample</button>' : ''}`;
  if (!study) {
    $('filename').textContent = file || 'Sample data';
    if (file) $('reset-sample-btn').onclick = resetSample;
  }
  const warnings = [];
  if (data.telemetry.missing_sensor_values) warnings.push(`${data.telemetry.missing_sensor_values} missing sensor values in the input. The models use earlier readings for up to 6 hours, then training medians. Sensor charts show gaps.`);
  if (Object.values(data.models).some(model => model.forecast.some(v => v < 0))) {
    warnings.push('Some models predicted negative power. Review the input scale before using these results. Values are shown as calculated.');
  }
  $('notice').hidden = study || !warnings.length;
  $('notice').textContent = warnings.join(' ');
  ({forecast:renderForecast, models:renderModels, sensors:renderSensors, research:renderResearch})[page]();
}

function setModel(key) {
  state.model = key;
  state.overlays = state.overlays.filter(m => m !== key);
  if (state.page !== 'forecast') location.hash = 'forecast';
  else renderForecast();
}
function setHorizon(h) {
  state.horizon = +h;
  if (state.page === 'models') renderModels();
  else renderForecast();
}
function change(value, base, label) {
  if (!base) return 'Compared with zero power';
  const pct = (value/base - 1)*100;
  return `<span class="change ${pct < 0 ? 'down':''}">${pct ? icon(pct > 0 ? 'up':'down') : ''}${signed(pct)}%</span> vs ${label}`;
}

function renderKpis() {
  const {history,forecast_timestamps:times} = state.data;
  const values = series(state.model), last = history.at(-1).total_power;
  const peak = Math.max(...values), peakIndex = values.indexOf(peak);
  const next = state.data.models[state.model].forecast.slice(0,24);
  const means = values.map((_,i) => avg(values.slice(0,i+1)));
  const cards = [
    ['bolt','Latest power',last,change(last,history.at(-25).total_power,'24h ago'),blue,'#e9f1ff',
      history.slice(-24).map(r => r.total_power),'Recorded power over the last 24 hours'],
    ['up','Next hour',values[0],change(values[0],last,'latest'),colors[0],'#dcf8f1',next,'Forecast over the next 24 hours',0],
    ['peak','Forecast peak',peak,`${icon('clock')}${stamp(times[peakIndex])}`,'#8852dc','#f1ebff',values,
      'Highest power in the next '+duration(state.horizon),peakIndex],
    ['bars','Forecast average',avg(values),'Over the next '+duration(state.horizon),'#e58926','#fff2df',means,
      'Running average over the next '+duration(state.horizon)],
  ];
  $('kpis').innerHTML = cards.map(([symbol,label,value,detail,color,tint,points,title,highlight],i) =>
    `<article class="card kpi" style="--accent:${color};--tint:${tint}">
      <div class="kpi-label"><span class="tile">${icon(symbol)}</span>${label}</div>
      <div class="kpi-value">${fmt(value)} ${unit()}</div>
      <div class="kpi-caption">${detail}</div>
      ${points.length > 1 && fmt(value).length < 8 ? spark(points,'kpi'+i,color,title,highlight) : ''}
    </article>`).join('');
}

function renderForecast() {
  const {model, horizon, data} = state;
  $('primary-model').value = model;
  $('model-label').textContent = modelName(model);
  $('compare-btn').querySelector('span').textContent = 'Compare' + (state.overlays.length ? ' ('+state.overlays.length+')' : '');
  renderKpis();
  $('main-legend').innerHTML = ($('history-window').value !== '0' ? `<span><i class="key" style="--color:${blue}"></i>Recorded</span>` : '') +
    forecasts().map((s,i) => `<span><i class="key ${i ? '' : 'future'}" style="--color:${s.color}"></i>${state.overlays.length ? s.label : 'Forecast'}</span>`).join('');
  $('horizon-select').innerHTML = state.schema.forecast_lengths.map(h =>
    `<button data-h="${h}" aria-pressed="${h===horizon}" title="Next ${hours(h)}">${h===168 ? '7d' : h+'h'}</button>`).join('');
  $('lead-strip').innerHTML = state.schema.forecast_lengths.map(h =>
    `<button class="lead" data-h="${h}" aria-pressed="${h===horizon}">
      <span>In ${duration(h)}</span><b>${fmt(data.models[model].exact_lead_forecast[h])} ${unit()}</b>
      <span>${stamp(data.forecast_timestamps[h-1])}</span>
    </button>`).join('');
  $('readings').innerHTML = Object.keys(readings).slice(1,6).map(key => {
    const s = reading(key, data.telemetry.sensors[key]);
    return `<button class="reading" data-sensor="${key}">${icon(s.symbol)}${s.name}<strong>${s.latest} ${unit(s.u)}</strong></button>`;
  }).join('');
  drawPower();
  $('overlay-table').hidden = !state.overlays.length;
  if (state.overlays.length) {
    $('overlay-table').innerHTML = `<div class="row"><h2>Compared forecasts · ${duration(horizon)}</h2>
      <button id="clear-overlays" class="text-link">Clear comparison</button></div>
      <p>Forecasts and historical mean absolute error (MAE) use source power units. Lower error is better.</p>
      <div class="table-scroll">${modelTable(selected())}</div>`;
    $('clear-overlays').onclick = () => { state.overlays = []; renderForecast(); };
  }
}
function drawPower() {
  const {data,horizon} = state;
  const count = +$('history-window').value;
  const history = count ? data.history.slice(-count) : [];
  plot($('main-chart'), {
    times:history.map(r => r.timestamp).concat(data.forecast_timestamps.slice(0,horizon)),
    history:history.map(r => r.total_power), models:forecasts(), u:'units',
  });
}

function table(headers, rows) {
  return `<table><thead><tr>${headers.map(h => '<th scope="col">'+h+'</th>').join('')}</tr></thead>
    <tbody>${rows.map(row => '<tr>'+row.map(cell => '<td>'+cell+'</td>').join('')+'</tr>').join('')}</tbody></table>`;
}
const modelLink = key => `<button class="text-link" data-model="${key}" title="Show forecast for ${modelName(key)}">${modelName(key)}</button>`;
function modelTable(keys) {
  const h = state.horizon;
  const headings = h === 1 ? ['Next hour'] : ['Next hour','At '+hours(h),'Peak','Average'];
  return table(['Model',...headings,'7d validation MAE','7d test MAE'],
    keys.map(key => {
      const values = series(key);
      const numbers = h === 1 ? values : [values[0], values.at(-1), Math.max(...values), avg(values)];
      const metric = split => {
        const scores = state.study.horizon_metrics.find(row => modelKey(row.model) === key && row.split === split && row.horizon_hours === 168 && row.evaluation === 'cumulative');
        const other = state.study.ablation.find(r => modelKey(r.model) === key);
        return fmt(scores?.MAE ?? other?.[split + '_MAE']);
      };
      return [modelLink(key)+`<small>${state.data.models[key].meta.category}</small>`,
        ...numbers.map(n => fmt(n)), metric('validation'), metric('test')];
    }));
}
function renderModels() {
  const group = $('model-family').value;
  const keys = families().filter(([g]) => !group || group === g).flatMap(([,keys]) => keys);
  $('model-horizon').value = state.horizon;
  const best = state.study.horizon_selection.find(r => r.horizon_hours === state.horizon && r.evaluation === 'cumulative');
  $('model-note').innerHTML = `Showing ${keys.length} of ${allKeys().length} models. Select a name to view its forecast. Power and mean absolute error (MAE) use source units.
    <br>For ${hours(state.horizon)}, ${modelLink(modelKey(best.validation_selected_model))} had the lowest validation error at ${fmt(best.validation_MAE)} units. The last two columns always cover 7 days.`;
  $('all-models').innerHTML = modelTable(keys);
}

function sensor() {
  return reading(state.sensor, state.data.telemetry.sensors[state.sensor]);
}
function renderSensors() {
  const s = sensor();
  $('sensor-name').textContent = s.name + ' ('+s.u+')';
  $('sensor-description').textContent = s.description;
  $('sensor-stats').innerHTML = [['Latest',s.latest],['Minimum',s.min],['Average',s.mean],['Maximum',s.max]]
    .map(([key,val]) => `<div><small>${key}</small><b>${val} ${unit(s.u)}</b></div>`).join('');
  drawSensor();
  const filter = $('sensor-group').value;
  const data = state.data.telemetry.sensors;
  const keys = Object.keys(readings).filter(key => !filter || data[key].group === filter);
  $('sensor-list').innerHTML = table(['Reading','Latest','Minimum','Average','Maximum','Unit','What it measures'],
    keys.map(key => {
      const r = reading(key,data[key]);
      return [`<button class="text-link" data-sensor="${key}" aria-pressed="${key===state.sensor}">${icon(r.symbol)}${r.name}</button>`,
        r.latest,r.min,r.mean,r.max,r.u,`<div class="description">${r.description}</div>`];
    }));
}
function drawSensor() {
  const s = sensor();
  plot($('sensor-chart'), {times:state.data.telemetry.timestamps, history:s.series, u:s.u, digits:s.digits, historyLabel:s.name});
}

const metricHeaders = ['MAE','RMSE','WAPE %','sMAPE %','R²'];
const metricKeys = ['MAE','RMSE','WAPE_pct','sMAPE_pct','R2'];
const metricCells = r => metricKeys.map(k => fmt(r[k],k==='R2'?3:2));
function renderBenchmark() {
  const split = $('bench-split').value, evaluation = $('bench-eval').value, h = +$('bench-horizon').value;
  const matches = r => r.evaluation === evaluation && r.horizon_hours === h;
  const rows = state.study.horizon_metrics.filter(r => r.split === split && matches(r));
  const best = state.study.horizon_selection.find(matches);
  $('selection-note').textContent = `${best.validation_selected_model} had the lowest validation MAE at ${hours(h)}. The table covers ${rows.length} benchmark models. MAE and RMSE are in power units. R² has no unit.`;
  rows.sort((a,b) => (a[state.sort]-b[state.sort]) * (state.ascending ? 1 : -1));
  const headers = metricHeaders.map((name,i) => {
    const key = metricKeys[i];
    return `<button data-sort="${key}">${name} ${state.sort===key ? (state.ascending?'↑':'↓'):'↕'}</button>`;
  });
  const max = Math.max(...rows.map(r => r.MAE));
  $('benchmark').innerHTML = table(['Model',...headers,'Start times','Predictions'],
    rows.map(r => {
      const metrics = metricCells(r);
      metrics[0] = `<span class="score" style="--length:${100*r.MAE/max}%">${metrics[0]}</span>`;
      return [modelLink(modelKey(r.model)), ...metrics, fmt(r.origins,0),fmt(r.evaluated_points,0)];
    }));
}
function renderDrivers() {
  const rows = state.study.feature_importance.filter(r => r.split === $('fi-split').value && String(r.lead_hours) === $('fi-horizon').value)
    .sort((a,b) => b.mean_delta_MAE - a.mean_delta_MAE);
  const max = Math.max(...rows.map(r => Math.abs(r.mean_delta_MAE)));
  $('drivers').innerHTML = rows.slice(0,state.expanded ? rows.length : 5).map(r => {
    const value = r.mean_delta_MAE;
    return `<div class="driver">
      <span>${featureName(r.feature)}</span>
      <div class="track"><div style="width:${Math.abs(value)*100/max}%;background:${value<0?'#db8837':blue}"></div></div>
      <b>${signed(value,3)} ± ${fmt(r.sd_over_repeats,3)} ${unit()}</b></div>`;
  }).join('') + '<p>Change in MAE ± standard deviation across repeated tests, in power units.</p>';
  $('show-drivers').textContent = state.expanded ? 'Show top five' : 'Show all '+rows.length+' inputs';
}
function details(title, note, headers, rows) {
  return `<details class="card table-card"><summary>${title}</summary><p>${note}</p>
    <div class="table-scroll">${table(headers,rows)}</div></details>`;
}
function renderResearch() {
  renderBenchmark();
  renderDrivers();
  const {ablation, seed_stability, horizon_selection, feature_dictionary} = state.study;
  $('research-tables').innerHTML =
    details('Model selection by horizon','The study chose the lowest validation MAE. Test MAE measures error on separate data. Both use power units.',
      ['Horizon','Hours scored','Selected model','Validation MAE','Test MAE'],
      horizon_selection.map(r => [hours(r.horizon_hours),r.evaluation==='cumulative'?'All':'Last only',modelLink(modelKey(r.validation_selected_model)),fmt(r.validation_MAE,3),fmt(r.its_heldout_test_MAE,3)])) +
    details('Model components and ablation','Compare the full GA hybrid with variations over 168 hours. A positive difference means more test error than the GA hybrid. All errors use power units.',
      ['Variant','Configuration','Validation MAE','Test MAE','Difference vs GA','Parameters'],
      ablation.map(r => [modelLink(modelKey(r.model)),r.description,fmt(r.validation_MAE,3),fmt(r.test_MAE,3),signed(r.delta_test_MAE_vs_GA,3),fmt(r.parameters,0)])) +
    details('Training stability','The seed sets the random starting point for training. Compare 168-hour scores across three runs. MAE and RMSE use power units.',
      ['Model','Seed','Data',...metricHeaders],
      seed_stability.map(r => [modelLink(modelKey(r.model)),r.seed,r.split,...metricCells(r)]))+
    details('All 32 model inputs','Sensor values and power history are standardized using training data. The units below describe raw inputs. Calendar cycles run from −1 to 1 and the weekend flag is 0 or 1.',
      ['Input','Source unit','Field','Source','When available'],
      feature_dictionary.map(r => {
        const key = r.feature, calendar = r.group === 'deterministic_calendar';
        const u = calendar ? 'Unitless' : readings[key]?.[4] === 100 ? 'Fraction (0–1)' : readings[key]?.[1] || 'Power units';
        return [featureName(key),u,'<code>'+key+'</code>',r.source.split(';')[0],calendar?'Known in advance':r.group==='causal_target_history'?'Before this hour':'History only'];
      }));
}

function modal(title, body, wide = false) {
  $('modal-title').textContent = title;
  $('modal-body').innerHTML = body;
  $('modal').classList.toggle('wide',wide);
  $('modal').showModal();
  $('modal-body').scrollTop = 0;
}
const glossary = items => '<dl>'+items.map(([term,meaning]) => `<dt>${term}</dt><dd>${meaning}</dd>`).join('')+'</dl>';
function showGuide() {
  modal('Units & values', `
    <h3>Reading the forecast</h3>
    ${glossary([
      ['Power units','The source records total facility power without a verified physical unit. Power, forecasts and power errors use this same scale. No conversion to kW or MW is assumed.'],
      ['Latest power','The last recorded hour. Its percentage change compares it with the reading 24 hours earlier.'],
      ['Next hour','Predicted power one hour after the latest reading. The percentage compares it with that reading.'],
      ['Forecast peak','The highest predicted power in the selected period and the first time it occurs.'],
      ['Forecast average','The mean of the hourly power predictions in the selected period.'],
      ['Horizon','How far ahead the model predicts. h means hours and d means days. The six horizon values each show the prediction at that exact hour.'],
      ['History','The amount of past data shown in the chart. Models use 336 hours of input to build 168 hours of features. Times use the source clock. Its timezone is unspecified.'],
    ])}
    <h3>Facility sensors</h3>
    ${glossary([
      ['°C','Degrees Celsius for air, chip, setpoint and dew point temperatures.'],
      ['%','Percent of capacity for server utilization or percent of the normalized speed for cooler fans. An input fraction of 0.25 displays as 25%.'],
      ['% RH','Relative humidity as a percentage of the moisture air can hold at its current temperature.'],
      ['RPM','Revolutions per minute of the server fans.'],
      ['Source units','Cooling water use and ambient specific humidity each keep their original, unverified scale. These are separate measurements.'],
    ])}
    <h3>Model accuracy</h3>
    ${glossary([
      ['MAE','Mean absolute error. The average size of a miss in power units. Lower is better.'],
      ['RMSE','Root mean square error. It gives larger misses more weight and uses power units. Lower is better.'],
      ['WAPE','Weighted absolute percentage error. Total absolute error divided by total absolute measured power, expressed as a percentage.'],
      ['sMAPE','Symmetric mean absolute percentage error. Each miss is compared with the average magnitude of its measured and predicted values.'],
      ['R²','A unitless score. 1 means a perfect fit, 0 matches a constant mean prediction and a negative score is worse than that mean.'],
      ['Start times','Number of times the study began a forecast. The predictions column counts the individual hours scored across those forecasts.'],
    ])}
    <p>These models were evaluated on 2019–2020 data. This dashboard has no live meter connection. Predictions for current operating conditions are unvalidated.</p>`);
}

function compare() {
  const presets = {Recommended:['GA','Persistence','XGBoost'], Optimizers:['GA','DE','PSO','GWO','HHO_variant'],
    Neural:['RNN','TCN','Transformer','LSTM','BiLSTM','GRU'], Ablations:['GA','NoTCN','NoBiLSTM','NoAttention','NoSensors'], Clear:[]};
  modal('Compare models',`
    <p>${modelName(state.model)} is the primary forecast. Choose up to seven additional lines. The HHO variant matches the GA hybrid’s settings and predictions.</p>
    <div class="controls presets">${Object.keys(presets).map(p => `<button class="button" data-preset="${p}">${p}</button>`).join('')}</div>
    ${families().map(([group,keys]) => `<fieldset><legend>${group}</legend><div class="choices">${keys.map(k =>
      `<label><input type="checkbox" value="${k}"><span>${modelName(k)}<small>${state.data.models[k].meta.desc}</small></span></label>`).join('')}</div></fieldset>`).join('')}
    <div class="row modal-action"><span id="selected-count"></span><button class="button primary" id="apply">Apply comparison</button></div>`, true);
  const boxes = [...$('modal-body').querySelectorAll('input')];
  function sync(keys) {
    const chosen = new Set([state.model,...keys]);
    for (const box of boxes) {
      box.checked = chosen.has(box.value);
      box.disabled = box.value === state.model || (!box.checked && chosen.size >= colors.length);
    }
    $('selected-count').textContent = chosen.size + ' of 8 chart lines selected';
  }
  const checked = () => boxes.filter(b => b.checked).map(b => b.value);
  sync(state.overlays);
  boxes.forEach(b => b.onchange = () => sync(checked()));
  document.querySelectorAll('[data-preset]').forEach(b => b.onclick = () => sync(presets[b.dataset.preset]));
  $('apply').onclick = () => {
    state.overlays = checked().filter(k => k !== state.model);
    $('modal').close();
    renderForecast();
  };
}

function hourly() {
  modal('Hourly forecast',`
    <p>Power in source units over the next ${hours(state.horizon)}. Times follow the source clock.</p>
    <div class="table-scroll">${table(['Timestamp','Hours ahead',...selected().map(modelName)],
      state.data.forecast_timestamps.slice(0,state.horizon).map((t,i) =>
        [stamp(t,true), i+1,...selected().map(k => fmt(state.data.models[k].forecast[i]))]))}</div>`, true);
}
function exportForecast() {
  const keys = state.page === 'models' ? allKeys() : selected();
  const lines = [['timestamp','hours_ahead',...keys.map(k => k+'_power_source_units')]];
  state.data.forecast_timestamps.slice(0,state.horizon).forEach((t,i) => {
    lines.push([t,i+1,...keys.map(k => state.data.models[k].forecast[i])]);
  });
  const url = URL.createObjectURL(new Blob([lines.map(row => row.join(',')).join('\r\n')],{type:'text/csv'}));
  const a = document.createElement('a');
  a.href = url;
  a.download = `forecast-${state.page==='models'?'all-models':state.model}-${state.horizon}h.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function importCsv() {
  modal('Import hourly readings',`
    <p>Use at least 336 consecutive hourly readings (14 days) with timestamps, total power and all 15 sensor columns. Use the same units and column names as the sample.</p>
    <a class="text-link" href="/api/sample.csv" download>${icon('download')}Download sample CSV</a>
    <p>Use local timestamps without a timezone. Enter utilization, relative humidity and cooler fan speeds as fractions from 0 to 1. Power must be present and nonnegative.</p>
    <form id="import-form">
      <label>Hourly CSV file<input type="file" accept=".csv,text/csv" id="csv-upload" required></label>
      <p class="warning" role="alert" id="file-error" hidden></p>
      <button class="button primary" id="run-btn">Run all ${allKeys().length} models</button>
    </form>`);
  const dialog = $('modal');
  const abort = new AbortController();
  dialog.addEventListener('close', () => abort.abort(), {once:true});
  $('import-form').onsubmit = async e => {
    e.preventDefault();
    const file = $('csv-upload').files[0], submit = $('run-btn');
    $('file-error').hidden = true;
    submit.disabled = $('csv-upload').disabled = true;
    submit.textContent = 'Running forecasts…';
    try {
      const data = await fetchData('/api/dashboard', {method:'POST',headers:{'Content-Type':'text/csv'},body:file,signal:abort.signal});
      if (abort.signal.aborted) return;
      state.data = data;
      state.file = file.name;
      dialog.close();
      render();
    } catch (err) {
      if (abort.signal.aborted) return;
      $('file-error').hidden = false;
      $('file-error').textContent = err.message;
      submit.disabled = $('csv-upload').disabled = false;
      submit.textContent = 'Run all ' + allKeys().length + ' models';
    }
  };
}
async function resetSample() {
  const trigger = $('reset-sample-btn');
  trigger.disabled = true;
  try {
    state.data = await fetchData('/api/dashboard');
    state.file = null;
    render();
  } catch (err) {
    trigger.disabled = false;
    $('notice').hidden = false;
    $('notice').textContent = err.message;
  }
}

$('close').onclick = () => $('modal').close();
$('modal').onclick = e => { if (e.target === $('modal')) $('modal').close(); };
$('upload-btn').onclick = importCsv;
$('export-btn').onclick = exportForecast;
$('hourly-btn').onclick = hourly;
$('compare-btn').onclick = compare;
$('primary-model').onchange = e => setModel(e.target.value);
$('model-family').onchange = renderModels;
$('model-horizon').onchange = e => setHorizon(e.target.value);
$('history-window').onchange = renderForecast;
$('sensor-group').onchange = e => {
  state.sensor = Object.keys(readings).find(k => !e.target.value || state.data.telemetry.sensors[k].group === e.target.value);
  renderSensors();
};
$('show-drivers').onclick = () => { state.expanded = !state.expanded; renderDrivers(); };
for (const id of ['bench-split','bench-horizon','bench-eval']) $(id).onchange = renderBenchmark;
for (const id of ['fi-split','fi-horizon']) $(id).onchange = renderDrivers;
document.addEventListener('click', e => {
  const control = e.target.closest('button');
  if (!control) return;
  const {h,model,guide,sensor,sort} = control.dataset;
  if (guide !== undefined) showGuide();
  if (h) {
    const parent = control.parentElement;
    setHorizon(h);
    parent.querySelector('[aria-pressed=true]')?.focus({preventScroll:true});
  }
  if (model) setModel(model);
  if (sensor) {
    state.sensor = sensor;
    if (state.page !== 'sensors') {
      $('sensor-group').value = '';
      location.hash = 'sensors';
    } else {
      renderSensors();
      $('sensor-name').scrollIntoView({block:'center'});
    }
  }
  if (sort) {
    state.ascending = state.sort === sort ? !state.ascending : sort !== 'R2';
    state.sort = sort;
    renderBenchmark();
  }
});
init();
