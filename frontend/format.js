const icons = {
  grid: '<rect x="3" y="3" width="7" height="7" rx="1.4"/><rect x="14" y="3" width="7" height="7" rx="1.4"/><rect x="3" y="14" width="7" height="7" rx="1.4"/><rect x="14" y="14" width="7" height="7" rx="1.4"/>',
  layers: '<path d="M12 3 2 8l10 5 10-5zM2 12l10 5 10-5M2 16l10 5 10-5"/>',
  activity: '<path d="M2 12h5l3-9 4 18 3-9h5"/>',
  book: '<path d="M12 6C9 4 5 4 2 5v14c4-1 7-1 10 1 3-2 6-2 10-1V5c-4-1-7-1-10 1v14"/>',
  help: '<circle cx="12" cy="12" r="9.5"/><path d="M9 9a3 3 0 1 1 4 2.9q-1 .4-1 1.6M12 17h.01"/>',
  info: '<circle cx="12" cy="12" r="9.5"/><path d="M12 11v5.5M12 7.5h.01"/>',
  upload: '<path d="M12 16V3m-5 5 5-5 5 5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/>',
  download: '<path d="M12 3v13m-5-5 5 5 5-5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/>',
  database: '<ellipse cx="12" cy="6" rx="8" ry="3"/><path d="M4 6v12a8 3 0 0 0 16 0V6M4 12a8 3 0 0 0 16 0"/>',
  clock: '<circle cx="12" cy="12" r="9.3"/><path d="M12 6v6l4 2"/>',
  bolt: '<path d="M13 2 4 14h7l-1 8 10-13h-8z"/>',
  up: '<path d="m3 17 6-6 4 4 8-9m-6 0h6v6"/>',
  down: '<path d="m3 7 6 6 4-4 8 9m-6 0h6v-6"/>',
  peak: '<path d="m2 19 7-14 5 10 3-6 5 10zM7 10l2 1 2-1"/>',
  bars: '<path d="M5 19v-7m7 7V4m7 15V8" stroke-width="3"/>',
  chevron: '<path d="m6 9 6 6 6-6"/>',
  compare: '<path d="M4 7h16l-4-4m4 14H4l4 4"/>',
  chip: '<rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"/>',
  thermo: '<path d="M9 13.3V5a3 3 0 1 1 6 0v8.3a5 5 0 1 1-6 0ZM12 9v8"/><circle cx="12" cy="17" r="1.4"/>',
  wind: '<path d="M2 8h9a2.5 2.5 0 1 0-2.5-2.5M4 12h15a2.5 2.5 0 1 0-2.5-2.5M2 16h10a2.5 2.5 0 1 1-2.5 2.5"/>',
  fan: '<circle cx="12" cy="12" r="2"/><path d="M10 11C4 5 10 1 15 3c2 1-2 4-2 7m1 1c8-2 9 5 5 8-1.6 1.2-2-3-6-5m-2 0c-2 8-9 5-9 0 0-2 4 0 8-2"/>',
  drop: '<path d="M12 2c-1 5-7 8-7 13a7 7 0 0 0 14 0c0-5-6-8-7-13z"/>',
  arrow: '<path d="M4 12h16m-6-6 6 6-6 6"/>',
  table: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 9h18M3 14h18M10 9v11"/>',
  close: '<path d="m6 6 12 12M6 18 18 6"/>',
};
export const icon = name => `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${icons[name]}</svg>`;
export const $ = id => document.getElementById(id);
export const fmt = (v, digits = 2) => v == null ? '—' : v.toLocaleString('en-US', {minimumFractionDigits: digits, maximumFractionDigits: digits});
export const signed = (v, digits) => (v > 0 ? '+' : '') + fmt(v, digits);
export const avg = values => values.reduce((a, b) => a + b, 0) / values.length;
export const hours = h => h === 1 ? '1 hour' : h + ' hours';
export const duration = h => h === 168 ? '7 days' : hours(h);
export const unit = (u = 'units') => `<span class="unit">${u}</span>`;
export const stamp = (s, year = false) => `${day(s)}${year ? ' ' + s.slice(0,4) : ''}, ${s.slice(11,16)}`;
// Source timestamps have no timezone. Never convert them to the browser timezone.
export const day = s => +s.slice(8,10) + ' ' + 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(' ')[+s.slice(5,7)-1];
export const modelName = key => ({
  GA: 'GA hybrid', DE: 'DE hybrid', GWO: 'GWO hybrid', PSO: 'PSO hybrid', HHO_variant: 'HHO variant',
  HybridUnoptimized: 'Untuned hybrid', SeasonalNaive: 'Seasonal naive', GA_seed2027: 'GA seed 2027',
  GA_seed2028: 'GA seed 2028', NoAttention: 'No attention', NoBiLSTM: 'No BiLSTM', NoTCN: 'No TCN', NoSensors: 'No sensors',
})[key] || key;
export const modelKey = name => ({
  TCNBiLSTMAttention: 'HybridUnoptimized', HHO: 'HHO_variant',
  full_seed2027: 'GA_seed2027', full_seed2028: 'GA_seed2028', no_tcn: 'NoTCN',
  no_bilstm: 'NoBiLSTM', no_attention: 'NoAttention', no_sensors: 'NoSensors',
})[name] || name;

// Scale fractions for the display only. Forecast inputs keep their original units.
export const readings = {
  total_power: ['Facility power', 'units', 'Total electrical power drawn by the data center. The source does not specify the physical unit.', 'bolt'],
  pod1_server_utilization_fraction: ['Server utilization', '%', 'Share of server capacity in use.', 'chip', 100],
  pod1_server_chip_temperature: ['Chip temperature', '°C', 'Temperature measured at the server chip.', 'thermo'],
  pod1_supply_temperature: ['Supply air', '°C', 'Temperature of air delivered to the servers.', 'wind'],
  pod1_exhaust_temperature: ['Exhaust air', '°C', 'Temperature of air leaving the servers.', 'thermo'],
  pod1_server_fan_speed_average: ['Server fan speed', 'RPM', 'Average number of rotations per minute across server fans.', 'fan'],
  pod1_supply_setpoint: ['Supply setpoint', '°C', 'Target temperature for incoming cooling air.', 'thermo'],
  pod1_supply_relative_humidity_fraction: ['Supply humidity', '% RH', 'Relative humidity of incoming air.', 'drop', 100],
  pod1_supply_dew_point: ['Supply dew point', '°C', 'Temperature at which moisture in incoming air would condense.', 'drop'],
  pod1_cooler_supply_fan_speed: ['Supply fan speed', '%', 'Cooler supply fan speed as a percentage of its normalized scale.', 'fan', 100],
  pod1_cooler_exhaust_fan_speed: ['Exhaust fan speed', '%', 'Cooler exhaust fan speed as a percentage of its normalized scale.', 'fan', 100],
  pod1_cooler_water_use: ['Cooling water use', 'units', 'Water used by the cooler. The source does not specify the unit.', 'drop'],
  pod1_exhaust_relative_humidity_fraction: ['Exhaust humidity', '% RH', 'Relative humidity of outgoing air.', 'drop', 100],
  pod1_exhaust_dew_point: ['Exhaust dew point', '°C', 'Temperature at which moisture in outgoing air would condense.', 'drop'],
  ambient_temperature_reported_c: ['Ambient air', '°C', 'Air temperature around the facility.', 'thermo'],
  ambient_specific_humidity_reported: ['Specific humidity', 'units', 'Moisture content of ambient air. The source does not specify the unit.', 'drop'],
};
export function reading(key, data) {
  const [name, u, description, symbol, factor = 1] = readings[key];
  const digits = u === 'RPM' ? 0 : u === 'units' || key.includes('utilization') ? 2 : 1;
  const scale = value => value == null ? null : value * factor;
  const value = n => n == null ? '—' : fmt(scale(n), digits);
  return {name, u, description, symbol, digits, series: data.series.map(scale),
    latest: value(data.latest), min: value(data.min), max: value(data.max), mean: value(data.mean)};
}

export function featureName(key) {
  if (readings[key]) return readings[key][0];
  if (key === 'target_z') return 'Recorded facility power';
  if (key === 'power_diff_lag1_vs_lag25') return 'Change in power over 24 hours';
  const [, kind, h] = key.match(/^power_(lag|roll_mean|roll_std)_(\d+)$/) || [];
  if (kind === 'lag') return 'Power ' + hours(+h) + ' earlier';
  if (kind) return (kind === 'roll_mean' ? 'Average power' : 'Power standard deviation') + ' over the previous ' + hours(+h);
  if (key === 'is_weekend') return 'Weekend indicator';
  const [cycle, part] = key.split('_');
  return ({hour:'Hour of day', weekday:'Day of week', dayofyear:'Day of year'})[cycle] + (part === 'cos' ? ' (cosine)' : ' (sine)');
}
