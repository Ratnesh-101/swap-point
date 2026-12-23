'use strict';

const DATA_FILES = {
  summary: './data/summary.json',
  calibration: './data/calibration.json',
  grid: './data/grid.json',
  slow: './data/slow.json',
  captain: './data/captain.json'
};

const SLOW_MIN_BALLS = 10;
const SLOW_SR_LIMIT = 120;

const state = {
  data: null,
  currentMatch: 0,
  resultRendered: false
};

function onReady() {
  init().catch(function (err) {
    showFatal(err);
  });
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', onReady);
} else {
  onReady();
}

async function init() {
  let data;
  try {
    data = await loadAllData();
  } catch (err) {
    showFatal(err);
    return;
  }

  const problems = findDataProblems(data);
  if (problems.length > 0) {
    showFatal(new Error(problems.join(' ')));
    return;
  }

  state.data = data;

  try {
    renderCaptain(data);
    renderCalcSection(data);
    renderAudit(data);
    renderCoach(data);
    wirePrintButton();
  } catch (err) {
    showFatal(new Error('The data loaded, but rendering failed: ' + err.message));
  }
}

async function fetchJson(url) {
  let res;
  try {
    res = await fetch(url);
  } catch (err) {
    throw new Error(url + ' could not be fetched (' + err.message + ').');
  }
  if (!res.ok) {
    throw new Error(url + ' returned HTTP ' + res.status + '.');
  }
  try {
    return await res.json();
  } catch (err) {
    throw new Error(url + ' does not contain valid JSON.');
  }
}

async function loadAllData() {
  const keys = Object.keys(DATA_FILES);
  const payloads = await Promise.all(keys.map(function (k) {
    return fetchJson(DATA_FILES[k]);
  }));
  const out = {};
  keys.forEach(function (k, i) {
    out[k] = payloads[i];
  });
  return out;
}

function findDataProblems(d) {
  const problems = [];
  if (!d || typeof d !== 'object') {
    return ['No usable data was loaded.'];
  }
  if (!d.summary || typeof d.summary !== 'object') {
    problems.push('summary.json is missing or malformed.');
  } else {
    if (!d.summary.gate_a) problems.push('summary.json is missing gate_a.');
    if (!d.summary.gate_b) problems.push('summary.json is missing gate_b.');
  }
  if (!d.calibration || !Array.isArray(d.calibration.bins)) {
    problems.push('calibration.json is missing its bins array.');
  }
  if (!d.grid) {
    problems.push('grid.json is missing.');
  } else {
    const g = d.grid;
    if (!Array.isArray(g.runs) || !Array.isArray(g.balls) || !Array.isArray(g.wkts) || !Array.isArray(g.p)) {
      problems.push('grid.json is missing the runs/balls/wkts/p arrays.');
    } else if (g.runs.length === 0 || g.balls.length === 0 || g.wkts.length === 0) {
      problems.push('grid.json has an empty runs, balls or wkts array.');
    } else if (g.p.length !== g.runs.length * g.balls.length * g.wkts.length) {
      problems.push('grid.json p array length does not match runs x balls x wkts.');
    }
  }
  if (!d.slow || !d.slow.groups) {
    problems.push('slow.json is missing its groups object.');
  } else {
    ['slow_next12', 'slow_next10', 'fast_next12', 'fast_next10', 'new_first10'].forEach(function (k) {
      if (!d.slow.groups[k]) problems.push('slow.json is missing the ' + k + ' group.');
    });
  }
  if (!Array.isArray(d.captain) || d.captain.length === 0) {
    problems.push('captain.json has no match scenarios.');
  } else {
    d.captain.forEach(function (m, i) {
      if (!m || !m.after) {
        problems.push('captain.json scenario ' + (i + 1) + ' is missing its after block.');
      }
    });
  }
  return problems;
}

function showFatal(err) {
  const box = qs('fetch-error');
  if (box) {
    box.textContent =
      'Data could not be loaded, so the page was left unrendered. Details: ' + err.message +
      ' Note: fetch() cannot read local files, so if this page was opened from disk (file://), serve the docs folder over HTTP instead.';
    box.hidden = false;
  }
  ['btn-keep', 'btn-swap'].forEach(function (id) {
    const b = qs(id);
    if (b) b.disabled = true;
  });
}

function qs(id) { return document.getElementById(id); }
function setText(id, text) { const el = qs(id); if (el) el.textContent = text; }
function esc(value) { return String(value).replace(/[&<>"']/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]; }); }
function num(v) { return Number(v); }
function fmt0(v) { return num(v).toFixed(0); }
function fmt1(v) { return num(v).toFixed(1); }
function fmt2(v) { return num(v).toFixed(2); }
function fmt3(v) { return num(v).toFixed(3); }
function toPct(v) { const n = num(v); return n <= 1 ? n * 100 : n; }
function pct(v, digits) { return toPct(v).toFixed(digits === undefined ? 1 : digits) + '%'; }
function clampTo(v, min, max) { return Math.min(max, Math.max(min, v)); }
function gridWin(grid, runs, balls, wkts) {
  const ballsLen = grid.balls.length;
  const wktsLen = grid.wkts.length;
  const rIdx = clampTo(runs, grid.runs[0], grid.runs[grid.runs.length - 1]) - grid.runs[0];
  const bIdx = clampTo(balls, grid.balls[0], grid.balls[grid.balls.length - 1]) - grid.balls[0];
  const wIdx = clampTo(wkts, grid.wkts[0], grid.wkts[grid.wkts.length - 1]) - grid.wkts[0];
  const idx = ((rIdx * ballsLen) + bIdx) * wktsLen + wIdx;
  return grid.p[idx];
}

function renderCaptain(data) {
  const tabs = qs('captain-tabs');
  const btnKeep = qs('btn-keep');
  const btnSwap = qs('btn-swap');
  if (!tabs || !btnKeep || !btnSwap) return;

  tabs.setAttribute('role', 'group');
  tabs.setAttribute('aria-label', 'Match scenarios');

  data.captain.forEach(function (m, i) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'captain-tab';
    b.dataset.index = String(i);
    b.setAttribute('aria-pressed', 'false');
    b.textContent = m.teams + ' (' + m.date + ')';
    b.title = m.venue || '';
    b.addEventListener('click', function () {
      selectMatch(i);
    });
    tabs.appendChild(b);
  });

  btnKeep.addEventListener('click', function () {
    renderCaptainResult('keep');
  });
  btnSwap.addEventListener('click', function () {
    renderCaptainResult('swap');
  });

  selectMatch(0);
}

function selectMatch(i) {
  const data = state.data;
  if (!data || !data.captain[i]) return;
  state.currentMatch = i;

  const tabs = qs('captain-tabs');
  if (tabs) {
    const buttons = tabs.querySelectorAll('button[data-index]');
    Array.prototype.forEach.call(buttons, function (b) {
      b.setAttribute('aria-pressed', Number(b.dataset.index) === i ? 'true' : 'false');
    });
  }

  if (state.resultRendered) {
    const res = qs('captain-result');
    if (res) res.innerHTML = '';
    state.resultRendered = false;
  }

  renderCaptainStage(data.captain[i]);
}

function renderCaptainStage(m) {
  const stage = qs('captain-stage');
  if (!stage || !m) return;

  const balls = num(m.batter_balls);
  const srLine = balls > 0
    ? ' (strike rate ' + fmt1((num(m.batter_runs) / balls) * 100) + ')'
    : '';

  stage.innerHTML = `
    <h3>${esc(m.teams)}</h3>
    <p class="stage-meta">${esc(m.date)} &middot; Over ${num(m.over)}${m.venue ? ' &middot; ' + esc(m.venue) : ''}</p>
    <p class="stage-situation">Need <span class="big-num">${num(m.runs_needed)}</span> runs from <span class="big-num">${num(m.balls_left)}</span> balls, <span class="big-num">${num(m.wickets_lost)}</span> outs.</p>
    <ul class="stage-facts">
      <li>Batter on strike: <strong>${esc(m.batter)}</strong> — ${num(m.batter_runs)} runs off ${balls} balls${srLine}.</li>
      <li>Partner at the crease: <strong>${esc(m.partner)}</strong>.</li>
      <li>Baseline win chance from here (model estimate, not a fact): <strong>${pct(m.baseline_win)}</strong>.</li>
    </ul>
    <p class="stage-hint">Use the buttons below to see the two futures we can honestly show for this pause.</p>
  `;
}

function renderCaptainResult(mode) {
  const data = state.data;
  const box = qs('captain-result');
  if (!data || !box) return;
  const m = data.captain[state.currentMatch];
  if (!m) return;

  const a = m.after;
  const groups = data.slow.groups;

  const asked = mode === 'keep'
    ? 'You asked about <strong>keeping the current batter</strong>.'
    : 'You asked about <strong>swapping in the partner</strong>. Both buttons reveal the same honest side-by-side.';

  const keptCard = `
    <article class="future-card future-kept${mode === 'keep' ? ' future-focus' : ''}">
      <h4>Future A — keep ${esc(m.batter)} <span class="future-tag tag-real">this really happened</span></h4>
      <p>In this match: ${esc(a.final_text)}</p>
      <ul>
        <li>${esc(m.batter)} added ${num(a.batter_more_runs)} runs off ${num(a.batter_more_balls)} balls after the pause.</li>
        <li>${a.batter_out ? 'The batter got out.' : 'The batter did not get out.'}</li>
        <li>The chase ${a.chase_won ? 'was won.' : 'fell short.'}</li>
      </ul>
      <h5>Historical rates for slow batters like this (other matches, not this one)</h5>
      <ul>
        <li>Next 12 balls: ${fmt2(groups.slow_next12.runs_per_ball)} runs per ball, out share ${pct(groups.slow_next12.out_share)} (n = ${num(groups.slow_next12.n)}).</li>
        <li>Next 10 balls: ${fmt2(groups.slow_next10.runs_per_ball)} runs per ball, out share ${pct(groups.slow_next10.out_share)} (n = ${num(groups.slow_next10.n)}).</li>
      </ul>
    </article>`;

  const swapCard = `
    <article class="future-card future-swapped${mode === 'swap' ? ' future-focus' : ''}">
      <h4>Future B — swap to ${esc(m.partner)} <span class="future-tag tag-unreal">this never happened in this match</span></h4>
      <p>The swap did not happen here, so there is no match outcome to show for it — only historical rates from other matches.</p>
      <h5>Historical rates for a new batter's first 10 balls (other matches, not this one)</h5>
      <ul>
        <li>First 10 balls: ${fmt2(groups.new_first10.runs_per_ball)} runs per ball, out share ${pct(groups.new_first10.out_share)} (n = ${num(groups.new_first10.n)}).</li>
      </ul>
    </article>`;

  box.innerHTML = `
    <p class="result-asked">${asked}</p>
    <h4>What actually happened in this match</h4>
    <ul class="result-facts">
      <li>${esc(a.final_text)}</li>
      <li>${esc(m.batter)} finished with ${num(a.batter_more_runs)} more runs off ${num(a.batter_more_balls)} more balls.</li>
      <li>${a.batter_out ? 'The batter got out.' : 'The batter was not out.'}</li>
      <li>The chase ${a.chase_won ? 'was won.' : 'fell short.'}</li>
    </ul>
    <h4>The two futures we can honestly show</h4>
    <div class="futures-grid">
      ${keptCard}
      ${swapCard}
    </div>
    <p class="bias-note">
      <strong>Before comparing the two cards:</strong>
      Future A is the one future that really happened in this match, alongside historical averages for a
      selected group (batters who were already slow). Future B never happened in this match; it is only a
      historical average for a different selected group (new batters in their first 10 balls). The groups
      were not randomised and differ in many ways besides the swap, so selection and survivorship bias
      apply. These numbers describe the data — they are not causal effects, not predictions for this
      match, and not a recommendation to keep or to swap.
    </p>
  `;

  state.resultRendered = true;
}

function renderCalcSection(data) {
  ['calc-runs', 'calc-balls', 'calc-wickets', 'calc-batter-runs', 'calc-batter-balls'].forEach(function (id) {
    const el = qs(id);
    if (el) el.addEventListener('input', updateCalc);
  });
  updateCalc();
}

function inputValue(id) {
  const el = qs(id);
  if (!el || el.value === undefined || el.value === null) return '';
  return String(el.value);
}

function parseGridValue(raw, values, label, issues) {
  const min = values[0];
  const max = values[values.length - 1];
  const text = raw.trim();
  if (text === '') {
    issues.push(label + ' was empty, so the grid minimum (' + min + ') is used.');
    return min;
  }
  const parsed = Number(text);
  if (!isFinite(parsed)) {
    issues.push(label + ' "' + text + '" is not a number, so the grid minimum (' + min + ') is used.');
    return min;
  }
  if (parsed < min) {
    issues.push(label + ' ' + text + ' is below the grid minimum (' + min + '), so ' + min + ' is used.');
    return min;
  }
  if (parsed > max) {
    issues.push(label + ' ' + text + ' is above the grid maximum (' + max + '), so ' + max + ' is used.');
    return max;
  }
  const rounded = Math.round(parsed);
  if (rounded !== parsed) {
    issues.push(label + ' ' + text + ' was moved to the nearest grid value (' + rounded + ').');
  }
  return rounded;
}

function parseBatterCount(raw, label, issues) {
  const text = raw.trim();
  if (text === '') {
    issues.push(label + ' is empty, so the batter status is not classified.');
    return null;
  }
  const parsed = Number(text);
  if (!isFinite(parsed) || parsed < 0) {
    issues.push(label + ' "' + text + '" is not a valid count, so the batter status is not classified.');
    return null;
  }
  return parsed;
}

function batterStatusText(runs, balls) {
  if (runs === null || balls === null) return 'Batter status: not enough information to classify.';
  if (balls <= 0) return 'Batter status: ' + fmt0(balls) + ' balls faced — not classified as slow.';
  const strikeRate = (runs / balls) * 100;
  if (balls < SLOW_MIN_BALLS) {
    return 'Batter status: only ' + fmt0(balls) + ' balls faced (strike rate ' + fmt1(strikeRate) +
      ') — too early to classify as a slow start (the study definition needs at least ' + SLOW_MIN_BALLS + ' balls faced).';
  }
  if (strikeRate < SLOW_SR_LIMIT) {
    return 'Batter status: slow start — strike rate ' + fmt1(strikeRate) + ' off ' + fmt0(balls) +
      ' balls (the study definition: at least ' + SLOW_MIN_BALLS + ' balls faced at a strike rate under ' + SLOW_SR_LIMIT + '). No keep/swap verdict is given.';
  }
  return 'Batter status: not a slow start — strike rate ' + fmt1(strikeRate) + ' off ' + fmt0(balls) + ' balls. No keep/swap verdict is given.';
}

function updateCalc() {
  const data = state.data;
  if (!data || !data.grid) return;
  const grid = data.grid;

  const issues = [];
  const runs = parseGridValue(inputValue('calc-runs'), grid.runs, 'Runs', issues);
  const balls = parseGridValue(inputValue('calc-balls'), grid.balls, 'Balls', issues);
  const wkts = parseGridValue(inputValue('calc-wickets'), grid.wkts, 'Wickets', issues);
  const batterRuns = parseBatterCount(inputValue('calc-batter-runs'), 'Batter runs', issues);
  const batterBalls = parseBatterCount(inputValue('calc-batter-balls'), 'Batter balls faced', issues);

  const winNow = gridWin(grid, runs, balls, wkts);
  const lastWicket = grid.wkts[grid.wkts.length - 1];
  const allOuts = lastWicket + 1;
  const winSwap = wkts < lastWicket ? gridWin(grid, runs, balls, wkts + 1) : 0;
  const diff = toPct(winSwap) - toPct(winNow);

  setText('calc-win-now', 'Win chance now (model estimate): ' + pct(winNow));
  setText('calc-win-swap', 'Win chance at the same score with one more wicket down (model estimate): ' + pct(winSwap));

  let diffText = 'Cost of one more out: ' + (diff >= 0 ? '+' : '') + fmt1(diff) + ' points.';
  if (wkts >= lastWicket) {
    diffText += ' All ' + allOuts + ' outs are used, so there is no next batter to bring in — the swap win chance is shown as 0%.';
  }
  setText('calc-win-diff', diffText);
  setText('calc-batter-status', batterStatusText(batterRuns, batterBalls));

  const note = qs('calc-clamp-note');
  if (note) {
    if (issues.length > 0) {
      note.textContent = 'Input adjustments (the model grid is limited): ' + issues.join(' ');
      note.hidden = false;
    } else {
      note.textContent = '';
      note.hidden = true;
    }
  }
}

function renderAudit(data) {
  const s = data.summary;
  const stats = qs('audit-stats');
  if (stats) {
    const ul = document.createElement('ul');
    ul.className = 'audit-stat-list';
    const failedModelNote = 'from the failed model, do not rely on it';
    const rows = [
      { label: 'Matches analysed', value: String(num(s.matches)), note: '' },
      { label: 'Eligible innings', value: String(num(s.innings_eligible)), note: '' },
      { label: 'Decision moments checked', value: String(num(s.decision_points)), note: '' },
      { label: 'Largest single-decision win-probability change', value: fmt1(s.max_gain_pts) + ' points', note: failedModelNote },
      { label: 'Median single-decision win-probability change', value: fmt1(s.median_gain_pts) + ' points', note: failedModelNote }
    ];
    rows.forEach(function (row) {
      const li = document.createElement('li');
      const label = document.createElement('span');
      label.className = 'stat-label';
      label.textContent = row.label;
      const value = document.createElement('span');
      value.className = 'stat-num';
      value.textContent = row.value;
      li.appendChild(label);
      li.appendChild(document.createTextNode(' '));
      li.appendChild(value);
      if (row.note) {
        li.appendChild(document.createTextNode(' '));
        const note = document.createElement('span');
        note.className = 'stat-note';
        note.textContent = row.note;
        li.appendChild(note);
      }
      ul.appendChild(li);
    });
    stats.appendChild(ul);
  }
  renderCalibrationChart(data.calibration);
  renderGateTable(s);
}

function renderCalibrationChart(cal) {
  const host = qs('calibration-chart');
  if (!host) return;

  const NS = 'http://www.w3.org/2000/svg';
  const width = 380;
  const height = 380;
  const padLeft = 52;
  const padRight = 20;
  const padTop = 68;
  const padBottom = 46;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;
  const bins = Array.isArray(cal.bins) ? cal.bins : [];

  function x(v) { return padLeft + (clampTo(v, 0, 100) / 100) * plotW; }
  function y(v) { return padTop + plotH - (clampTo(v, 0, 100) / 100) * plotH; }
  function svg(tag, attrs, text) {
    const el = document.createElementNS(NS, tag);
    Object.keys(attrs).forEach(function (k) { el.setAttribute(k, attrs[k]); });
    if (text !== undefined) el.textContent = text;
    return el;
  }

  const root = svg('svg', {
    viewBox: '0 0 ' + width + ' ' + height,
    role: 'img',
    'aria-label': 'Calibration chart: predicted versus actual win rate, model versus baseline'
  });

  root.appendChild(svg('rect', { x: 0, y: 0, width: width, height: height, fill: '#f8fafc', rx: 8 }));

  root.appendChild(svg('line', { x1: padLeft, y1: padTop, x2: padLeft, y2: padTop + plotH, stroke: '#475569', 'stroke-width': 1 }));
  root.appendChild(svg('line', { x1: padLeft, y1: padTop + plotH, x2: padLeft + plotW, y2: padTop + plotH, stroke: '#475569', 'stroke-width': 1 }));
  root.appendChild(svg('line', {
    x1: x(0), y1: y(0), x2: x(100), y2: y(100),
    stroke: '#94a3b8', 'stroke-width': 1.5, 'stroke-dasharray': '6 5'
  }));

  [0, 50, 100].forEach(function (v) {
    root.appendChild(svg('text', { x: x(v), y: padTop + plotH + 18, 'text-anchor': 'middle', 'font-size': 12, fill: '#334155' }, v + '%'));
    root.appendChild(svg('text', { x: padLeft - 8, y: y(v) + 4, 'text-anchor': 'end', 'font-size': 12, fill: '#334155' }, v + '%'));
  });

  root.appendChild(svg('text', { x: padLeft + plotW / 2, y: height - 8, 'text-anchor': 'middle', 'font-size': 13, fill: '#0f172a' }, 'Predicted win chance (%)'));
  root.appendChild(svg('text', {
    x: 14, y: padTop + plotH / 2, 'text-anchor': 'middle', 'font-size': 13, fill: '#0f172a',
    transform: 'rotate(-90 14 ' + (padTop + plotH / 2) + ')'
  }, 'Actual win rate (%)'));

  if (bins.length === 0) {
    root.appendChild(svg('text', { x: padLeft + plotW / 2, y: padTop + plotH / 2, 'text-anchor': 'middle', 'font-size': 13, fill: '#b91c1c' }, 'No calibration bins available.'));
    host.appendChild(root);
    return;
  }

  const modelPoints = bins.map(function (b) { return x(toPct(b.predicted)).toFixed(1) + ',' + y(toPct(b.actual)).toFixed(1); }).join(' ');
  const basePoints = bins.map(function (b) { return x(toPct(b.baseline_predicted)).toFixed(1) + ',' + y(toPct(b.baseline_actual)).toFixed(1); }).join(' ');

  root.appendChild(svg('polyline', { points: basePoints, fill: 'none', stroke: '#b45309', 'stroke-width': 2 }));
  root.appendChild(svg('polyline', { points: modelPoints, fill: 'none', stroke: '#1d4ed8', 'stroke-width': 2 }));

  bins.forEach(function (b) {
    root.appendChild(svg('circle', { cx: x(toPct(b.baseline_predicted)).toFixed(1), cy: y(toPct(b.baseline_actual)).toFixed(1), r: 3.5, fill: '#b45309' }));
    root.appendChild(svg('circle', { cx: x(toPct(b.predicted)).toFixed(1), cy: y(toPct(b.actual)).toFixed(1), r: 3.5, fill: '#1d4ed8' }));
  });

  const legendItems = [
    { label: 'Model (predicted vs actual)', color: '#1d4ed8', dash: null },
    { label: 'Baseline (predicted vs actual)', color: '#b45309', dash: null },
    { label: 'Perfect calibration (y = x)', color: '#94a3b8', dash: '6 5' }
  ];
  const legendYs = [14, 30, 46];
  legendItems.forEach(function (item, i) {
    const lx = padLeft + 10;
    const ly = legendYs[i];
    const lineAttrs = { x1: lx, y1: ly, x2: lx + 26, y2: ly, stroke: item.color, 'stroke-width': 2.5 };
    if (item.dash) lineAttrs['stroke-dasharray'] = item.dash;
    root.appendChild(svg('line', lineAttrs));
    root.appendChild(svg('text', { x: lx + 32, y: ly + 4, 'font-size': 12, fill: '#0f172a' }, item.label));
  });

  host.appendChild(root);
}

function renderGateTable(summary) {
  const body = qs('gate-table-body');
  if (!body) return;
  const a = summary.gate_a || {};
  const b = summary.gate_b || {};

  function addRow(gate, check, numbers, pass) {
    const tr = document.createElement('tr');
    tr.className = pass ? 'gate-row gate-pass' : 'gate-row gate-fail';
    const cells = [gate, check, numbers, pass ? 'PASS' : 'FAIL'];
    cells.forEach(function (text, i) {
      const td = document.createElement('td');
      td.textContent = text;
      if (i === 3) td.className = 'gate-status';
      tr.appendChild(td);
    });
    body.appendChild(tr);
  }

  const calPass = num(a.cal5_model) <= num(a.limit);
  const brierPass = num(a.brier_model) <= num(a.brier_base) + num(a.brier_margin);
  const gateAPass = calPass && brierPass;
  const gateBPass = num(b.rate) >= num(b.needed);

  let brierNumbers = num(a.brier_model).toFixed(4) + ' (model) vs ' + num(a.brier_base).toFixed(4) +
    ' (baseline), margin ' + fmt3(a.brier_margin);
  if (num(a.brier_model) < num(a.brier_base)) {
    brierNumbers += ', model better';
  }

  addRow('Gate A', '5-bin calibration error', fmt3(a.cal5_model) + ' (model) vs limit ' + fmt3(a.limit), calPass);
  addRow('Gate A', 'Brier score', brierNumbers, brierPass);
  addRow('Gate A', 'Overall result', 'Gate A: ' + (gateAPass ? 'PASS' : 'FAIL'), gateAPass);
  addRow('Gate B', 'Innings shown', num(b.shown) + ' of ' + num(b.innings) + ' innings', gateBPass);
  addRow('Gate B', 'Share of innings shown', pct(b.rate) + ' shown vs ' + pct(b.needed) + ' needed', gateBPass);
}

function renderCoach(data) {
  const s = data.summary;
  const g = data.slow.groups;
  const gateA = s.gate_a;
  const gateB = s.gate_b;
  const runsGap = Math.abs(num(g.new_first10.runs_per_ball) - num(g.slow_next12.runs_per_ball));

  addBullets('coach-known', [
    'The dataset covers ' + num(s.matches) + ' matches and ' + num(s.innings_eligible) + ' eligible innings, with ' + num(s.decision_points) + ' decision moments checked.',
    'Historical slow-batter group, next 12 balls: ' + fmt2(g.slow_next12.runs_per_ball) + ' runs per ball, out share ' + pct(g.slow_next12.out_share) + ' (n = ' + num(g.slow_next12.n) + ').',
    'Historical slow-batter group, next 10 balls: ' + fmt2(g.slow_next10.runs_per_ball) + ' runs per ball, out share ' + pct(g.slow_next10.out_share) + ' (n = ' + num(g.slow_next10.n) + ').',
    'Historical new-batter group, first 10 balls: ' + fmt2(g.new_first10.runs_per_ball) + ' runs per ball, out share ' + pct(g.new_first10.out_share) + ' (n = ' + num(g.new_first10.n) + ').'
  ]);

  addBullets('coach-suggestive', [
    "In the historical groups, a new batter's first 10 balls produced " + fmt2(g.new_first10.runs_per_ball) +
      " runs per ball versus " + fmt2(g.slow_next12.runs_per_ball) + " for slow batters' next 12 — a gap of " +
      fmt2(runsGap) + " runs per ball. Suggestive only: the groups were not randomised.",
    'Out shares also differ between those groups (' + pct(g.new_first10.out_share) + ' for new batters versus ' +
      pct(g.slow_next12.out_share) + ' for slow batters), but selection rules and group sizes differ too, so treat this as a hint, not a finding.',
    'Fast starters in the historical groups kept scoring quickly (next 10 balls: ' + fmt2(g.fast_next10.runs_per_ball) +
      ' runs per ball, out share ' + pct(g.fast_next10.out_share) + '; next 12 balls: ' + fmt2(g.fast_next12.runs_per_ball) +
      ' runs per ball, out share ' + pct(g.fast_next12.out_share) + '), which shows how much the same situation can move with the batter\'s state.'
  ]);

  addBullets('coach-unknown', [
    'The swap alternative never happened in any of these matches, so its outcome does not exist in the data and cannot be known.',
    'Whether keeping or swapping was the right call in a specific match — win probability is a model estimate, and this app deliberately offers no keep/swap verdict.',
    'Anything about batter confidence, role clarity, or team-room effects — none of that is captured in the data.'
  ]);

  addBullets('coach-fails', [
    'Gate A is marked ' + (gateA.pass ? 'PASS' : 'FAIL') + ': 5-bin calibration error ' + fmt3(gateA.cal5_model) +
      ' (model) against a limit of ' + fmt3(gateA.limit) + '.',
    'Gate A Brier check: ' + fmt3(gateA.brier_model) + ' (model) versus ' + fmt3(gateA.brier_base) +
      ' (baseline), margin ' + fmt3(gateA.brier_margin) + '.',
    'Gate B is marked ' + (gateB.pass ? 'PASS' : 'FAIL') + ': ' + num(gateB.shown) + ' of ' + num(gateB.innings) +
      ' innings shown (rate ' + pct(gateB.rate) + ' versus ' + pct(gateB.needed) + ' needed).',
    'Until both gates pass, treat every win-percentage number in this app as a rough model output with known calibration problems — not as a precise fact.'
  ]);
}

function addBullets(id, items) {
  const list = qs(id);
  if (!list) return;
  items.forEach(function (text) {
    const li = document.createElement('li');
    li.textContent = text;
    list.appendChild(li);
  });
}

function wirePrintButton() {
  const btn = qs('btn-print-card');
  if (btn) {
    btn.addEventListener('click', function () {
      window.print();
    });
  }
}
