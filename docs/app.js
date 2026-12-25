const HEADLINES = {
  A: "In similar situations, new batters did not usually make back the price of the wicket.",
  B: "In similar situations, new batters outscored stuck batters by more than the estimated price of the wicket.",
  C: "Too close to call: the gap and the price cannot be told apart."
};
const TOO_FEW = "Too few games to estimate a price here.";
const CAPTAIN_ID = "1136565";
let DATA, MATCH;

const $ = s => document.querySelector(s);
const minus = s => s.replace(/^-(?=0(\.0)?$)/, "").replace("-", "\u2212");
const num = n => minus(n.toFixed(1));
const whole = n => minus(String(Math.round(n)));
const range = (d, f = num) => `${f(d.lo)} to ${f(d.hi)}`;
const runs = (n, f = num) => `${f(n)} ${f(n) === "1" ? "run" : "runs"}`;
const priceAt = (balls, down) => DATA.grid[`${balls}-${down}`];

const hatch = (id, bg, fg) => `<defs><pattern id="${id}" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
  <rect width="8" height="8" fill="${bg}"/><rect width="3" height="8" fill="${fg}"/></pattern></defs>`;

const domain = sets => {
  const lo = Math.min(0, ...sets.map(d => d.lo)), hi = Math.max(...sets.map(d => d.hi)), pad = (hi - lo) * .06;
  return [lo < 0 ? lo - pad : 0, hi + pad];
};
const scale = ([lo, hi], x0, x1) => v => x0 + (v - lo) / (hi - lo) * (x1 - x0);

function drawPitch() {
  const el = $("#pitch"), W = el.clientWidth, H = el.clientHeight;
  const small = W < 600, { breakEven: p, made: g } = DATA.leagues[0];
  const top = small ? 66 : 76, h = small ? 116 : 144, bot = top + h;
  const x = scale(domain([p, g]), small ? 46 : 110, W);
  const px = x(p.v), gx = x(g.v), lane = top + h * .4, bar = top + h * .8, bat = Math.min(small ? 128 : 260, gx - 8), t = small ? 10 : 18, big = small ? "big small" : "big";
  const stumps = cx => [-13, 0, 13].map(d => `<circle cx="${cx}" cy="${lane + d}" r="4.5" fill="#10231a"/>`).join("");
  // Phones: labels sit at the left edge and the marker lines stay inside the pitch.
  const side = X => small ? ["start", -X] : X > W * .55 ? ["end", -12] : ["start", 12];
  const [pa, pd] = side(px), [ga, gd] = side(gx), y0 = small ? top : 16, y1 = small ? bot : H - 14;
  const old = el.querySelector(".move")?.style.transform;
  el.innerHTML = `<svg height="${H}" role="img" aria-label="Break-even: ${num(p.v)} runs, 90% range ${range(p)}. New batters made ${num(g.v)} runs, 90% range ${range(g)}.">
    ${hatch("h1", "#e6d08f", "#b99a45")}
    <rect x="0" y="${top}" width="${W}" height="${h}" fill="#e6d08f"/>
    <rect x="${x(p.lo)}" y="${top}" width="${x(p.hi) - x(p.lo)}" height="${h}" fill="url(#h1)"/>
    <path d="M${x(p.lo)} ${top}V${bot}M${x(p.hi)} ${top}V${bot}" stroke="#10231a" stroke-width="1.5" stroke-dasharray="6 5"/>
    <line x1="${x(0)}" x2="${x(0)}" y1="${top}" y2="${bot}" stroke="#fff" stroke-width="4"/>
    ${stumps(x(0) - (small ? 24 : 48))}
    <rect x="${px - 5}" y="${y0}" width="10" height="${bot - y0}" fill="#fff"/>
    <path d="M${px - 6} ${top}V${bot}M${px + 6} ${top}V${bot}" stroke="#10231a" stroke-width="2"/>
    <text class="${big}" x="${px + pd}" y="38" text-anchor="${pa}">Break-even: ${num(p.v)} runs</text>
    <text x="${px + pd}" y="62" text-anchor="${pa}">90% range ${range(p)}</text>
    <g class="move" style="transform:${old || `translateX(${x(0)}px)`}">
      <rect x="${-bat}" y="${lane - t * .3}" width="${bat * .4}" height="${t * .6}" rx="${t * .3}" fill="#10231a"/>
      <path d="M${-t * .4} ${lane - t}Q0 ${lane - t} 0 ${lane - t * .6}V${lane + t * .6}Q0 ${lane + t} ${-t * .4} ${lane + t}H${-bat * .6}Q${-bat * .68} ${lane + t} ${-bat * .7} ${lane + t * .3}V${lane - t * .3}Q${-bat * .68} ${lane - t} ${-bat * .6} ${lane - t}Z" fill="#94131a"/>
      <path d="M${-bat * .7} ${lane - t * .3}L${-bat * .5} ${lane}L${-bat * .7} ${lane + t * .3}Z" fill="#10231a"/>
      <path d="M${x(g.lo) - gx} ${bar}H${x(g.hi) - gx}M${x(g.lo) - gx} ${bar - 8}v16M${x(g.hi) - gx} ${bar - 8}v16" stroke="#94131a" stroke-width="5" fill="none"/>
      <path d="M0 ${bar}V${y1}" stroke="#fff" stroke-width="3"/>
      <circle cy="${bar}" r="9" fill="#94131a" stroke="#fff" stroke-width="2"/>
      <text class="${big}" x="${gd}" y="${bot + 34}" text-anchor="${ga}">New batters: ${num(g.v)} runs</text>
      <text x="${gd}" y="${bot + 58}" text-anchor="${ga}">90% range ${range(g)}</text>
    </g></svg>`;
  el.querySelectorAll("text").forEach(t => {
    const base = t.closest(".move") ? gx : 0, b = t.getBBox();
    const over = Math.min(0, base + b.x) + Math.max(0, base + b.x + b.width - W);
    if (over) t.setAttribute("x", +t.getAttribute("x") - over);
  });
  const m = el.querySelector(".move");
  m.getBoundingClientRect();
  m.style.transform = `translateX(${gx}px)`;
}

const ticksFor = ([lo, hi], W) => {
  const step = [1, 2, 5, 10, 20, 50].find(s => (hi - lo) / s <= (W < 500 ? 4 : 8)) || 100, out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi; t += step) out.push(t || 0);
  return out;
};

function drawEvidence() {
  const el = $("#evidence"), L = DATA.leagues.map(l => ({ name: l.name, p: l.price, g: l.gap }));
  const key = { p: `<svg class="key" viewBox="0 0 24 20" aria-hidden="true">${hatch("k", "#fff", "#8a978f")}<rect x="2" width="20" height="20" fill="url(#k)"/><path d="M12 0V20" stroke="#10231a" stroke-width="4"/></svg>`,
    g: `<svg class="key" viewBox="0 0 24 20" aria-hidden="true"><path d="M1 10H23" stroke="#94131a" stroke-width="4"/><circle cx="12" cy="10" r="6" fill="#94131a"/></svg>` };
  el.innerHTML = L.map(({ name, p, g }) => `<div class="league"><div><h3>${name}</h3><ul>
      <li>${key.p}<span>Price ${num(p.v)} (${range(p)})</span></li>
      <li>${key.g}<span>Gap ${num(g.v)} (${range(g)})</span></li>
    </ul></div><div data-plot></div></div>`).join("") +
    `<div class="league axis-row"><div></div><div data-plot></div></div>`;
  const plots = el.querySelectorAll("[data-plot]"), W = plots[0].clientWidth;
  const dom = domain(L.flatMap(l => [l.p, l.g])), x = scale(dom, 12, W - 12), ticks = [];
  ticks.push(...ticksFor(dom, W));
  plots.forEach((d, i) => {
    if (i === plots.length - 1) {
      d.innerHTML = `<svg height="56" aria-hidden="true">${ticks.map(t => `<text x="${x(t)}" y="16" text-anchor="middle">${whole(t)}</text>`).join("")}<text x="${W / 2}" y="46" text-anchor="middle">Runs</text></svg>`;
      return;
    }
    const { name, p, g } = L[i];
    d.innerHTML = `<svg height="88" role="img" aria-label="${name}: price ${num(p.v)}, gap ${num(g.v)}">
      ${hatch("e" + i, "#fff", "#8a978f")}
      ${ticks.map(t => `<path d="M${x(t)} 0V88" stroke="${t ? "#c3cec7" : "#10231a"}" stroke-width="${t ? 1 : 2}"/>`).join("")}
      <rect x="${x(p.lo)}" width="${x(p.hi) - x(p.lo)}" height="88" fill="url(#e${i})"/>
      <path d="M${x(p.v)} 0V88" stroke="#10231a" stroke-width="5"/>
      <path d="M${x(g.lo)} 44H${x(g.hi)}M${x(g.lo)} 35v18M${x(g.hi)} 35v18" stroke="#94131a" stroke-width="5"/>
      <circle cx="${x(g.v)}" cy="44" r="11" fill="#94131a" stroke="#fff" stroke-width="2"/></svg>`;
  });
}

function drawTiming() {
  const el = $("#timing"), L = DATA.exploratory.leagues;
  el.innerHTML = L.map(l => `<div class="league"><div><h3>${l.name}</h3><ul>${l.groups.map(g =>
    `<li><span>Overs ${g.overs.replace("-", " to ")}: ${num(g.D.v)}</span></li>`).join("")}</ul></div><div data-plot></div></div>`).join("") +
    `<div class="league axis-row"><div></div><div data-plot></div></div>`;
  const plots = el.querySelectorAll("[data-plot]"), W = plots[0].clientWidth;
  const dom = domain([{ lo: 0, hi: 1 }, ...L.flatMap(l => l.groups.map(g => g.D))]), x = scale(dom, 12, W - 12), ticks = ticksFor(dom, W);
  plots.forEach((d, i) => {
    if (i === plots.length - 1) {
      d.innerHTML = `<svg height="80" aria-hidden="true">${ticks.map(t => `<text x="${x(t)}" y="16" text-anchor="middle">${whole(t)}</text>`).join("")}<text x="${W / 2}" y="46" text-anchor="middle">Gap minus price, runs</text><text x="${W / 2}" y="70" text-anchor="middle">Zero would mean the price was covered.</text></svg>`;
      return;
    }
    const { name, groups } = L[i];
    d.innerHTML = `<svg height="96" role="img" aria-label="${name}: ${groups.map(g => `overs ${g.overs}, ${num(g.D.v)}`).join("; ")}">
      ${ticks.map(t => `<path d="M${x(t)} 0V96" stroke="${t ? "#c3cec7" : "#10231a"}" stroke-width="${t ? 1 : 3}"/>`).join("")}
      ${groups.map((g, j) => { const y = 16 + j * 32; return `<path d="M${x(g.D.lo)} ${y}H${x(g.D.hi)}M${x(g.D.lo)} ${y - 8}v16M${x(g.D.hi)} ${y - 8}v16" stroke="#94131a" stroke-width="4"/><circle cx="${x(g.D.v)}" cy="${y}" r="8" fill="#94131a" stroke="#fff" stroke-width="2"/>`; }).join("")}</svg>`;
  });
  $("#timing-numbers").innerHTML = L.map(l => `<h3>${l.name}</h3><ul>${l.groups.map(g =>
    `<li>Overs ${g.overs.replace("-", " to ")}: price ${num(g.price.v)} (${range(g.price)}), gap ${num(g.gap.v)} (${range(g.gap)}), gap minus price ${num(g.D.v)} (${range(g.D)}), ${g.stuck_cases} stuck cases</li>`).join("")}</ul>`).join("");
}

function timingText() {
  const e = DATA.exploratory, out = [];
  const late = e.price_falls_late;
  if (late.ipl) out.push(`${late.bbl ? "In both leagues" : "In the IPL"}, the price of an out was lower late in the chase.`);
  if (e.all_short) out.push("In every period, in both leagues, new batters fell short of the price.");
  if (e.covered.length) out.push(`Exploratory only: the gap was above the price in ${e.covered.join("; ")}.`);
  $("#timing-text").textContent = out.join(" ");
}

function drawOuts(used) {
  const el = $("#outs");
  if (!el.innerHTML) el.innerHTML = `<svg viewBox="0 0 430 52" aria-hidden="true">${Array.from({ length: 10 }, (_, i) =>
    `<g transform="translate(${8 + i * 42} 4)"><g class="stump">${["a", "b", "c"].map((c, j) => `<path class="${c}" d="M${4 + j * 8} 6V46" stroke="#10231a" stroke-width="4"/>`).join("")}<path class="bail" d="M2 3H22" stroke="#10231a" stroke-width="4"/></g></g>`).join("")}</svg>`;
  el.querySelectorAll(".stump").forEach((s, i) => s.classList.toggle("down", i < used));
  el.setAttribute("aria-label", `${used} of 10 outs used`);
  $("#outs-text").textContent = `${used} of 10 outs used`;
}

const ORDINAL = ["", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"];
const last = name => name.split(" ").pop();

function choose(call) {
  document.querySelectorAll("[data-call]").forEach(b => b.setAttribute("aria-pressed", b.dataset.call === call));
  const swap = call === "swap", m = MATCH, p = priceAt(m.balls_left, m.wickets_lost);
  drawOuts(m.wickets_lost + swap);
  const price = p ? `<p class="figure">Price here: ${runs(p.v, whole).replace(" ", " extra ")}</p>
    <p>90% range ${range(p, whole)}. Across all matched situations, a new batter beat a stuck one by at least the price in ${whole(DATA.coveredPer100)} of 100 pairings.</p>`
    : `<p class="figure">${TOO_FEW}</p>`;
  $("#reveal").innerHTML = `<div>${price}</div>
    <p>${swap ? `You spent a ${ORDINAL[m.wickets_lost + 1]} out.` : "You saved the out."} In the real match, ${m.team} kept ${last(m.batter)}, who added ${m.after.batter_more_runs} from ${m.after.batter_more_balls} balls. ${m.team} ${m.after.chase_won ? "won" : "lost"}. Nobody can know how a swap would have gone.</p>`;
}

function calculate() {
  const v = {}, bad = [], names = { balls: "Balls left", down: "Outs used" };
  for (const [id, name] of Object.entries(names)) {
    const el = $("#" + id), n = el.value === "" ? NaN : Number(el.value), ok = Number.isInteger(n) && n >= 0;
    el.setAttribute("aria-invalid", !ok);
    ok ? v[id] = n : bad.push(`${name} must be a whole number.`);
  }
  $("#calc-error").hidden = !bad.length;
  $("#calc-error").textContent = bad.join(" ");
  $("#calc-out").hidden = !!bad.length;
  document.querySelectorAll("td.here").forEach(c => c.classList.remove("here"));
  if (bad.length) return;
  const p = priceAt(v.balls, v.down);
  if (!p) { $("#calc-out").innerHTML = `<span class="figure">${TOO_FEW}</span>`; return; }
  const boxed = DATA.card.balls.includes(v.balls) && DATA.card.outs.includes(v.down);
  $("#calc-out").innerHTML = `<span class="figure">a new batter must score about ${runs(p.v, whole).replace(" ", " more ")} than the current one.</span> 90% range ${range(p, whole)}.${boxed ? " This box is outlined on the coach card below." : ""}`;
  if (boxed) document.querySelector(`td[data-k="${v.balls}-${v.down}"]`).classList.add("here");
}

function drawCard() {
  const { balls, outs, cells, jumps_at_five, five_widest } = DATA.card, gap = DATA.leagues[0].gap;
  const fewer = Math.round(-gap.v);
  $("#card-gap").textContent = gap.hi < 0 ? `In our IPL data, new batters scored about ${fewer} fewer ${fewer === 1 ? "run" : "runs"} than stuck ones over their next 12 balls, not more.` : "";
  $("#card-five").textContent = jumps_at_five ? `The price jumps at 5 outs used, when most specialist batters are usually out.${five_widest ? " That column is the least certain." : ""}` : "";
  $("#card-head").innerHTML = `<tr><th scope="col" rowspan="2">Balls left</th><th scope="colgroup" colspan="${outs.length}">Wickets down (outs used)</th></tr><tr>${outs.map(o => `<th scope="col">${o}</th>`).join("")}</tr>`;
  $("#card-body").innerHTML = balls.map(b => `<tr><th scope="row">${b}</th>${outs.map(o => {
    const c = cells[`${b}-${o}`];
    return `<td data-k="${b}-${o}">${c ? whole(c.v) : "\u2013"}</td>`;
  }).join("")}</tr>`).join("");
}

function caption() {
  const { price, stuck, made, breakEven } = DATA.leagues[0];
  const sums = Math.abs(Number(stuck.v.toFixed(1)) + Number(price.v.toFixed(1)) - Number(breakEven.v.toFixed(1))) < 0.05;
  $("#caption").textContent = `Over their next 12 balls, stuck batters scored ${num(stuck.v)} runs. Add ${num(price.v)} to repay the out, and break-even is ${sums ? "" : "about "}${num(breakEven.v)}. New batters scored ${num(made.v)}. Stripes and the red bar show 90% ranges.`;
}

function finding() {
  caption();
  const { price: p, gap: g } = DATA.leagues[0];
  $("#headline").textContent = HEADLINES[DATA.outcome];
  $("#support").textContent = `Gap between new and stuck batters: ${runs(g.v)} (${range(g)}). Price of the out: ${runs(p.v)} (${range(p)}).`;
  $("#plain").textContent = DATA.fewer_runs ? "New batters scored fewer runs than the stuck batters they were compared with." : "";
  drawPitch();
  drawEvidence();
  timingText();
  drawTiming();
}

async function load(url) {
  const r = await fetch(url, { signal: AbortSignal.timeout(8000) });
  if (!r.ok) throw new Error(url);
  return r.json();
}

async function start() {
  let summary;
  try {
    const [study, matches, gates] = await Promise.all(["data/study2.json", "data/captain.json", "data/summary.json"].map(load));
    DATA = study; summary = gates;
    MATCH = matches.find(m => m.id === CAPTAIN_ID);
    MATCH.team = MATCH.teams.split(" vs ")[0].split(" ")[0];
  } catch {
    $("#load-error").hidden = false;
    document.querySelectorAll(".hero, .captain, .tint, section[aria-labelledby=h-evidence], section[aria-labelledby=h-timing], section[aria-labelledby=h-card]").forEach(e => e.hidden = true);
    $("#print").disabled = true;
    return;
  }
  const m = MATCH, other = m.teams.split(" vs ")[1].split(" ")[0];
  const date = new Date(m.date + "T12:00Z").toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
  $("#c-need").textContent = `Need ${m.runs_needed} runs`;
  $("#c-balls").textContent = `from ${m.balls_left} balls`;
  $("#c-story").textContent = `${m.team} v ${other}, ${date}, over ${m.over}. ${m.batter} has ${m.batter_runs} runs from ${m.batter_balls} balls. Keep ${last(m.batter)} in, or spend an out on someone new?`;
  document.querySelectorAll("[data-call]").forEach(b => b.textContent = `${b.dataset.call === "keep" ? "Keep" : "Swap"} ${last(m.batter)}`);
  $("#g-cal").textContent = (summary.gate_a.cal5_model * 100).toFixed(1);
  $("#g-limit").textContent = Math.round(summary.gate_a.limit * 100);
  $("#g-shown").textContent = summary.gate_b.shown;
  $("#g-innings").textContent = summary.gate_b.innings;
  $("#limit-since").hidden = !DATA.since2023_smaller;
  drawOuts(m.wickets_lost);
  drawCard();
  calculate();
  finding();
  document.querySelectorAll("[data-call]").forEach(b => b.addEventListener("click", () => choose(b.dataset.call)));
  $("#calc").addEventListener("input", calculate);
  $("#calc").addEventListener("submit", e => e.preventDefault());
  $("#print").addEventListener("click", () => print());
  let w = innerWidth;
  addEventListener("resize", () => { if (innerWidth !== w) { w = innerWidth; drawPitch(); drawEvidence(); drawTiming(); } });
}
start();
