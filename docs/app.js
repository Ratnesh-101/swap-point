/* STUB DATA. placeholder:true prints every study number as "00".
   The numbers below only position marks on screen. They are not results. */
const DATA = {
  placeholder: true,
  outcome: "C",
  headline: {
    A: "In similar situations, new batters did not usually make back the price of the wicket.",
    B: "In similar situations, new batters outscored stuck batters by more than the estimated price of the wicket.",
    C: "Too close to call: the gap and the price cannot be told apart."
  },
  // Hero. breakEven = stuck batters' runs + price. made = new batters' runs. Same 12-ball window.
  breakEven: { v: 60, lo: 52, hi: 68 },
  made: { A: { v: 30, lo: 24, hi: 36 }, B: { v: 80, lo: 73, hi: 87 }, C: { v: 60, lo: 48, hi: 72 } },
  // Evidence. gap = new minus stuck, and it can be negative.
  tick: 20,
  leagues: [
    { name: "IPL, India", price: { v: 30, lo: 24, hi: 36 },
      gap: { A: { v: -8, lo: -16, hi: 0 }, B: { v: 52, lo: 44, hi: 60 }, C: { v: 30, lo: 18, hi: 42 } } },
    { name: "Big Bash, Australia", price: { v: 30, lo: 20, hi: 40 },
      gap: { A: { v: -6, lo: -20, hi: 8 }, B: { v: 50, lo: 36, hi: 64 }, C: { v: 32, lo: 14, hi: 50 } } }
  ],
  card: {
    balls: [60, 48, 36, 24, 12],
    outs: [1, 2, 3, 4, 5],
    price: () => ({ v: 0, lo: 0, hi: 0 })
  },
  captain: { coveredPer100: 0 }
};
/* Real match facts, from docs/data/captain.json, id 1136565 */
const MATCH = { need: 103, balls: 54, outs: 2, over: 12, runs: 5, faced: 10, more: 20, moreBalls: 18 };

const $ = s => document.querySelector(s);
const num = n => DATA.placeholder ? "00" : String(Math.round(n));
const range = d => `${num(d.lo)} to ${num(d.hi)}`;
let outcome = DATA.outcome;

const hatch = (id, bg, fg) => `<defs><pattern id="${id}" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
  <rect width="8" height="8" fill="${bg}"/><rect width="3" height="8" fill="${fg}"/></pattern></defs>`;

const domain = sets => {
  const lo = Math.min(0, ...sets.map(d => d.lo)), hi = Math.max(...sets.map(d => d.hi)), pad = (hi - lo) * .06;
  return [lo < 0 ? lo - pad : 0, hi + pad];
};
const scale = ([lo, hi], x0, x1) => v => x0 + (v - lo) / (hi - lo) * (x1 - x0);

function drawPitch() {
  const el = $("#pitch"), W = el.clientWidth, H = el.clientHeight;
  const small = W < 600, p = DATA.breakEven, g = DATA.made[outcome];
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

function drawEvidence() {
  const el = $("#evidence"), L = DATA.leagues.map(l => ({ name: l.name, p: l.price, g: l.gap[outcome] }));
  const key = { p: `<svg class="key" viewBox="0 0 24 20" aria-hidden="true">${hatch("k", "#fff", "#8a978f")}<rect x="2" width="20" height="20" fill="url(#k)"/><path d="M12 0V20" stroke="#10231a" stroke-width="4"/></svg>`,
    g: `<svg class="key" viewBox="0 0 24 20" aria-hidden="true"><path d="M1 10H23" stroke="#94131a" stroke-width="4"/><circle cx="12" cy="10" r="6" fill="#94131a"/></svg>` };
  el.innerHTML = L.map(({ name, p, g }) => `<div class="league"><div><h3>${name}</h3><ul>
      <li>${key.p}<span>Price ${num(p.v)} (${range(p)})</span></li>
      <li>${key.g}<span>Gap ${num(g.v)} (${range(g)})</span></li>
    </ul></div><div data-plot></div></div>`).join("") +
    `<div class="league axis-row"><div></div><div data-plot></div></div>`;
  const plots = el.querySelectorAll("[data-plot]"), W = plots[0].clientWidth;
  const dom = domain(L.flatMap(l => [l.p, l.g])), x = scale(dom, 12, W - 12), ticks = [];
  for (let t = Math.ceil(dom[0] / DATA.tick) * DATA.tick; t <= dom[1]; t += DATA.tick) ticks.push(t);
  plots.forEach((d, i) => {
    if (i === plots.length - 1) {
      d.innerHTML = `<svg height="56" aria-hidden="true">${ticks.map(t => `<text x="${x(t)}" y="16" text-anchor="middle">${t ? num(t) : 0}</text>`).join("")}<text x="${W / 2}" y="46" text-anchor="middle">${W < 500 ? "Runs, over the next 12 balls" : "Gap: new batters minus stuck batters, runs over the next 12 balls"}</text></svg>`;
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

function drawOuts(used) {
  const el = $("#outs");
  if (!el.innerHTML) el.innerHTML = `<svg viewBox="0 0 430 52" aria-hidden="true">${Array.from({ length: 10 }, (_, i) =>
    `<g transform="translate(${8 + i * 42} 4)"><g class="stump">${["a", "b", "c"].map((c, j) => `<path class="${c}" d="M${4 + j * 8} 6V46" stroke="#10231a" stroke-width="4"/>`).join("")}<path class="bail" d="M2 3H22" stroke="#10231a" stroke-width="4"/></g></g>`).join("")}</svg>`;
  el.querySelectorAll(".stump").forEach((s, i) => s.classList.toggle("down", i < used));
  el.setAttribute("aria-label", `${used} of 10 outs used`);
  $("#outs-text").textContent = `${used} of 10 outs used`;
}

function choose(call) {
  document.querySelectorAll("[data-call]").forEach(b => b.setAttribute("aria-pressed", b.dataset.call === call));
  const swap = call === "swap", m = MATCH, p = DATA.card.price(m.balls, m.outs);
  drawOuts(m.outs + swap);
  $("#reveal").innerHTML = `<div><p class="figure">Price here: ${num(p.v)} extra runs</p>
    <p>90% range ${range(p)}. Across all matched situations, a new batter outscored a stuck one by the price ${num(DATA.captain.coveredPer100)} times in 100.</p></div>
    <p>${swap ? "You spent a third out." : "You saved the out."} In the real match, Chennai kept Dhoni, who added ${m.more} from ${m.moreBalls} balls. Chennai won. Nobody can know how a swap would have gone.</p>`;
}

const LIMITS = { balls: [6, 60, "Balls left"], down: [0, 8, "Outs used"] };
const nearest = (list, v) => list.reduce((a, b) => Math.abs(b - v) < Math.abs(a - v) ? b : a);
function calculate() {
  const v = {}, bad = [];
  for (const [id, [lo, hi, name]] of Object.entries(LIMITS)) {
    const el = $("#" + id), n = el.value === "" ? NaN : Number(el.value), ok = Number.isInteger(n) && n >= lo && n <= hi;
    el.setAttribute("aria-invalid", !ok);
    ok ? v[id] = n : bad.push(`${name} must be a whole number from ${lo} to ${hi}.`);
  }
  $("#calc-error").hidden = !bad.length;
  $("#calc-error").textContent = bad.join(" ");
  $("#calc-out").hidden = !!bad.length;
  document.querySelectorAll("td.here").forEach(c => c.classList.remove("here"));
  if (bad.length) return;
  const p = DATA.card.price(v.balls, v.down), b = nearest(DATA.card.balls, v.balls), o = nearest(DATA.card.outs, v.down);
  $("#calc-out").innerHTML = `<span class="figure">a new batter must score about ${num(p.v)} more runs than the current one.</span> 90% range ${range(p)}. Your closest box is outlined on the coach card below.`;
  document.querySelector(`td[data-k="${b}-${o}"]`).classList.add("here");
}

function drawCard() {
  const { balls, outs, price } = DATA.card;
  $("#card-head").innerHTML = `<tr><th scope="col" rowspan="2">Balls left</th><th scope="colgroup" colspan="${outs.length}">Wickets down (outs used)</th></tr><tr>${outs.map(o => `<th scope="col">${o}</th>`).join("")}</tr>`;
  $("#card-body").innerHTML = balls.map(b => `<tr><th scope="row">${b}</th>${outs.map(o => `<td data-k="${b}-${o}">${num(price(b, o).v)}</td>`).join("")}</tr>`).join("");
}

function finding() {
  const { price: p, gap } = DATA.leagues[0], g = gap[outcome];
  $("#headline").textContent = DATA.headline[outcome];
  $("#support").textContent = `Gap between new and stuck batters: ${num(g.v)} runs (${range(g)}). Price of the out: ${num(p.v)} runs (${range(p)}).`;
  drawPitch();
  drawEvidence();
}

$("#c-need").textContent = `Need ${MATCH.need} runs`;
$("#c-balls").textContent = `from ${MATCH.balls} balls`;
$("#c-story").textContent = `Chennai v Kolkata, 10 April 2018, over ${MATCH.over}. MS Dhoni has ${MATCH.runs} runs from ${MATCH.faced} balls. Keep Dhoni in, or spend an out on someone new?`;
drawOuts(MATCH.outs);
drawCard();
calculate();
finding();
$("#outcome").addEventListener("change", e => { outcome = e.target.value; finding(); });
document.querySelectorAll("[data-call]").forEach(b => b.addEventListener("click", () => choose(b.dataset.call)));
$("#calc").addEventListener("input", calculate);
$("#calc").addEventListener("submit", e => e.preventDefault());
$("#print").addEventListener("click", () => print());
let w = innerWidth;
addEventListener("resize", () => { if (innerWidth !== w) { w = innerWidth; drawPitch(); drawEvidence(); } });
