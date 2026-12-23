# Swap Point — Video Script

Single-take screen recording of the Swap Point single-page app (`docs/index.html` + `docs/app.js`), narrated.
**Voiceover:** ~200 spoken words (≈85–90 s at a natural read). **Scope:** IPL matches only. **Data:** Cricsheet ball-by-ball.

---

## Full voiceover (~200 words)

April tenth, 2018: Chennai Super Kings versus Kolkata Knight Riders. Over twelve — 103 needed from 54 balls, two outs down, eight wickets left of ten. MS Dhoni: five off ten. Baseline win chance: 33.6 percent. Keep the batter, or swap in a pinch-hitter?

The app opens on five IPL pauses like this: a match card, Keep Batter and Swap buttons, two futures side by side, and a selection-survivorship bias note.

Next, the chase calculator: five inputs, four estimate cards. Estimates only — no verdict.

The model audit: 1,185 matches, 945 eligible innings, 4,121 decision moments checked. Biggest edge: plus 0.46 points. Median: minus six. On the calibration chart, the model rated chases too low around 19 and 54 percent — those actually won 28 and 61 percent — and too high around 86 percent, where 82 percent won. Thresholds were fixed in PREREGISTRATION.md before results landed in GATE.md. Both gates failed. Gate A: calibration error 4.6 points against a 4.0 limit — baseline 0.9 — Brier 0.1244 versus 0.1266. Gate B: zero of 945 innings reached plus 2.0 points — 0.0 percent against five needed.

Finally, the printable coach card: what's known, what's suggestive, what's unknown, and where this fails.

Ball-by-ball data from Cricsheet. IPL matches only.

---

## Shot list

### Scene 1 — Captain's call (0:00–0:33)
**On screen:** App loads directly on the Captain's call section, showing one of its 5 IPL match pauses. Match card: Chennai Super Kings vs Kolkata Knight Riders, 2018-04-10, over 12 — 103 runs needed from 54 balls, `wickets_lost = 2` (2 outs down, 8 left of 10). Batter line: MS Dhoni 5 off 10. Baseline win chance: 33.6%. Highlight the **Keep Batter** and **Swap (Pinch-Hit)** buttons, then the two futures shown side-by-side, then the selection/survivorship bias note beside them.
**VO:** paragraphs 1–2.

### Scene 2 — Chase calculator (0:33–0:39)
**On screen:** Scroll to the Chase calculator: 5 inputs, 4 estimate cards. Pan across each card. Do not add any verdict — the site has none.
**VO:** paragraph 3.

### Scene 3 — Model audit (0:39–1:18)
**On screen:** Scroll to the Model audit. Stat cards: 1,185 matches · 945 eligible innings · 4,121 decision moments checked · max +0.5 / +0.46 pts · median −6.0 pts. Then the calibration chart, then the Gate A & Gate B table with both gates marked FAILED.
**VO:** paragraphs 4–6.

### Scene 4 — Printable Coach Card (1:18–1:28)
**On screen:** Scroll to the Printable Coach Card: KNOWN, SUGGESTIVE, UNKNOWN, and "Where this fails". Click **Print Coach Card**; settle on the card's Cricsheet and prior-research links as the attribution line plays.
**VO:** paragraphs 7–8.

---

## Production notes — hard constraints

**Show only what the site has.** Sections, in order: Captain's call (5 IPL match pauses, match card, Keep Batter / Swap (Pinch-Hit) buttons, two futures side-by-side with a selection/survivorship bias note) → Chase calculator (5 inputs, 4 estimate cards, no verdict) → Model audit (stats 1,185 / 945 / 4,121, max +0.5 / +0.46 pts, median −6.0 pts, calibration chart, Gate A & Gate B table) → Printable Coach Card (KNOWN / SUGGESTIVE / UNKNOWN / Where this fails, Print Coach Card button, Cricsheet & prior-research links).

**Do NOT show or imply:** grid hovering, a filter, JSON export, or a red banner across every view — none of these exist on the site.

**Locked facts:**
- `wickets_lost = 2` means 2 outs **down** — 8 of 10 wickets left. Never say "two wickets left".
- Calibration: the model was too **low** for chases it rated around 19% and 54% (28% and 61% actually won) and too **high** around 86% (82% actually won). Never say "run hot"; never say "bug".
- Thresholds were fixed in `PREREGISTRATION.md`; `GATE.md` holds results. **Gate A FAILED** — 5-bin calibration error 4.6 pts vs 4.0 limit (baseline 0.9 pts), Brier 0.1244 vs 0.1266. **Gate B FAILED** — 0 of 945 innings ≥ +2.0 pts (0.0% vs 5% required); max +0.46 pts, median −6.0 pts.
- Opener scenario is read from `docs/data/captain.json`. Alternate take (identical structure, verified facts): Rising Pune Supergiant vs Mumbai Indians, 2017-04-06, over 13 — 80 runs needed from 48 balls, 2 outs down (8 left of 10), SPD Smith 28 off 26, baseline win chance 61.8%.

**Attribution & scope:** Cricsheet ball-by-ball data; IPL matches only. Keep the attribution visible at the end and in the coach card links.
