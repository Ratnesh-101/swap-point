"""S2-3: stuck batters vs new arrivals (STUDY2.md sections 5-6).

Stuck state: first delivery of an over 11-19, batter at either end with 10+
balls faced and 100*runs < 120*balls so far. Arrival: a batter's first ball
faced (wides == 0) in overs 11-19 with no ball faced before. Window for both:
next 12 balls faced (wides == 0), runs_batter off those balls, ending at the
batter's dismissal (any end) or innings end; zero-ball windows are kept with
0 runs only when the batter was out. Matching cells: over, run-rate band of
6*runs_needed/balls_left (<6, [6,8), [8,10), [10,12), [12,15), >=15) and
wickets lost, the arrival carrying the stuck state's wickets + 1 unless
same_wickets. G = stuck-weighted cell mean difference (new - stuck); P = mean
price over matched stuck states (NaN prices excluded from everything);
D = G - P; verdict wording fixed by STUDY2.md section 6. Prices are always an
argument: this module never imports price.py.
"""

import json
import os

import numpy as np
import pandas as pd

__all__ = ['BANDS', 'stuck_states', 'arrivals', 'cell', 'match', 'gap',
           'placebo', 'bootstrap', 'verdict', 'retired_out']

BANDS = ['<6', '[6,8)', '[8,10)', '[10,12)', '[12,15)', '>=15']
_EDGES = np.array([6.0, 8.0, 10.0, 12.0, 15.0])
_WIN = 12
_MIN_BALLS = 10
_SR = 120.0
_OVER_LO, _OVER_HI = 11, 19


def _num(col):
    return pd.to_numeric(col, errors='coerce').fillna(0.0).to_numpy(dtype=float)


def _empty_states():
    return pd.DataFrame({
        'match_id': pd.Series(dtype=object), 'season': pd.Series(dtype=object),
        'over': pd.Series(dtype=np.int64), 'batter': pd.Series(dtype=object),
        'runs_needed': pd.Series(dtype=float), 'balls_left': pd.Series(dtype=float),
        'wickets_lost': pd.Series(dtype=np.int64), 'window_runs': pd.Series(dtype=np.int64),
        'window_balls': pd.Series(dtype=np.int64), 'window_out': pd.Series(dtype=np.int64)})


class _Careers:
    """Per-(match_id, innings, batter) delivery sequences, built once per frame."""

    def __init__(self, df):
        n = len(df)
        mid = df['match_id'].astype(str).to_numpy()
        over = _num(df['over']).astype(np.int64)
        striker = df['striker'].astype(str).to_numpy()
        nonst = df['non_striker'].astype(str).to_numpy()
        pout = df['player_out'].astype(str).to_numpy()
        isw = _num(df['is_wicket']) != 0
        faced = _num(df['wides']) == 0
        runs = _num(df['runs_batter'])
        new_inn = np.ones(n, dtype=bool)
        ostart = np.ones(n, dtype=bool)
        if n > 1:
            mchg = mid[1:] != mid[:-1]
            new_inn[1:] = mchg | (over[1:] < over[:-1])
            ostart[1:] = mchg | (over[1:] != over[:-1])
        self.mid = mid
        self.over = over
        self.striker = striker
        self.nonst = nonst
        self.faced = faced
        self.over_start = ostart
        idx = np.arange(n, dtype=np.int64)
        bat = np.concatenate([striker, nonst])
        g = np.concatenate([idx, idx])
        f = np.concatenate([faced, np.zeros(n, dtype=bool)])
        r = np.concatenate([np.where(faced, runs, 0.0), np.zeros(n)])
        o = np.concatenate([isw & (pout == striker), isw & (pout == nonst)])
        cdf = pd.DataFrame({'m': np.concatenate([mid, mid]),
                            'i': np.concatenate([np.cumsum(new_inn)] * 2),
                            'b': bat, 'g': g, 'f': f, 'r': r, 'o': o})
        cdf = cdf.sort_values(['m', 'i', 'b', 'g'], kind='mergesort').reset_index(drop=True)
        cid = cdf.groupby(['m', 'i', 'b'], sort=False).ngroup().to_numpy().astype(np.int64)
        f2 = cdf['f'].to_numpy()
        r2 = cdf['r'].to_numpy(dtype=float)
        o2 = cdf['o'].to_numpy()
        g2 = cdf['g'].to_numpy()
        self.cid = cid
        self.f = f2
        self.r = r2
        cf = np.cumsum(f2.astype(np.int64))
        cr = np.cumsum(r2)
        nrow = int(cid.size)
        starts = (np.flatnonzero(np.concatenate(([True], cid[1:] != cid[:-1])))
                  if nrow else np.zeros(0, dtype=np.int64))
        off_f = np.zeros(nrow)
        off_r = np.zeros(nrow)
        if nrow:
            off_f[starts] = cf[starts] - f2[starts]
            off_r[starts] = cr[starts] - r2[starts]
        self.incl_f = cf - np.maximum.accumulate(off_f)
        self.incl_r = cr - np.maximum.accumulate(off_r)
        if nrow:
            sizes = np.diff(np.append(starts, nrow))
            ends = np.concatenate((starts[1:] - 1, np.array([nrow - 1], dtype=np.int64)))
            self.total_f = np.repeat(self.incl_f[ends], sizes)
            self.cend = np.repeat(ends, sizes)
            self.ncarr = int(cid[-1]) + 1
        else:
            self.total_f = np.zeros(0, dtype=np.int64)
            self.cend = np.zeros(0, dtype=np.int64)
            self.ncarr = 0
        self.BIG = nrow
        self.out_pos = np.full(self.ncarr, nrow, dtype=np.int64)
        d_rows = np.flatnonzero(o2)
        if d_rows.size:
            self.out_pos[cid[d_rows]] = d_rows
        self.face_pos = np.flatnonzero(f2)
        self.mult = np.int64(n + 1)
        self.face_key = cid[self.face_pos] * self.mult + self.incl_f[self.face_pos]
        bcode, self.bcats = pd.factorize(cdf['b'].to_numpy())
        self.bcats = pd.Index(self.bcats)
        self.nb = len(self.bcats)
        lk = g2.astype(np.int64) * (self.nb + 1) + bcode.astype(np.int64)
        self.lk_order = np.argsort(lk, kind='stable')
        self.lk_sorted = lk[self.lk_order]

    def pos(self, rows, batters):
        code = self.bcats.get_indexer(np.asarray(batters, dtype=object))
        if (code < 0).any():
            raise ValueError('anchor batter missing from career table')
        key = np.asarray(rows, dtype=np.int64) * (self.nb + 1) + code
        return self.lk_order[np.searchsorted(self.lk_sorted, key)]

    def window(self, q):
        q = np.asarray(q, dtype=np.int64)
        c = self.cid[q]
        bb = self.incl_f[q] - self.f[q]
        rb = self.incl_r[q] - self.r[q]
        avail = self.total_f[q] - bb
        ne = q.size
        wb = np.zeros(ne, dtype=np.int64)
        wr = np.zeros(ne, dtype=np.int64)
        wo = np.zeros(ne, dtype=np.int64)
        oq = self.out_pos[c]
        out_ok = (oq < self.BIG) & (oq >= q)
        hb = np.flatnonzero(avail > 0)
        if hb.size:
            full = avail[hb] >= _WIN
            m = np.minimum(_WIN, avail[hb])
            j_end = self.face_pos[np.searchsorted(
                self.face_key, c[hb] * self.mult + (bb[hb] + m))]
            natural = np.where(full, j_end, self.cend[q[hb]])
            take = out_ok[hb] & (oq[hb] <= natural)
            end = np.where(take, oq[hb], natural)
            wb[hb] = self.incl_f[end] - bb[hb]
            wr[hb] = (self.incl_r[end] - rb[hb]).astype(np.int64)
            wo[hb] = take.astype(np.int64)
        z = avail <= 0
        wo[z] = out_ok[z].astype(np.int64)
        return wb, wr, wo

    def states(self, df, ev_g, ev_b, q):
        wb, wr, wo = self.window(q)
        keep = (wb > 0) | (wo > 0)
        ev_g, ev_b = ev_g[keep], ev_b[keep]
        wb, wr, wo = wb[keep], wr[keep], wo[keep]
        if ev_g.size == 0:
            return _empty_states()
        rn = _num(df['runs_needed'])
        bl = _num(df['legal_balls_left'])
        wk = _num(df['wickets_lost'])
        return pd.DataFrame({
            'match_id': self.mid[ev_g],
            'season': df['season'].to_numpy()[ev_g],
            'over': self.over[ev_g],
            'batter': ev_b,
            'runs_needed': rn[ev_g],
            'balls_left': bl[ev_g],
            'wickets_lost': wk[ev_g].astype(np.int64),
            'window_runs': wr,
            'window_balls': wb,
            'window_out': wo})


def stuck_states(df):
    """Stuck states at the first delivery of overs 11-19, either end."""
    t = _Careers(df)
    cand = np.flatnonzero(t.over_start & (t.over >= _OVER_LO) & (t.over <= _OVER_HI))
    if cand.size == 0:
        return _empty_states()
    ev_g = np.repeat(cand, 2)
    ev_b = np.empty(2 * cand.size, dtype=object)
    ev_b[0::2] = t.striker[cand]
    ev_b[1::2] = t.nonst[cand]
    q = t.pos(ev_g, ev_b)
    bf = t.incl_f[q] - t.f[q]
    rb = t.incl_r[q] - t.r[q]
    sel = (bf >= _MIN_BALLS) & (100.0 * rb < _SR * bf)
    return t.states(df, ev_g[sel], ev_b[sel], q[sel])


def arrivals(df):
    """First ball faced (wides == 0) in overs 11-19 with no ball faced before."""
    t = _Careers(df)
    cand = np.flatnonzero(t.faced & (t.over >= _OVER_LO) & (t.over <= _OVER_HI))
    if cand.size == 0:
        return _empty_states()
    ev_b = t.striker[cand]
    q = t.pos(cand, ev_b)
    sel = (t.incl_f[q] - t.f[q]) == 0
    return t.states(df, cand[sel], ev_b[sel], q[sel])


def _rate_bands(frame, wicket_offset):
    over = _num(frame['over']).astype(np.int64)
    rn = _num(frame['runs_needed'])
    bl = _num(frame['balls_left'])
    wk = _num(frame['wickets_lost']).astype(np.int64) + int(wicket_offset)
    safe = np.where(bl > 0, bl, 1.0)
    rate = np.where(bl > 0, 6.0 * rn / safe, np.inf)
    band = np.searchsorted(_EDGES, rate, side='right').astype(np.int64)
    return over, band, wk


def cell(frame, wicket_offset=0):
    """Cell key per row: (over, rate band of 6*runs_needed/balls_left, wickets_lost + offset)."""
    over, band, wk = _rate_bands(frame, wicket_offset)
    return pd.Series([(int(o), BANDS[int(b)], int(w)) for o, b, w in zip(over, band, wk)],
                     index=frame.index, name='cell')


def _codes(frame, wicket_offset):
    over, band, wk = _rate_bands(frame, wicket_offset)
    return (over * 6 + band) * 16 + wk


def match(stuck, new, same_wickets=False):
    """Per matched cell: (stuck index labels, new index labels). A stuck state with
    wickets_lost w matches arrivals with w+1 (w if same_wickets), same over and band."""
    sc = _codes(stuck, 0 if same_wickets else 1)
    nc = _codes(new, 0)
    if sc.size == 0 or nc.size == 0:
        return {}
    common = np.intersect1d(np.unique(sc), np.unique(nc))
    if common.size == 0:
        return {}
    os_ = np.argsort(sc, kind='stable')
    on_ = np.argsort(nc, kind='stable')
    lo_s, hi_s = np.searchsorted(sc[os_], common, 'left'), np.searchsorted(sc[os_], common, 'right')
    lo_n, hi_n = np.searchsorted(nc[on_], common, 'left'), np.searchsorted(nc[on_], common, 'right')
    s_lab = stuck.index.to_numpy()
    n_lab = new.index.to_numpy()
    out = {}
    for k in range(common.size):
        c = int(common[k])
        t = c // 16
        out[(int(t // 6), BANDS[int(t % 6)], int(c % 16) - (0 if same_wickets else 1))] = (
            s_lab[os_[lo_s[k]:hi_s[k]]], n_lab[on_[lo_n[k]:hi_n[k]]])
    return out


def gap(stuck, new, prices, same_wickets=False):
    """G, P, D and friends. total counts stuck states after NaN-price exclusion;
    means are per-cell means weighted by stuck counts, so new_mean - stuck_mean = G."""
    n_s = len(stuck)
    p = np.asarray(prices, dtype=float).ravel()
    if n_s:
        if p.shape[0] != n_s:
            raise ValueError('prices must align with stuck rows')
        keep = ~np.isnan(p)
        s_df = stuck.iloc[np.flatnonzero(keep)]
        p = p[keep]
    else:
        s_df = stuck
        p = np.zeros(0, dtype=float)
    sc = _codes(s_df, 0 if same_wickets else 1)
    nc = _codes(new, 0)
    s_run = _num(s_df['window_runs'])
    s_out = _num(s_df['window_out'])
    n_run = _num(new['window_runs'])
    n_out = _num(new['window_out'])
    nb = 1 + int(max(sc.max() if sc.size else 0, nc.max() if nc.size else 0))
    ns = np.bincount(sc, minlength=nb).astype(float)
    ssum = np.bincount(sc, weights=s_run, minlength=nb)
    nn = np.bincount(nc, minlength=nb).astype(float)
    nsum = np.bincount(nc, weights=n_run, minlength=nb)
    both = (ns > 0) & (nn > 0)
    rows_s = both[sc] if sc.size else np.zeros(0, dtype=bool)
    rows_n = both[nc] if nc.size else np.zeros(0, dtype=bool)
    w = float(rows_s.sum())
    matched, total, n_new = int(w), int(sc.size), int(rows_n.sum())
    nan = float('nan')
    res = {'G': nan, 'P': nan, 'D': nan, 'share_repaid': nan,
           'matched': matched, 'total': total,
           'matched_share': matched / total if total else nan,
           'out_stuck': nan, 'out_new': nan, 'n_new': n_new,
           'stuck_mean': nan, 'new_mean': nan, 'breakeven': nan}
    if w > 0:
        stuck_mean = float(ssum[both].sum() / w)
        new_mean = float((ns[both] * nsum[both] / nn[both]).sum() / w)
        g = new_mean - stuck_mean
        pv = float(p[rows_s].mean())
        res.update({'G': g, 'P': pv, 'D': g - pv,
                    'out_stuck': float(s_out[rows_s].mean()),
                    'out_new': float(n_out[rows_n].mean()),
                    'stuck_mean': stuck_mean, 'new_mean': new_mean,
                    'breakeven': stuck_mean + pv})
        cells = np.flatnonzero(both)
        order_n = np.lexsort((n_run, nc))
        rs, cs = n_run[order_n], nc[order_n]
        lo_n = np.searchsorted(cs, cells, 'left')
        hi_n = np.searchsorted(cs, cells, 'right')
        order_s = np.argsort(sc, kind='stable')
        lo_s = np.searchsorted(sc[order_s], cells, 'left')
        hi_s = np.searchsorted(sc[order_s], cells, 'right')
        acc = 0.0
        for k in range(cells.size):
            s_rows = order_s[lo_s[k]:hi_s[k]]
            n_rows = order_n[lo_n[k]:hi_n[k]]
            thr = p[s_rows] + s_run[s_rows]
            cnt = n_rows.size - np.searchsorted(rs[lo_n[k]:hi_n[k]], thr, side='left')
            acc += cnt.sum() / n_rows.size
        res['share_repaid'] = float(acc / w)
    return res


def _quick(sc, s_run, p, nc, n_run):
    nan = float('nan')
    if sc.size == 0 or nc.size == 0:
        return (nan,) * 6
    nb = 1 + int(max(sc.max(), nc.max()))
    ns = np.bincount(sc, minlength=nb).astype(float)
    ssum = np.bincount(sc, weights=s_run, minlength=nb)
    nn = np.bincount(nc, minlength=nb).astype(float)
    nsum = np.bincount(nc, weights=n_run, minlength=nb)
    both = (ns > 0) & (nn > 0)
    if not both.any():
        return (nan,) * 6
    w = ns[both].sum()
    stuck_mean = ssum[both].sum() / w
    new_mean = (ns[both] * nsum[both] / nn[both]).sum() / w
    pv = float(p[both[sc]].mean())
    g = new_mean - stuck_mean
    return (float(g), pv, float(g - pv), float(stuck_mean), float(new_mean),
            float(stuck_mean + pv))


def _ragged(starts, counts, pool):
    total = int(counts.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    offs = np.cumsum(counts) - counts
    pos = np.arange(total, dtype=np.int64) - np.repeat(offs, counts) + np.repeat(starts, counts)
    return pool[pos]


def _interval(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (float('nan'), float('nan'))
    lo, hi = np.percentile(v, [5.0, 95.0])
    return (float(lo), float(hi))


def _price_sets(price_sets, n_stuck):
    if isinstance(price_sets, np.ndarray):
        sets_ = [price_sets]
    else:
        sets_ = list(price_sets)
        if sets_ and all(np.isscalar(x) for x in sets_):
            sets_ = [sets_]
    psets = [np.asarray(x, dtype=float).ravel() for x in sets_]
    if not psets:
        raise ValueError('price_sets must be a non-empty list of arrays aligned to stuck')
    for arr in psets:
        if n_stuck and arr.shape[0] != n_stuck:
            raise ValueError('each price set must align with the stuck rows')
    return psets


def bootstrap(stuck, new, price_sets, n=2000, seed=None, same_wickets=False, matches=None):
    """90% intervals for G, P, D, stuck_mean, new_mean, breakeven from n whole-match
    resamples; resample i uses price_sets[i % len(price_sets)], all from the same resamples."""
    psets = _price_sets(price_sets, len(stuck))
    keys = ('G', 'P', 'D', 'stuck_mean', 'new_mean', 'breakeven')
    nan_pair = (float('nan'), float('nan'))
    sc = _codes(stuck, 0 if same_wickets else 1)
    nc = _codes(new, 0)
    s_run = _num(stuck['window_runs'])
    n_run = _num(new['window_runs'])
    s_m = stuck['match_id'].astype(str).to_numpy() if len(stuck) else np.zeros(0, dtype=object)
    n_m = new['match_id'].astype(str).to_numpy() if len(new) else np.zeros(0, dtype=object)
    mids = (pd.unique(np.concatenate([s_m, n_m]))
            if (s_m.size or n_m.size) else np.zeros(0, dtype=object))
    if matches is not None:
        mids = np.asarray(matches, dtype=object)
    if mids.size == 0 or n <= 0:
        return {k: nan_pair for k in keys}
    midx = pd.Index(mids)
    s_mc = midx.get_indexer(s_m)
    n_mc = midx.get_indexer(n_m)
    s_order = np.argsort(s_mc, kind='stable')
    n_order = np.argsort(n_mc, kind='stable')
    s_cnt = np.bincount(s_mc, minlength=mids.size)
    n_cnt = np.bincount(n_mc, minlength=mids.size)
    s_start = np.concatenate(([0], np.cumsum(s_cnt)[:-1]))
    n_start = np.concatenate(([0], np.cumsum(n_cnt)[:-1]))
    rng = np.random.default_rng(seed)
    acc = {k: np.full(int(n), np.nan) for k in keys}
    nm_ = int(mids.size)
    for i in range(int(n)):
        draw = rng.integers(0, nm_, nm_)
        s_rows = _ragged(s_start[draw], s_cnt[draw], s_order)
        n_rows = _ragged(n_start[draw], n_cnt[draw], n_order)
        ps = psets[i % len(psets)][s_rows] if s_rows.size else np.zeros(0, dtype=float)
        ok = ~np.isnan(ps) if s_rows.size else np.zeros(0, dtype=bool)
        vals = _quick(sc[s_rows[ok]], s_run[s_rows[ok]], ps[ok], nc[n_rows], n_run[n_rows])
        for k, v in zip(keys, vals):
            acc[k][i] = v
    return {k: _interval(v) for k, v in acc.items()}


def placebo(stuck, new, n=1000, seed=None, same_wickets=False):
    """Shuffle stuck/new labels within matched cells, keeping counts."""
    nan = float('nan')
    out = {'mean': nan, 'p5': nan, 'p95': nan, 'pass': False}
    if n <= 0:
        return out
    sc = _codes(stuck, 0 if same_wickets else 1)
    nc = _codes(new, 0)
    if sc.size == 0 or nc.size == 0:
        return out
    s_run = _num(stuck['window_runs'])
    n_run = _num(new['window_runs'])
    nb = 1 + int(max(sc.max(), nc.max()))
    ns = np.bincount(sc, minlength=nb).astype(float)
    nn = np.bincount(nc, minlength=nb).astype(float)
    both = (ns > 0) & (nn > 0)
    cm = np.concatenate([sc, nc])
    vv = np.concatenate([s_run, n_run]).astype(float)
    cm = cm[both[cm]]
    if cm.size == 0:
        return out
    uniq, inv = np.unique(cm, return_inverse=True)
    kk = uniq.size
    ns_k = ns[uniq]
    nn_k = nn[uniq]
    w = float(ns_k.sum())
    seg = np.bincount(inv, minlength=kk)
    rank_off = np.repeat(np.concatenate(([0], np.cumsum(seg)[:-1])), seg)
    ns_rep = np.repeat(ns_k, seg)
    rng = np.random.default_rng(seed)
    gs = np.empty(int(n))
    ar = np.arange(cm.size)
    for t in range(int(n)):
        order = np.lexsort((rng.random(cm.size), inv))
        ii = inv[order]
        xv = vv[order]
        pick = (ar - rank_off) < ns_rep
        ssum = np.bincount(ii[pick], weights=xv[pick], minlength=kk)
        nsum = np.bincount(ii[~pick], weights=xv[~pick], minlength=kk)
        gs[t] = float(np.sum(ns_k * (nsum / nn_k - ssum / ns_k)) / w)
    mean = float(gs.mean())
    p5, p95 = np.percentile(gs, [5.0, 95.0])
    return {'mean': mean, 'p5': float(p5), 'p95': float(p95),
            'pass': bool(abs(mean) <= 0.25)}


def verdict(d_low, d_high):
    """'A' if d_high < 0, 'B' if d_low > 0, else 'C' (STUDY2.md section 6)."""
    if d_high < 0:
        return 'A'
    if d_low > 0:
        return 'B'
    return 'C'


def retired_out(raw_dir):
    """Retired-out dismissals from Cricsheet JSON files in raw_dir, both innings."""
    rows = []
    for fn in sorted(os.listdir(raw_dir)):
        if not fn.endswith('.json'):
            continue
        with open(os.path.join(raw_dir, fn), encoding='utf-8') as fh:
            data = json.load(fh)
        info = data.get('info') or {}
        for ii, inn in enumerate(data.get('innings') or [], 1):
            if inn.get('super_over'):
                continue
            stats = {}
            for over in inn.get('overs') or []:
                for d in over.get('deliveries') or []:
                    totals = stats.setdefault(d['batter'], [0, 0])
                    if 'wides' not in (d.get('extras') or {}):
                        totals[0] += int(d['runs']['batter'])
                        totals[1] += 1
                    for wk in d.get('wickets') or []:
                        if wk.get('kind') == 'retired out':
                            who = wk.get('player_out', '')
                            runs, balls = stats.get(who, [0, 0])
                            rows.append({'match_id': fn[:-5], 'date': (info.get('dates') or [''])[0],
                                         'innings': ii, 'over': int(over['over']) + 1, 'batter': who,
                                         'runs': runs, 'balls': balls, 'teams': list(info.get('teams') or [])})
    return rows
