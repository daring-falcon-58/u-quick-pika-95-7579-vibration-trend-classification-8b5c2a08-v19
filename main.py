"""Vibration trend classification and onset estimation (v19, fresh build).

Method, from the competition brief and the synthetic backtest only:
work in log10 amplitude (every effect in the brief is multiplicative).
(1) Clean: isolated 1-2 reading glitches vs a rolling median; low runs
split into floor stretches (deep, long, bounded), a recurring second
operating level (short runs that recur, active but excluded from fits),
and a pre-change baseline (a low run touching the series start is never
floor). (2) Rules A/B on the active set (<15 active readings or active
span <14 d -> insufficient_data). (3) Single-split scan with prefix
sums on a 5-reading rolling median: best constant/constant step and
best constant/linear rise, each gated on shift significance and SSE
improvement. (4) Spike-run detector on the median series with a
restart-transient guard. (5) Drift guard and a rule-C tail check before
falling back to no_change. (6) Onsets: step by a median-contrast scan
around the split; rise by a kink grid (constant->linear and
constant->quadratic fits, walk estimator as a sanity check); spike by
its run start. Deterministic, Python 3.13 stdlib only, O(n).
"""
import bisect
import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")


def _med(a):
    s = sorted(a)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def _mad_sigma(vals):
    if not vals:
        return 0.05
    c = _med(vals)
    return max(0.01, 1.4826 * _med([abs(v - c) for v in vals]))


def _roll_med(y, w=5):
    """Centred rolling median (window w, shrinking at the edges)."""
    n = len(y)
    h = w // 2
    out = [0.0] * n
    for i in range(n):
        lo = i - h if i - h > 0 else 0
        hi = i + h + 1 if i + h + 1 < n else n
        out[i] = _med(y[lo:hi])
    return out


def _prefix(t, y):
    """Prefix sums for constant/linear/quadratic segment fits."""
    n = len(t)
    st = [0.0] * (n + 1)
    stt = [0.0] * (n + 1)
    sttt = [0.0] * (n + 1)
    stttt = [0.0] * (n + 1)
    sy = [0.0] * (n + 1)
    sty = [0.0] * (n + 1)
    stty = [0.0] * (n + 1)
    syy = [0.0] * (n + 1)
    for i in range(n):
        ti, yi = t[i], y[i]
        t2 = ti * ti
        st[i + 1] = st[i] + ti
        stt[i + 1] = stt[i] + t2
        sttt[i + 1] = sttt[i] + t2 * ti
        stttt[i + 1] = stttt[i] + t2 * t2
        sy[i + 1] = sy[i] + yi
        sty[i + 1] = sty[i] + ti * yi
        stty[i + 1] = stty[i] + t2 * yi
        syy[i + 1] = syy[i] + yi * yi
    return (st, stt, sttt, stttt, sy, sty, stty, syy)


def _seg(p, a, b):
    return (b - a,) + tuple(q[b] - q[a] for q in p)


def _const_sse(s):
    n = s[0]
    if n <= 0:
        return 0.0
    # _seg order: (n, St, Stt, Sttt, Stttt, Sy, Sty, Stty, Syy)
    return max(0.0, s[8] - s[5] * s[5] / n)


def _solve3(a, b):
    """Solve a 3x3 system by Gaussian elimination; None if singular."""
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(3):
        piv = max(range(c, 3), key=lambda r: abs(m[r][c]))
        if abs(m[piv][c]) < 1e-12:
            return None
        m[c], m[piv] = m[piv], m[c]
        pv = m[c][c]
        for r in range(3):
            if r != c:
                f = m[r][c] / pv
                for k in range(c, 4):
                    m[r][k] -= f * m[c][k]
    return [m[i][3] / m[i][i] for i in range(3)]


def _lin_sse(s):
    """SSE of the best straight-line fit on a segment; None if degenerate."""
    n, st, stt = s[0], s[1], s[2]
    sy, sty, syy = s[5], s[6], s[8]
    if n < 2:
        return _const_sse(s)
    det = n * stt - st * st
    if abs(det) < 1e-9:
        return _const_sse(s)
    b = (n * sty - st * sy) / det
    a = (sy - b * st) / n
    sse = syy - a * sy - b * sty
    return max(0.0, sse)


def _quad_sse(s):
    """SSE of the best quadratic fit on a segment; None if degenerate."""
    n, st, stt, sttt, stttt = s[0], s[1], s[2], s[3], s[4]
    sy, sty, stty, syy = s[5], s[6], s[7], s[8]
    if n < 3:
        return _lin_sse(s)
    a_mat = [[n, st, stt], [st, stt, sttt], [stt, sttt, stttt]]
    coef = _solve3(a_mat, [sy, sty, stty])
    if coef is None:
        return _lin_sse(s)
    sse = syy - coef[0] * sy - coef[1] * sty - coef[2] * stty
    return max(0.0, sse)


def _clean(t, y):
    """Return (active, fit): active[i] = reading counts toward rules A/B
    (not floor); fit[i] = its value may be used in fits (active, not a
    second operating level, not a glitch). Also returns floor_end_times
    (end time of each floor run, for the transient guard)."""
    n = len(y)
    med7 = _roll_med(y, 7)
    dev = [y[i] - med7[i] for i in range(n)]
    sig = _mad_sigma(dev)
    # Glitch bar 0.6 dex: the brief's glitches are large isolated
    # excursions, while genuine spike readings run 0.2-0.8 dex -- a
    # 0.35 bar eats a sparse spike's only readings as "glitches".
    thr = max(0.6, 6.0 * sig)
    glitch = [False] * n
    i = 0
    while i < n:
        if abs(dev[i]) > thr:
            j = i
            while j < n and abs(dev[j]) > thr:
                j += 1
            if j - i <= 2:
                for k in range(i, j):
                    glitch[k] = True
            i = j
        else:
            i += 1
    # Low threshold: largest gap in the lower 85% of non-glitch values.
    vals = sorted(y[i] for i in range(n) if not glitch[i])
    low_thr = None
    if len(vals) >= 10:
        cut = vals[: max(10, int(0.85 * len(vals)))]
        best_gap, best_mid = 0.0, None
        for a, b in zip(cut, cut[1:]):
            if b - a > best_gap:
                best_gap, best_mid = b - a, 0.5 * (a + b)
        if best_gap >= 0.15:
            low_thr = best_mid
    low = [False] * n
    if low_thr is not None:
        for i in range(n):
            low[i] = (not glitch[i]) and y[i] < low_thr
    # Runs of consecutive low readings.
    runs = []
    i = 0
    while i < n:
        if low[i]:
            j = i
            while j < n and low[j]:
                j += 1
            runs.append((i, j - 1))
            i = j
        else:
            i += 1
    floor = [False] * n
    second = [False] * n
    floor_ends = []
    if runs:
        # Depth of each run vs nearby non-low readings (median, +-15 d).
        info = []
        for (a, b) in runs:
            run_med = _med(y[a:b + 1])
            near = [y[k] for k in range(n)
                    if not low[k] and not glitch[k]
                    and t[a] - 15.0 <= t[k] <= t[b] + 15.0]
            depth = (_med(near) - run_med) if near else 0.0
            info.append([a, b, run_med, depth])
        # Recurring short runs at a similar level = telegraph switching.
        shorts = [r for r in info if t[r[1]] - t[r[0]] <= 6.0 and r[3] >= 0.5]
        tele = False
        if len(shorts) >= 3:
            lv = sorted(r[2] for r in shorts)
            if lv[-1] - lv[0] <= 0.6:
                tele = True
        for (a, b, run_med, depth) in info:
            span = t[b] - t[a]
            nr = b - a + 1
            touches_start = a <= 1
            if depth < 0.5:
                continue  # low noise, not a level: keep active
            if tele and span <= 6.0:
                for k in range(a, b + 1):
                    second[k] = True
                continue
            if touches_start and depth < 0.9:
                continue  # pre-change baseline (step jumps are <=0.8)
            if touches_start:
                # Deep start-touching run: floor only if the exit is
                # abrupt (>=0.7 dex to the first readings after it);
                # a big rise's baseline exits gradually, so it is not
                # floor however long it spans (dev-3's floor spans
                # ~82 d with a 1.6 dex abrupt exit).
                after = [y[k] for k in range(n) if not low[k]
                         and t[k] > t[b]][:3]
                if not after or _med(after) - run_med < 0.7:
                    continue
            # Sandwiched by sustained non-low on both sides?
            pre = [k for k in range(n) if not low[k]
                   and t[a] - 12.0 <= t[k] < t[a]]
            post = [k for k in range(n) if not low[k]
                    and t[b] < t[k] <= t[b] + 12.0]
            if len(pre) >= 3 and len(post) >= 3 and span <= 6.0:
                for k in range(a, b + 1):
                    second[k] = True
                continue
            if span >= 3.0 or nr >= 4:
                for k in range(a, b + 1):
                    floor[k] = True
                floor_ends.append(t[b])
            elif len(pre) >= 3 and len(post) >= 3:
                for k in range(a, b + 1):
                    second[k] = True
            else:
                for k in range(a, b + 1):
                    glitch[k] = True
    active = [not floor[i] for i in range(n)]
    fit = [active[i] and not second[i] and not glitch[i] for i in range(n)]
    return active, fit, glitch, floor_ends, low_thr


def _demean(t, y, active, glitch, low_thr):
    """Level-relative series on active non-glitch readings: each reading
    minus its own group's early centre (high group vs low group split
    by low_thr). A trend is visible in every group at once, while
    telegraph switching between the groups vanishes."""
    idx = [i for i in range(len(t)) if active[i] and not glitch[i]]
    if not idx:
        return [], []
    # Split into two operating levels only when BOTH levels recur
    # through the series (first AND last third); a trend's low
    # cluster sits early only and must never be split off, or the
    # trend itself vanishes from the demeaned series -- and a
    # spike's high cluster sits mid-series only, so splitting it
    # off centres the spike on itself and erases it the same way.
    split = False
    if low_thr is not None:
        t0, t1 = t[idx[0]], t[idx[-1]]
        third = (t1 - t0) / 3.0
        early_lo = sum(1 for i in idx if y[i] < low_thr and t[i] < t0 + third)
        late_lo = sum(1 for i in idx if y[i] < low_thr and t[i] > t1 - third)
        early_hi = sum(1 for i in idx if y[i] >= low_thr and t[i] < t0 + third)
        late_hi = sum(1 for i in idx if y[i] >= low_thr and t[i] > t1 - third)
        split = early_lo >= 3 and late_lo >= 3 \
            and early_hi >= 3 and late_hi >= 3
    grp = [1 if (split and y[i] < low_thr) else 0 for i in idx]
    cut = max(1, len(idx) // 4)
    centre = {}
    for g in (0, 1):
        early = [y[idx[j]] for j in range(min(cut, len(idx)))
                 if grp[j] == g]
        allg = [y[idx[j]] for j in range(len(idx)) if grp[j] == g]
        if len(early) >= 3:
            centre[g] = _med(early)
        elif len(allg) >= 3:
            centre[g] = _med(allg)
        else:
            centre[g] = None
    if centre[1] is None:
        centre[1] = centre[0]
    if centre[0] is None:
        centre[0] = centre[1]
    ta = [t[i] for i in idx]
    da = [y[idx[j]] - centre[grp[j]] for j in range(len(idx))]
    return ta, da


def _departure_walk(ta, mda, sig_d):
    """First sustained departure of the demeaned median series: the
    median of the next 10 readings clears the early baseline by
    max(0.15, 2 sigma). One-sided (no local-before comparison): a
    two-sided test penalises slow rises, whose own before-window is
    already risen. The 0.15 bar sits above pre-change cycle wander
    (dev-1 wanders +-0.09) while the 10-reading look-ahead keeps the
    fire time within a few days of a genuine departure. Onset cannot
    be before the series start + 10 d (the brief's confirmation
    margin)."""
    n = len(ta)
    if n < 17:
        return None
    base = _med(mda[:6])
    thr = max(0.15, 2.0 * sig_d)

    def _persists(i):
        # A genuine rise stays up: the median 7-17 d ahead must
        # still clear base + 0.08. A telegraph high excursion (dwell
        # 2-5 d) or a restart transient (<=3 d) has returned by then,
        # so an early fire on one is skipped and the scan continues.
        ahead = [mda[j] for j in range(i, n)
                 if 7.0 <= ta[j] - ta[i] <= 17.0]
        if len(ahead) < 3:
            return True
        return _med(ahead) > base + 0.08

    for i in range(6, n - 10):
        if ta[i] - ta[0] < 10.0:
            continue
        m5 = _med(mda[i:i + 5])
        if m5 > base + thr and _persists(i):
            return ta[i]
        # Noisy slow rise: the 5-reading median dips below the bar
        # while the 10-reading median already clears it -- accept
        # when the local level is at least base + 0.12 as well (a
        # cycle bump at base + 0.09 never clears the 10-reading bar).
        if m5 > base + 0.12 and _med(mda[i:i + 10]) > base + thr \
                and _persists(i):
            return ta[i]
    # Fallback: one-sided sustained departure on a shorter window.
    for i in range(6, n - 3):
        if ta[i] - ta[0] < 10.0:
            continue
        if mda[i] > base + thr and _med(mda[i:i + 4]) > base + thr \
                and _persists(i):
            return ta[i]
    return None


def _scan(tf, mf, p):
    """Best step and best rise splits on the median-filtered fit series.
    Returns (step, rise) dicts with k, sse_ratio, shift/slope, onset idx."""
    n = len(tf)
    null_sse = _const_sse(_seg(p, 0, n))
    if null_sse <= 0:
        return None, None
    best_step = None
    best_rise = None
    for k in range(6, n - 6):
        pre = _seg(p, 0, k)
        post = _seg(p, k, n)
        sse_step = _const_sse(pre) + _const_sse(post)
        shift = post[5] / post[0] - pre[5] / pre[0]
        if best_step is None or sse_step < best_step[0]:
            best_step = (sse_step, k, shift)
        sse_rise = _const_sse(pre) + _lin_sse(post)
        if best_rise is None or sse_rise < best_rise[0]:
            # post slope of the linear fit
            nn, st, stt = post[0], post[1], post[2]
            det = nn * stt - st * st
            slope = 0.0
            if abs(det) > 1e-9:
                slope = (nn * post[6] - st * post[5]) / det
            best_rise = (sse_rise, k, slope)
    out_step = None
    if best_step is not None:
        sse, k, shift = best_step
        out_step = {"k": k, "ratio": sse / null_sse, "shift": shift}
    out_rise = None
    if best_rise is not None:
        sse, k, slope = best_rise
        out_rise = {"k": k, "ratio": sse / null_sse, "slope": slope,
                    "total": slope * (tf[-1] - tf[k])}
    return out_step, out_rise


def _spike_runs(ta, da, yr, sig_d, floor_ends, t_full, y_full):
    """Runs of the level-relative series elevated above zero that
    recover. A spike elevates every operating level at once, so it
    shows in the demeaned series while telegraph switching (which
    just moves between levels) does not. Recovery is judged on the
    demeaned level 3-15 d after the run, which must return near zero
    -- a step or rise never does. yr is the raw log value aligned
    with ta; t_full/y_full are the full raw series (floor readings
    included), used only for the end-of-series fallback below."""
    thr = max(0.15, 3.5 * sig_d)
    n = len(ta)
    mda = _roll_med(da, 5)
    # Runs on the raw series (strong spikes) AND on the median
    # series (weak spikes: a 0.2-dex spike hides under a 3.5-sigma
    # raw bar when sigma is 0.07-0.08, but the median filter cuts
    # the noise sigma ~in half so it clears a 0.12 bar). The median
    # filter kills 2-reading spikes (no majority), so both are
    # needed; overlapping ranges merge.
    thr_m = max(0.12, 1.5 * sig_d)
    spans = []
    for series, bar in ((da, thr), (mda, thr_m)):
        i = 0
        while i < n:
            if series[i] > bar:
                j = i
                while j < n and series[j] > bar \
                        and (j == i or ta[j] - ta[j - 1] <= 7.0):
                    j += 1
                spans.append((i, j - 1))
                i = j
            else:
                i += 1
    spans.sort()
    runs = []
    for (a, b) in spans:
        if runs and a <= runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], max(runs[-1][1], b))
        else:
            runs.append((a, b))
    # Telegraph guard: three or more strong runs means the series
    # keeps switching levels (telegraph), not one spike -- a genuine
    # spike is a one-off. (The demeaning normally removes telegraph;
    # this only fires when the level split failed.)
    strong = sum(1 for (a, b) in runs
                 if max(da[a:b + 1]) > max(0.25, 3.0 * sig_d))
    if strong >= 3:
        return []
    out = []
    for (a, b) in runs:
        peak = max(da[a:b + 1])
        elev = peak
        if elev < max(0.18, 4.0 * sig_d):
            continue
        # A spike is multi-reading: >=3 readings normally, but a
        # sparse 2-reading run spanning >=1.5 d also counts (the
        # brief asks for multi-day, not dense). A dense burst of
        # >=5 readings counts however short its span: 5 consecutive
        # readings above the bar cannot be noise, and uneven
        # sampling often packs a whole spike into one day.
        nrun = b - a + 1
        span = ta[b] - ta[a]
        if nrun < 3 and not (nrun == 2 and span >= 1.5):
            continue
        if nrun < 5 and span < 2.5:
            continue
        if span > 40.0:
            continue
        # Recovery: the median level 3-25 d after the run end must be
        # back near zero (within max(0.15, 0.4*elev): "fully or
        # mostly" recovered per the brief). The wide window catches a
        # rise masquerading as a spike (its level stays up for weeks);
        # if the window holds no readings (a gap after the spike),
        # fall back to the next readings however far.
        after = [da[k] for k in range(b + 1, n)
                 if 3.0 <= ta[k] - ta[b] <= 25.0]
        if len(after) < 3:
            after = [da[k] for k in range(b + 1, n)
                     if ta[k] - ta[b] >= 3.0][:8]
        if len(after) < 3:
            # End-of-series fallback: no demeaned readings follow the
            # run at all (a floor stretch swallows the tail). Judge
            # recovery on the raw series instead: the raw level after
            # the run must be back near the raw level before it. A
            # step followed by a floor looks the same, so this path
            # only fires for short runs (<= 20 d, the spike's own
            # duration range) -- a step's elevated run is longer.
            if span > 20.0:
                continue
            # The pre-spike baseline is the last readings before the
            # run, however far back (a gap often precedes the spike);
            # the post level is the raw readings 3-25 d after it.
            pre_raw = yr[max(0, a - 8):a]
            post_raw = [y_full[j] for j in range(len(t_full))
                        if 3.0 <= t_full[j] - ta[b] <= 25.0]
            if len(pre_raw) < 3 or len(post_raw) < 3:
                continue
            if _med(post_raw) > _med(pre_raw) + 0.15:
                continue
        elif _med(after) > max(0.15, 0.4 * elev):
            continue
        # Restart transient: starts right after a floor stretch or a
        # >5 d gap and decays within 3 d -> not a genuine spike.
        gap_before = ta[a] - (ta[a - 1] if a > 0 else ta[a])
        near_floor = any(0.0 <= ta[a] - fe <= 3.5 for fe in floor_ends)
        if (near_floor or gap_before > 5.0) and ta[b] - ta[a] < 4.0:
            continue
        out.append((a, b, peak, elev))
    return out


def _rule_c(t, y, active, glitch, floor_ends):
    """Rule C: 2-5 elevated ACTIVE readings clustered at the very end,
    midpoint-to-end < 7 d. Returns True when it triggers."""
    idx = [i for i in range(len(t)) if active[i] and not glitch[i]]
    if len(idx) < 10:
        return False
    core = idx[: max(10, int(0.7 * len(idx)))]
    base = _med([y[i] for i in core])
    # Walk back from the end while elevated (> base + 0.15).
    tail = []
    for i in reversed(idx):
        if y[i] > base + 0.15:
            tail.append(i)
        else:
            break
    if not (2 <= len(tail) <= 5):
        return False
    first_elev = tail[-1]
    pre_i = [i for i in idx if i < first_elev]
    if not pre_i:
        return False
    # The departure must START at the tail: if the series was already
    # elevated before it (a rise whose tail happens to be short),
    # this is not rule C.
    pre_tail = [y[i] for i in pre_i[-10:]]
    if pre_tail and _med(pre_tail) > base + 0.15:
        return False
    last_pre = t[pre_i[-1]]
    mid = 0.5 * (last_pre + t[first_elev])
    t_last = t[idx[-1]]
    if t_last - mid >= 7.0:
        return False
    # Restart transient: elevation right after a floor end / big gap.
    if any(0.0 <= t[first_elev] - fe <= 3.5 for fe in floor_ends):
        return False
    # Return to an earlier high regime: an earlier 10-reading window
    # whose median matches the tail level within 0.1 dex.
    tail_lvl = _med([y[i] for i in tail])
    for s in range(0, max(0, len(idx) - 12), 5):
        w = idx[s:s + 10]
        if w and abs(_med([y[i] for i in w]) - tail_lvl) <= 0.1:
            return False
    return True


def _step_onset(t, y, tf, yf, k, shift):
    """Step onset as a level crossing on the raw series. The fit set
    can have a long gap around the true onset (a floor stretch), so
    a contrast scan anchored on the split lands on a noise outlier
    inside the gap. Instead: the midpoint level between the pre- and
    post-split medians, the first reading that crosses it with at
    least 3 of the next 5 readings also above it (telegraph dips
    allowed), and the onset is the midpoint between that reading and
    the previous one -- the bracket the readings themselves imply.
    Falls back to the old median-contrast scan when no crossing is
    found."""
    pre_med = _med(yf[:k]) if k > 0 else _med(yf)
    mid = pre_med + 0.5 * shift
    n = len(t)
    lo = tf[k] - 5.0
    for j in range(1, n):
        if t[j] < lo:
            continue
        if y[j] < mid:
            continue
        nxt = [y[q] for q in range(j, min(n, j + 5))]
        if sum(1 for v in nxt if v >= mid) >= 3:
            return 0.5 * (t[j - 1] + t[j])
    # Fallback: median contrast around the split.
    s0 = 0.5 * (tf[k - 1] + tf[k])
    best, best_c = -1.0, s0
    m = len(tf)
    for ci in range(m):
        c = tf[ci]
        if c < s0 - 8.0 or c > s0 + 8.0:
            continue
        pre = [yf[i] for i in range(m) if c - 10.0 <= tf[i] < c]
        post = [yf[i] for i in range(m) if c <= tf[i] <= c + 10.0]
        if len(pre) < 3 or len(post) < 3:
            continue
        d = abs(_med(post) - _med(pre))
        if d > best:
            best, best_c = d, c
    return best_c


def _rise_onset(tf, tu, mf, k, walk, s_avg=None):
    """Rise onset. Primary: the departure walk on the demeaned series
    (computed by the caller). The SSE kink is only a fallback when
    the walk never fires: on slow noisy rises the kink is weakly
    identified, so it must never drag a good walk away from the
    departure it found."""
    n = len(tf)
    p = _prefix(tu, mf)
    best_lin = None
    best_quad = None
    for kk in range(6, n - 6):
        pre = _seg(p, 0, kk)
        post = _seg(p, kk, n)
        s_lin = _const_sse(pre) + _lin_sse(post)
        if best_lin is None or s_lin < best_lin[0]:
            best_lin = (s_lin, kk)
        s_quad = _const_sse(pre) + _quad_sse(post)
        if best_quad is None or s_quad < best_quad[0]:
            best_quad = (s_quad, kk)
    cands = []
    if best_lin is not None:
        cands.append(tf[best_lin[1]])
    if best_quad is not None:
        cands.append(tf[best_quad[1]])
    if not cands:
        return tf[k], None
    kink = _med(cands) if cands else None
    if walk is not None:
        # The walk fires when the level clears +0.15 dex, so on a
        # slow rise it lags; the kink extrapolates the whole post
        # slope back and lands earlier. Trust the kink only on a
        # slow rise (average slope < 0.015/day -- on a fast rise the
        # walk already anticipates and the kink lands too early, as
        # dev-1 showed) and only when it agrees with the walk's
        # region (3-15 d earlier): a kink far from the walk is the
        # fit chasing pre-change noise.
        if kink is not None and s_avg is not None and s_avg < 0.015 \
                and 3.0 <= walk - kink <= 15.0:
            return kink, kink
        return walk, kink
    return (kink if kink is not None else tf[k]), kink


def classify(ts, vs):
    pairs = sorted(zip(ts, vs))
    if not pairs:
        return "insufficient_data", None
    t = [p[0] for p in pairs]
    y = [math.log10(p[1]) if p[1] > 0 else -30.0 for p in pairs]
    n = len(y)
    if n < 4:
        return "insufficient_data", None
    active, fit, glitch, floor_ends, low_thr = _clean(t, y)
    at = [t[i] for i in range(n) if active[i]]
    if len(at) < 15 or (at[-1] - at[0] if len(at) > 1 else 0.0) < 14.0:
        return "insufficient_data", None
    tf = [t[i] for i in range(n) if fit[i]]
    yf = [y[i] for i in range(n) if fit[i]]
    if len(tf) < 15:
        return "insufficient_data", None
    # Level-relative series (all active readings, telegraph removed):
    # the walk, the spike detector and the plateau check all run here.
    ta, da = _demean(t, y, active, glitch, low_thr)
    yr = [y[i] for i in range(len(t)) if active[i] and not glitch[i]]
    mda = _roll_med(da, 5)
    sig_d = _mad_sigma([da[i] - mda[i] for i in range(len(da))])
    walk = _departure_walk(ta, mda, sig_d)
    mf = _roll_med(yf, 5)
    sig = _mad_sigma([yf[i] - mf[i] for i in range(len(yf))])
    # Centred/scaled time for the split fits: raw days make the
    # linear/quadratic normal equations ill-conditioned.
    tmid = 0.5 * (tf[0] + tf[-1])
    tsc = max(1.0, 0.5 * (tf[-1] - tf[0]))
    tu = [(x - tmid) / tsc for x in tf]
    p = _prefix(tu, mf)
    step, rise = _scan(tu, mf, p)
    # Standard errors from the real split counts, not fixed constants.
    nfit = len(tf)
    step_ok = False
    rise_ok = False
    if step is not None and step["shift"] > 0:
        k = step["k"]
        se = sig * math.sqrt(1.0 / k + 1.0 / (nfit - k))
        if (step["shift"] > max(0.06, 3.0 * se)
                and step["ratio"] < 0.92):
            step_ok = True
    if rise is not None and rise["slope"] > 0:
        k = rise["k"]
        se = sig * math.sqrt(1.0 / k + 1.0 / (nfit - k))
        if (rise["total"] > max(0.10, 3.0 * se)
                and rise["ratio"] < 0.92):
            rise_ok = True
    # Spike check first: a clean elevation + full recovery is a spike
    # whatever the split scan says (a step/rise cannot recover).
    spikes = _spike_runs(ta, da, yr, sig_d, floor_ends, t, y)
    label = None
    onset = None
    if spikes:
        # Try runs best-first (highest elevation): an early noise
        # run must not block a genuine later spike, and a run whose
        # onset fails confirmation (too little support) is skipped
        # for the next candidate instead of killing the label.
        for (a, b, peak, elev) in sorted(spikes, key=lambda r: -r[3]):
            # Onset: walk back from the run start while still elevated.
            s = a
            while s > 0 and da[s - 1] > 0.3 * elev \
                    and ta[a] - ta[s - 1] <= 4.0:
                s -= 1
            cand = ta[s]
            pre_n = sum(1 for x in t if x < cand)
            post_n = sum(1 for x in t if x >= cand)
            if pre_n < 6 or post_n < 7:
                continue
            # A spike overrides unless a much better step/rise starts
            # far away from it (a spike riding on a genuine step).
            override = True
            if step_ok and step is not None:
                if abs(tf[step["k"]] - ta[a]) > 25.0 \
                        and step["ratio"] < 0.30:
                    override = False
            if override:
                label, onset = "spike_recovery", cand
                break
    if label is None and (step_ok or rise_ok):
        # Winner by SSE ratio; a rise that plateaus is really a step.
        if step_ok and rise_ok:
            if rise["ratio"] <= step["ratio"]:
                win = "rise"
            else:
                win = "step"
        elif rise_ok:
            win = "rise"
        else:
            win = "step"
        if win == "rise":
            # Plateau check on the demeaned series from the detected
            # departure (the walk); if the walk never fired (a step
            # too small to cross it), from the step split instead --
            # never from the rise split, which can sit far before
            # the change. A rise keeps climbing (late third above
            # middle third); a step (even along a ramp) plateaus.
            if walk is not None:
                start_t = walk
            elif step_ok:
                start_t = tf[step["k"]]
            else:
                start_t = tf[rise["k"]]
            pos = 0
            while pos < len(ta) and ta[pos] < start_t:
                pos += 1
            post = mda[pos:]
            third = max(1, len(post) // 3)
            early = _med(post[:third])
            middle = _med(post[third:2 * third])
            late = _med(post[-third:])
            if step_ok and (late < early + 0.02 or late - middle < 0.03):
                win = "step"
        if win == "rise":
            label = "sustained_rise"
            s_avg = rise["total"] / max(1.0, tf[-1] - tf[rise["k"]])
            onset, kink = _rise_onset(tf, tu, mf, rise["k"], walk, s_avg)
            if walk is not None and abs(onset - walk) < 0.01:
                # The walk fires when the level clears +0.15 dex, so
                # on a slow rise it lags the true onset by
                # ~0.10/slope days; pull it back by that amount
                # (capped at 8 d), using the scan's average post-split
                # slope. Fast rises (slope >= 0.015/day) need no pull:
                # their walk already anticipates via the look-ahead.
                # (A kink onset already extrapolates, so it is never
                # pulled back as well.) The pull is floored at
                # kink - 4 d: the kink is the fit's own best split,
                # and a walk that was already on time (an accelerating
                # rise) must not be dragged far before it.
                if s_avg < 0.015:
                    back = min(8.0, 0.10 / max(s_avg, 0.005))
                    pulled = max(ta[0] + 10.0, walk - back)
                    if kink is not None:
                        pulled = max(pulled, kink - 4.0)
                    onset = pulled
        else:
            label = "step_stable"
            onset = _step_onset(t, y, tf, yf, step["k"], step["shift"])
    if label is not None:
        # Confirmation soft-gate: >=6 pre readings spanning >=10 d and
        # >=7 post readings spanning >=14 d; a change failing it is a
        # tail artefact, not a confirmed change. Counted on ALL
        # readings, as the brief's validity rule does -- a floor
        # stretch after the onset still counts as post-change support
        # (the readings exist, they are just low).
        pre = [x for x in t if x < onset]
        post = [x for x in t if x >= onset]
        pre_ok = len(pre) >= 6 and (pre[-1] - pre[0] >= 10.0
                                    if len(pre) > 1 else False)
        post_ok = len(post) >= 7 and (post[-1] - post[0] >= 14.0
                                      if len(post) > 1 else False)
        if not (pre_ok and post_ok):
            label, onset = None, None
    if label is None:
        # Drift guard: a slow global drift alone is not a change.
        if _rule_c(t, y, active, glitch, floor_ends):
            return "insufficient_data", None
        return "no_change", None
    return label, onset


def main():
    in_dir = "/input"
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as fh:
                case = json.loads(fh.read())
            label, onset = classify(case["timestamps"], case["values"])
        except Exception:
            label, onset = "insufficient_data", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
