"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR (default /input) and writes {"label": ..., "onset_time": ...}
per matching .out file in MAKEFUN_OUTPUT_DIR (default /output).
Stdlib only, deterministic, O(n log n). Labels: sustained_rise, step_stable,
spike_recovery, no_change, insufficient_data.
"""
import bisect
import json
import math
import os


def _med(a):
    a = sorted(a)
    n = len(a)
    m = n // 2
    return a[m] if n % 2 else 0.5 * (a[m - 1] + a[m])


def _trail_med(y, w):
    """Trailing-window median (window shrinks at the start)."""
    out, win = [], []
    for i, v in enumerate(y):
        bisect.insort(win, v)
        if len(win) > w:
            del win[bisect.bisect_left(win, y[i - w])]
        out.append(_med(win))
    return out


def _cent_med(y, w):
    """Centered-window median (no lag, for onset refinement)."""
    h = w // 2
    out = []
    for i in range(len(y)):
        out.append(_med(y[max(0, i - h):i + h + 1]))
    return out


def _refine_onset(ta, s, dep):
    """Change-point fit on the trailing-median series: flat before the break,
    then a CONTINUOUS rise (line starting at the pre level) or a step
    (flat at a new level) after it. The trailing median lags the true
    onset, but a plain two-piece fit is unidentifiable for a gradual rise
    (any break in the flat region fits a short post window equally well),
    so the post window is long (40 readings) and the rise model is forced
    continuous at the break — an early break then misfits the flat stretch
    before the rise. The series used is the trailing median, which is
    robust to isolated floor-glitch readings that corrupt a centered
    median (dev-6 floor dips made the centered fit pick t=32)."""
    n = len(s)
    lo = max(6, dep - 25)
    hi = min(n - 8, dep + 5)
    if hi <= lo:
        return dep
    best = None
    for k in range(lo, hi + 1):
        pre = s[max(0, k - 25):k]
        post = s[k:min(n, k + 40)]
        if len(pre) < 5 or len(post) < 5:
            continue
        a = sum(pre) / len(pre)
        sse_pre = sum((x - a) ** 2 for x in pre)
        tp = ta[k:min(n, k + 40)]
        t0 = ta[k]
        # continuous rise: line through (t0, a) with slope fit on post
        num = sum((tp[j] - t0) * (post[j] - a) for j in range(len(post)))
        den = sum((tp[j] - t0) ** 2 for j in range(len(post)))
        sse_lin = None
        if den > 0:
            m = num / den
            if m > 0:
                sse_lin = sse_pre + sum((post[j] - (a + m * (tp[j] - t0))) ** 2
                                        for j in range(len(post)))
        # step: flat post at its own mean
        b = sum(post) / len(post)
        sse_step = sse_pre + sum((x - b) ** 2 for x in post)
        s2 = sse_step if sse_lin is None else (sse_lin if sse_lin < sse_step
                                                else sse_step)
        if best is None or s2 < best[0]:
            best = (s2, k)
    return best[1] if best else dep


def _floor_cut(v):
    """Split off low inactive (floor) readings, if a clear gap separates them.

    The split is accepted only when the log gap below the median is >= log(1.5)
    and the low cluster's max is <= 20% of the series max, so a genuine low
    plateau of a step is not mistaken for floor.
    """
    sv = sorted(v)
    med = _med(v)
    best, bi = 0.0, -1
    for i in range(len(sv) - 1):
        if sv[i] >= med or sv[i] <= 0:
            if sv[i] >= med:
                break
            continue
        g = math.log(sv[i + 1] / sv[i])
        if g > best:
            best, bi = g, i
    if bi >= 0 and best >= math.log(1.5) and sv[bi] / sv[-1] <= 0.2:
        return sv[bi]
    return None


def _active(t, v, cut):
    """True for active readings. Isolated floor-valued readings surrounded by
    active readings within 3 days are glitches during active periods: active."""
    act = [cut is None or x > cut for x in v]
    if cut is None:
        return act
    idx = [i for i, a in enumerate(act) if a]
    for i, a in enumerate(act):
        if a:
            continue
        j = bisect.bisect_left(idx, i)
        b = idx[j - 1] if j > 0 else None
        c = idx[j] if j < len(idx) else None
        if b is not None and c is not None and t[i] - t[b] <= 3.0 and t[c] - t[i] <= 3.0:
            act[i] = True
    return act


def _short_spike(ta, y, L0, sig):
    """Fallback for brief elevations the wide median misses: one isolated
    elevation (w=5 median) that returns to baseline is a spike; repeated
    elevations are cycles, not a change."""
    na = len(y)
    s5 = _trail_med(y, 5)
    sig5 = max(0.02, min(0.5, 1.4826 * _med([abs(y[i] - s5[i]) for i in range(na)])))
    thr2 = max(0.35, 4.0 * sig5)
    runs, k = [], 0
    while k < na:
        if s5[k] > L0 + thr2:
            j = k
            while j < na and s5[j] > L0 + thr2:
                j += 1
            runs.append((k, j - 1))
            k = j
        else:
            k += 1
    if len(runs) != 1:
        return "no_change", None
    a, b = runs[0]
    if b - a + 1 < 3 or ta[b] - ta[a] < 1.5:
        return "no_change", None
    if _med(y[(3 * na) // 4:]) > L0 + max(0.25, 2.0 * sig):
        return "no_change", None
    oi = a
    for k in range(a, b + 1):
        if y[k] > L0 + 0.5 * thr2:
            oi = k
            break
    return "spike_recovery", round(ta[oi], 4)


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    act = _active(t, v, _floor_cut(v))
    ta = [t[i] for i in range(n) if act[i]]
    va = [v[i] for i in range(n) if act[i]]
    na = len(ta)
    if na < 15 or ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    y = [math.log(x) for x in va]
    w = 9 if na >= 25 else (7 if na >= 15 else 5)
    s = _trail_med(y, w)
    sig = max(0.02, min(0.5, 1.4826 * _med([abs(y[i] - s[i]) for i in range(na)])))
    L0 = _med(s[:12])
    thr = max(0.17, 2.5 * sig)
    start = na
    for i in range(na):
        if i >= 6 and ta[i] - ta[0] >= 10.0:
            start = i
            break
    if start >= na:
        return "no_change", None
    dep = None
    for i in range(start, na):
        if s[i] > L0 + thr and sum(1 for x in s[i:i + 5] if x > L0 + thr) >= 3:
            dep = i
            break
    if dep is None:
        return _short_spike(ta, y, L0, sig)
    lo = max(0, dep - 13)
    hi = max(lo + 1, dep - 3)
    lpre = _med(y[lo:hi])
    oi = _refine_onset(ta, s, dep)
    onset = ta[oi]
    rend = L0 + 0.75 * thr
    r = oi
    for k in range(oi, na):
        if s[k] > rend:
            r = k
    npost = na - oi
    spost = ta[-1] - ta[oi]
    raw_elev = sum(1 for k in range(oi, r + 1) if y[k] > lpre + 0.5 * thr)
    run_days = ta[r] - ta[oi] if r > oi else 0.0
    # Spike vs step/rise: a spike's level falls back well below its peak
    # (first third of the post-onset segment vs last third). The old test
    # compared the tail to the pre-change baseline, which fails when the
    # recovery is only partial (dev-7: tail -1.05 vs baseline -1.53,
    # peak -0.69 — a real spike, but the old test called it a rise).
    q3 = max(1, npost // 3)
    peak_lev = _med(s[oi:oi + q3])
    end_lev = _med(s[na - q3:])
    decline = peak_lev - end_lev
    if peak_lev - L0 > thr and decline >= max(0.25, 0.3 * (peak_lev - L0)):
        if raw_elev < 5 or run_days < 1.5:
            return "no_change", None
        big = L0 + max(thr, 0.5)
        runs, inrun = 0, False
        for k in range(na):
            if s[k] > big and not inrun:
                runs += 1
                inrun = True
            elif s[k] <= big:
                inrun = False
        if runs > 1:
            return "no_change", None
        if npost >= 7 and spost >= 14.0:
            return "spike_recovery", round(onset, 4)
        return "insufficient_data", None
    if npost >= 7 and spost >= 14.0:
        q = max(3, npost // 4)
        slev = _med(y[oi + 2:oi + 2 + q])
        elev = _med(y[na - q:])
        if (elev - slev) >= max(0.15, 0.3 * (slev - L0)):
            return "sustained_rise", round(onset, 4)
        m = max(3, (2 * npost) // 5)
        # Slope on the smoothed series, not raw y: isolated floor-glitch
        # readings (log -1.6..-2.8) inside an active stretch poison a raw
        # regression (dev-6: slope*span 1.40 on a flat plateau).
        ys, ts = s[na - m:], ta[na - m:]
        mt = sum(ts) / len(ts)
        my = sum(ys) / len(ys)
        num = sum((ts[j] - mt) * (ys[j] - my) for j in range(len(ts)))
        den = sum((ts[j] - mt) ** 2 for j in range(len(ts)))
        if den > 0 and (num / den) * (ts[-1] - ts[0]) >= 0.15:
            return "sustained_rise", round(onset, 4)
        return "step_stable", round(onset, 4)
    return "insufficient_data", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        try:
            with open(os.path.join(in_dir, name), encoding="utf-8") as f:
                d = json.load(f)
            label, onset = classify(d["timestamps"], d["values"])
        except Exception:
            label, onset = "no_change", None
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
