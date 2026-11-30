import json, math, os, statistics
med = statistics.median

def mean(a):
    return sum(a) / len(a)

def slope(ts, ys):
    n = len(ts)
    if n < 2:
        return 0.0
    mx = sum(ts) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in ts)
    sxy = sum((x - mx) * (y - my) for x, y in zip(ts, ys))
    return sxy / sxx if sxx else 0.0

def floor_split(y):
    """Split low inactive (floor) readings from active ones in log10 space."""
    s = sorted(y)
    m = med(y)
    bi, bg = -1, 0.0
    for i in range(len(s) - 1):
        if s[i + 1] > m:
            break
        if s[i + 1] - s[i] > bg:
            bg, bi = s[i + 1] - s[i], i
    if bi >= 0 and bg > 0.15:
        thr = (s[bi] + s[bi + 1]) / 2
        if sum(1 for v in y if v <= thr) < 0.7 * len(y) and thr < m - 0.25:
            return thr
    return None

def glitch_free(t, y):
    """Drop isolated spikes: far from both neighbours, neighbours agree."""
    keep_t, keep_y = [], []
    n = len(t)
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        nb = [y[j] for j in range(lo, hi) if j != i]
        if len(nb) >= 2 and abs(y[i] - med(nb)) > 0.4:
            # only if the neighbours on both sides agree with each other
            left = [y[j] for j in range(max(0, i - 2), i)]
            right = [y[j] for j in range(i + 1, min(n, i + 3))]
            if left and right and abs(med(left) - med(right)) < 0.2:
                continue
        keep_t.append(t[i])
        keep_y.append(y[i])
    return keep_t, keep_y

def best_step(xs, ys):
    """Best single step (constant -> constant) by SSE, O(n) via prefix sums."""
    n = len(xs)
    sy = [0.0]
    sy2 = [0.0]
    for v in ys:
        sy.append(sy[-1] + v)
        sy2.append(sy2[-1] + v * v)
    tot = sy2[n] - sy[n] * sy[n] / n
    best = None
    for k in range(1, n):
        s1 = sy2[k] - sy[k] * sy[k] / k
        m = n - k
        s2 = (sy2[n] - sy2[k]) - (sy[n] - sy[k]) ** 2 / m
        sse = s1 + s2
        if best is None or sse < best[0]:
            best = (sse, k, (sy[n] - sy[k]) / m - sy[k] / k)
    return tot, best

def best_rise(xs, ys):
    """Best flat -> linear-rise (continuous at onset) by SSE, O(n) via prefix sums."""
    n = len(xs)
    sy = [0.0]
    sy2 = [0.0]
    st = [0.0]
    st2 = [0.0]
    sty = [0.0]
    for x, v in zip(xs, ys):
        sy.append(sy[-1] + v)
        sy2.append(sy2[-1] + v * v)
        st.append(st[-1] + x)
        st2.append(st2[-1] + x * x)
        sty.append(sty[-1] + x * v)
    tot = sy2[n] - sy[n] * sy[n] / n
    best = None
    for k in range(1, n):
        pm = sy[k] / k
        sse_pre = sy2[k] - sy[k] * sy[k] / k
        m = n - k
        t0 = xs[k]
        ct = st[n] - st[k]
        ct2 = st2[n] - st2[k]
        cy = sy[n] - sy[k]
        cty = sty[n] - sty[k]
        cy2 = sy2[n] - sy2[k]
        num = cty - pm * ct - t0 * cy + pm * t0 * m
        den = ct2 - 2 * t0 * ct + t0 * t0 * m
        sl = num / den if den > 0 else 0.0
        if sl < 0:
            sl = 0.0
        base = cy2 - 2 * pm * cy + pm * pm * m
        sse_post = base - sl * sl * den
        sse = sse_pre + sse_post
        if best is None or sse < best[0]:
            best = (sse, k, sl)
    return tot, best

def bins5(t, y):
    b = {}
    for tt, yy in zip(t, y):
        b.setdefault(int((tt - t[0]) // 5), []).append((tt, yy))
    return [(med([x[0] for x in v]), med([x[1] for x in v])) for _, v in sorted(b.items())]

def slope_onset(t, y, w=12):
    """Earliest time a 12-point forward slope jumps and stays high."""
    n = len(t)
    for k in range(w, n - w):
        sp = slope(t[k - w:k], y[k - w:k])
        so = slope(t[k:k + w], y[k:k + w])
        if so > 0.012 and so - sp > 0.008 and med(y[k:k + w]) - med(y[k - w:k]) > 0.08:
            return t[k]
    return None

def classify(t, y):
    n = len(t)
    if n < 15 or t[-1] - t[0] < 14:
        return "insufficient_data", None
    ct, cy = glitch_free(t, y)
    if len(ct) < 4:
        ct, cy = t, y
    B = bins5(ct, cy)
    if len(B) < 4:
        return "no_change", None
    bx = [b[0] for b in B]
    by = [b[1] for b in B]
    my = mean(by)
    s0 = sum((v - my) ** 2 for v in by)
    _, bs = best_step(bx, by)
    _, br = best_rise(bx, by)
    _, bs_pt = best_step(ct, cy)
    _, br_pt = best_rise(ct, cy)
    # spike: binned peak well above pre, end back near pre
    k = bs[1]
    pre_med = med(by[:k])
    post = by[k:]
    peak = max(post)
    end_med = med(post[-2:])
    if bs[2] > 0.10 and peak - pre_med > 0.15 and abs(end_med - pre_med) < 0.18 and peak - end_med > 0.15:
        return check_confirm(ct, "spike_recovery", ct[bs_pt[1]])
    # step: persistent plateau, flat after the move
    post_slope = slope(bx[k:], by[k:]) if len(post) >= 2 else 0.0
    if abs(bs[2]) > 0.05 and s0 - bs[0] > 0.4 * s0 and abs(post_slope) < 0.006:
        return check_confirm(ct, "step_stable", ct[bs_pt[1]])
    # sustained rise: keeps climbing to the end
    if br[2] > 0.008 and br[2] * (bx[-1] - bx[br[1]]) > 0.25 and s0 - br[0] > 0.4 * s0:
        onset = slope_onset(ct, cy) or ct[br_pt[1]]
        return check_confirm(ct, "sustained_rise", onset)
    if abs(bs[2]) > 0.08 and s0 - bs[0] > 0.5 * s0:
        return check_confirm(ct, "step_stable", ct[bs_pt[1]])
    return "no_change", None

def check_confirm(t, label, onset):
    """Confirmed change needs >=6 pre readings spanning >=10d and >=7 post
    spanning >=14d; a 2-5 reading tail departure under 7d is insufficient."""
    pre = [x for x in t if x < onset]
    post = [x for x in t if x >= onset]
    if len(post) <= 5 and post and post[-1] - post[0] < 7 and len(pre) >= 6:
        return "insufficient_data", None
    if len(pre) < 6 or (pre and pre[-1] - pre[0] < 10) or len(post) < 7 or (post and post[-1] - post[0] < 14):
        return "no_change", None
    return label, onset

def solve(data):
    ts = [float(x) for x in data["timestamps"]]
    vs = [math.log10(max(float(x), 1e-12)) for x in data["values"]]
    thr = floor_split(vs)
    if thr is None:
        act_t, act_y = ts, vs
    else:
        act_t = [t for t, v in zip(ts, vs) if v > thr]
        act_y = [v for v in vs if v > thr]
    if len(act_t) < 15 or act_t[-1] - act_t[0] < 14:
        return {"label": "insufficient_data", "onset_time": None}
    label, onset = classify(act_t, act_y)
    return {"label": label, "onset_time": onset}

def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    for name in sorted(os.listdir(ind)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(ind, name), encoding="utf-8") as f:
            data = json.loads(f.read())
        res = solve(data)
        with open(os.path.join(outd, name[:-3] + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")

if __name__ == "__main__":
    main()
