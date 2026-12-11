# KN-Analytic: camera flight definitions.

"""kn-analytic FLIGHTS: scripted camera flights as DATA (flights.json next to this file), played by the director
in sim.py.

A flight = an ordered list of waypoints (poses, no timing) + a trigger. Timing comes from the music at play time: the
anchor waypoint lands on the anchor beat (a drop or the next section change), the time before it is split between the
segments by path length unless a waypoint says "beats", "dwell" holds a pose, waypoints after the anchor follow with
their own "beats" (default 2). Channels are interpolated with a cubic Hermite (Catmull-Rom tangents, zero at the ends
and at dwells); a segment may name an "ease" instead. Radius interpolates in log space, angles are unwrapped deltas.
"""
import json, math, os

PI = math.pi
R_PLUS = 0.5 + math.sqrt(0.25 - (0.997 * 0.5) ** 2 - (0.07 * 0.5) ** 2)
R_FLOOR = 0.52
R_CEIL = 80.0
EL_MAX = 80.0
ISCO = 0.5726
HOME_AZ = -177.8
AZ_LANDMARKS = {
    "home": HOME_AZ,
    "nebula_a": -178.0,
    "ring_nebula": -178.0,
    "helix": -41.0,
}
R_LANDMARKS = {"isco": ISCO, "horizon": R_FLOOR, "photon_shell": 1.3, "home": 30.0}
EASES = ("spline", "linear", "in", "out", "inout", "swing")
CHANNELS = ("lr", "el", "az", "yaw", "pitch", "roll")

FLIGHTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flights.json")

class FlightError(ValueError):
    pass

def load_flights(path=FLIGHTS_FILE):
    with open(path) as f:
        data = json.load(f)
    fl = data["flights"] if isinstance(data, dict) else data
    out = {}
    for d in fl:
        if "name" not in d or "path" not in d:
            raise FlightError("flight needs 'name' and 'path'")
        out[d["name"]] = d
    return out

def _num(v, what):
    try:
        return float(v)
    except (TypeError, ValueError):
        raise FlightError(f"{what}: not a number: {v!r}")

def _resolve_r(v, start_r, prev_r):
    if v is None:
        return prev_r
    if isinstance(v, str):
        s = v.strip().lower()
        if s == "keep":
            return start_r
        if s in R_LANDMARKS:
            return R_LANDMARKS[s]
        if s.startswith("horizon+") and s.endswith("%"):
            return R_PLUS * (1.0 + _num(s[8:-1], "r") / 100.0)
        if s.startswith("x"):
            return prev_r * _num(s[1:], "r")
        return _num(s, "r")
    return _num(v, "r")

def _resolve_angle(v, start, prev, kind):
    """kind: el | az | yaw | pitch | roll. Degrees in, degrees out. Strings: keep (the start value), mirror (el),
    side:N (el, N with the start's sign), +N / -N (relative to the PREVIOUS waypoint), landmark names (az)."""
    if v is None:
        return prev
    if isinstance(v, str):
        s = v.strip().lower()
        if s == "keep":
            return start
        if kind == "el" and s == "mirror":
            return -start
        if kind == "el" and s.startswith("side:"):
            n = _num(s[5:], "el")
            return math.copysign(n, start if start != 0.0 else 1.0)
        if kind == "az" and s in AZ_LANDMARKS:
            return AZ_LANDMARKS[s]
        if s[:1] in "+-" and s[1:].replace(".", "", 1).isdigit():
            return prev + _num(s, kind)
        return _num(s, kind)
    return _num(v, kind)

def resolve_path(flight, start):
    """start: dict r, el, az, yaw, pitch, roll (Rs and DEGREES) = the pose the flight begins from.
    Returns a list of waypoints with absolute values (same units) plus timing hints."""
    out = []
    prev = dict(start)
    for i, wp in enumerate(flight["path"]):
        w = dict(
            r=_resolve_r(wp.get("r"), start["r"], prev["r"]),
            el=_resolve_angle(wp.get("el"), start["el"], prev["el"], "el"),
            az=_resolve_angle(wp.get("az"), start["az"], prev["az"], "az"),
            yaw=_resolve_angle(wp.get("yaw"), start.get("yaw", 0.0), prev["yaw"], "yaw"),
            pitch=_resolve_angle(wp.get("pitch"), start.get("pitch", 0.0), prev["pitch"], "pitch"),
            roll=_resolve_angle(wp.get("roll"), start.get("roll", 0.0), prev["roll"], "roll"),
            dwell=_num(wp.get("dwell", 0.0), "dwell"),
            beats=(_num(wp["beats"], "beats") if "beats" in wp else None),
            anchor=bool(wp.get("anchor", False)),
            ease=str(wp.get("ease", "spline")).lower(),
        )
        if i == 0:
            w["beats"] = None
        if w["ease"] not in EASES:
            raise FlightError(f"{flight['name']} waypoint {i}: unknown ease {w['ease']!r} (one of {', '.join(EASES)})")
        if not (R_FLOOR - 1e-9 <= w["r"] <= R_CEIL + 1e-9):
            raise FlightError(f"{flight['name']} waypoint {i}: r {w['r']:.3f} outside {R_FLOOR}..{R_CEIL}")
        if abs(w["el"]) > EL_MAX + 1e-9:
            raise FlightError(f"{flight['name']} waypoint {i}: elevation {w['el']:.1f} outside +-{EL_MAX}")
        if w["dwell"] < 0.0 or (w["beats"] is not None and w["beats"] <= 0.0):
            raise FlightError(f"{flight['name']} waypoint {i}: dwell/beats must be positive")
        out.append(w)
        prev = w
    if len(out) < 2:
        raise FlightError(f"{flight['name']}: a flight needs at least 2 waypoints")
    if sum(1 for w in out if w["anchor"]) > 1:
        raise FlightError(f"{flight['name']}: more than one anchor")
    return out

def _effort(a, b):
    """path length between two resolved waypoints, in 'beats of comfortable motion'"""
    return (abs(math.log(b["r"] / a["r"])) * 1.5 + abs(b["el"] - a["el"]) / 30.0 + abs(b["az"] - a["az"]) / 60.0
            + abs(b["yaw"] - a["yaw"]) / 60.0 + abs(b["pitch"] - a["pitch"]) / 60.0 + abs(b["roll"] - a["roll"]) / 45.0)

def min_lead(flight, start):
    """beats the part before the anchor needs at least (explicit beats + dwells + 1 per free segment)"""
    wps = resolve_path(flight, start)
    ia = next((i for i, w in enumerate(wps) if w["anchor"]), len(wps) - 1)
    need = 0.0
    for i in range(1, ia + 1):
        need += wps[i]["beats"] if wps[i]["beats"] is not None else 1.0
    need += sum(w["dwell"] for w in wps[:ia + 1])
    return need

def build_timeline(flight, start, now_beat, anchor_beat):
    """Assign a beat to every waypoint (and dwell end). Returns (keys, meta): keys = list of dict(t, lr, el, az, yaw,
    pitch, roll, ease, hold) in radians / log r; meta = dict(min_r, anchor_i, end_beat)."""
    wps = resolve_path(flight, start)
    ia = next((i for i, w in enumerate(wps) if w["anchor"]), len(wps) - 1)
    lead = anchor_beat - now_beat
    fixed = sum(wps[i]["beats"] for i in range(1, ia + 1) if wps[i]["beats"] is not None)
    dwell_before = sum(w["dwell"] for w in wps[:ia + 1]) - wps[ia]["dwell"]
    free_idx = [i for i in range(1, ia + 1) if wps[i]["beats"] is None]
    free_budget = lead - fixed - dwell_before
    if free_idx:
        eff = [max(_effort(wps[i - 1], wps[i]), 1e-3) for i in free_idx]
        tot = sum(eff)
        scale = max(free_budget, 0.5 * len(free_idx)) / tot
        durs = {i: max(e * scale, 0.5) for i, e in zip(free_idx, eff)}
    else:
        durs = {}
    keys = []
    t = now_beat
    min_r = wps[0]["r"]

    def push(w, t, hold):
        keys.append(dict(t=t, lr=math.log(w["r"]), el=math.radians(w["el"]), az=math.radians(w["az"]), yaw=math.radians(w["yaw"]),
                         pitch=math.radians(w["pitch"]), roll=math.radians(w["roll"]), ease=w["ease"], hold=hold))

    push(wps[0], t, wps[0]["dwell"] > 0.0)
    if wps[0]["dwell"] > 0.0:
        t += wps[0]["dwell"]; push(wps[0], t, True)
    for i in range(1, len(wps)):
        w = wps[i]
        if i <= ia:
            d = w["beats"] if w["beats"] is not None else durs[i]
        else:
            d = w["beats"] if w["beats"] is not None else 2.0
        t += d
        if i == ia:
            t = anchor_beat - w["dwell"] if w["dwell"] > 0.0 else anchor_beat
        push(w, t, w["dwell"] > 0.0)
        if w["dwell"] > 0.0:
            t += w["dwell"]; push(w, t, True)
        min_r = min(min_r, w["r"])
    for k in range(1, len(keys)):
        if keys[k]["t"] <= keys[k - 1]["t"]:
            keys[k]["t"] = keys[k - 1]["t"] + 0.25
    return keys, dict(min_r=min_r, anchor_i=ia, end_beat=keys[-1]["t"], start_beat=keys[0]["t"])

def _swing_f(sb, pre=1.0, end=2.0, p=0.5):
    A_ = pre * 13.0 / 35.0
    B_ = end / (p + 1.0)
    tot = A_ + B_
    if sb <= -pre:
        return 0.0
    if sb < 0.0:
        x = (sb + pre) / pre
        return pre * (1.8 * x ** 5 - 2.0 * x ** 6 + (4.0 / 7.0) * x ** 7) / tot
    if sb >= end:
        return 1.0
    return (A_ + B_ * (1.0 - (1.0 - sb / end) ** (p + 1.0))) / tot

def _ease(u, name):
    u = min(max(u, 0.0), 1.0)
    if name == "linear":
        return u
    if name == "in":
        return u * u * u
    if name == "out":
        return 1.0 - (1.0 - u) ** 3
    if name == "swing":
        return _swing_f(-1.0 + 3.0 * u)
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)

def eval_keys(keys, beat):
    """pose dict (lr, el, az, yaw, pitch, roll; radians / log r) at `beat`, clamped to the flight's span"""
    if beat <= keys[0]["t"]:
        return {c: keys[0][c] for c in CHANNELS}
    if beat >= keys[-1]["t"]:
        return {c: keys[-1][c] for c in CHANNELS}
    i = 0
    while keys[i + 1]["t"] < beat:
        i += 1
    k0, k1 = keys[i], keys[i + 1]
    dt = k1["t"] - k0["t"]
    u = (beat - k0["t"]) / dt
    out = {}
    if k1["ease"] != "spline" or k0["hold"] or k1["hold"]:
        w = _ease(u, k1["ease"] if k1["ease"] != "spline" else "inout")
        for c in CHANNELS:
            out[c] = k0[c] + (k1[c] - k0[c]) * w
        return out
    h00 = 2 * u ** 3 - 3 * u ** 2 + 1; h10 = u ** 3 - 2 * u ** 2 + u; h01 = -2 * u ** 3 + 3 * u ** 2; h11 = u ** 3 - u ** 2
    for c in CHANNELS:
        m0 = 0.0 if (i == 0 or k0["hold"]) else (k1[c] - keys[i - 1][c]) / (k1["t"] - keys[i - 1]["t"])
        m1 = 0.0 if (i + 2 >= len(keys) or k1["hold"]) else (keys[i + 2][c] - k0[c]) / (keys[i + 2]["t"] - k0["t"])
        out[c] = h00 * k0[c] + h10 * m0 * dt + h01 * k1[c] + h11 * m1 * dt
    return out

def trigger_matches(flight, kind, lead=None, r=None, energy=None, section_beats=None):
    """kind: drop | change | manual. Checks the trigger block's bands."""
    tr = flight.get("trigger", {})
    if tr.get("on", "manual") != kind:
        return False
    if kind == "drop" and lead is not None:
        lo, hi = tr.get("lead_beats", [8.0, 64.0])
        if not (lo <= lead <= hi):
            return False
    if kind == "change" and section_beats is not None and section_beats < tr.get("min_section_beats", 24.0):
        return False
    if r is not None:
        if "r_max" in tr and r > tr["r_max"]:
            return False
        if "r_min" in tr and r < tr["r_min"]:
            return False
    if energy is not None and "energy" in tr:
        lo, hi = tr["energy"]
        if not (lo <= energy <= hi):
            return False
    return True
