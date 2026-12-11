# KN-Analytic: gamepad orbit camera for the renderer's compute step.

"""kn-analytic.mp camera stage: no kernels, it turns an Xbox-style gamepad (api.inputs["xb"]) into an ORBIT camera
around the hole, published as u_cam_pose = (r, theta, phi, 0) in Rs / Boyer-Lindquist radians.
  right stick  = orbit (x: azimuth, y: elevation over the disk)
  left stick y = dolly in/out (log radius), RT/LT = dolly too (RT in, LT out); left stick x = azimuth as well
  D-pad        = free look (yaw / pitch away from the hole, held); X = look straight away from the hole, B = look at it
  (director on: X = play FLIGHT_X; flights.json = the scripted camera flights, flight.txt = play one by name now)
Radius floor CAM_RMIN just above the horizon (0.52 Rs; radial case 1 handles cameras inside the photon shell),
ceiling CAM_RMAX 80. The sticks drive a velocity with CAM_TAU inertia; dead zone DEAD 0.12.
"""
import importlib, math, os, random, sys
_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)
import flights as FL
FL = importlib.reload(FL)

POSE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose.txt")
POSE_NOW_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_now.txt")

CAM_RMIN, CAM_RMAX = 0.52, 80.0
LOOK_RATE = 1.4
LOOK_BUTTON_AWAY, LOOK_BUTTON_HOLE = "x", "b"
DISK_SPEED_IDLE = 0.6
DISK_SPEED_BASS = 6.0

AUTO_BUTTON = "y"
AUTO_START = True
AUTO_ENERGY_TAU = 3.0
AUTO_AZ_RATE = (0.04, 0.22)
AUTO_BREATH = (3.0, 31.0)
AUTO_RMIN = 9.0
AUTO_DIR = -1.0
SWING_PRE, SWING_END, SWING_P = 1.0, 2.0, 0.5
SWING_AZ = (0.9, 2.4)
SHOT_R_MAX = 38.0
SHOT_EL_MAX = 72.0
SHOT_EL_MIN = 4.0
SHOT_MIN_DLOGR = 0.35
SHOT_MIN_DEL = 18.0
SHOT_ENERGY_PULL = 0.35
SHOT_ROLL_CHANCE = 0.4
SHOT_ROLL_MAX = 35.0
FLIGHT_X = "horizon_dive"
FLIGHT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flight.txt")
YAW_RELAX_S = 2.0
RFLOOR_RELAX_S = 1.5
DROP_AZ = 1.6
LIVE_RETARGET_S = 90.0
RATE_ORBIT = 0.9
RATE_ZOOM = 1.2
CAM_TAU = 0.18
DEAD = 0.12
HOME = dict(r=30.0, th=0.5 * math.pi - 0.5, ph=-3.103562)

def _dz(v):
    v = float(v)
    if abs(v) < DEAD:
        return 0.0
    return (abs(v) - DEAD) / (1.0 - DEAD) * (1.0 if v > 0 else -1.0)

def setup(api):
    s = api.state
    s["cam"] = dict(HOME)
    s["vel"] = [0.0, 0.0, 0.0]
    try:
        s["pose_mtime"] = os.path.getmtime(POSE_FILE)
    except OSError:
        s["pose_mtime"] = 0.0
    s["clock"] = 0.0
    s["auto"] = dict(on=AUTO_START, prs=None, energy=0.0, t=0.0, since=0.0, last_change=None, pockets={}, pocket_seq=0,
                     swings=[], base=None, drop_armed=None, sched=None, err=False)
    s["flights"], s["flights_mtime"] = _load_flights()
    try:
        s["flight_mtime"] = os.path.getmtime(FLIGHT_FILE)
    except OSError:
        s["flight_mtime"] = 0.0
    api.render_uniform("u_diskClock", 0.0)
    api.render_uniform("u_cam_pose", (HOME["r"], HOME["th"], HOME["ph"], 0.0))

def _load_flights():
    try:
        return FL.load_flights(), os.path.getmtime(FL.FLIGHTS_FILE)
    except Exception as e:
        print(f"kn_analytic flights.json: {e!r}", flush=True)
        return None, 0.0

def step(api, dt):
    s = api.state
    c, v = s["cam"], s["vel"]
    try:
        mt = os.path.getmtime(POSE_FILE)
        if mt != s["pose_mtime"]:
            s["pose_mtime"] = mt
            f = [float(x) for x in open(POSE_FILE).read().split()[:5]]
            r_, el, az = f[:3]
            c.update(r=min(max(r_, CAM_RMIN), CAM_RMAX), th=0.5 * math.pi - math.radians(el), ph=math.radians(az))
            if len(f) >= 5:
                s["look"] = [math.radians(f[3]), math.radians(f[4])]
            v[:] = [0.0, 0.0, 0.0]
            s["auto"]["on"] = False
    except (OSError, ValueError):
        pass
    xb = api.inputs.get("xb") or {}
    ls = xb.get("ls") or [0.0, 0.0]
    rs = xb.get("rs") or [0.0, 0.0]
    try:
        mt = os.path.getmtime(FL.FLIGHTS_FILE)
        if mt != s["flights_mtime"]:
            fl, s["flights_mtime"] = _load_flights()
            if fl is not None:
                s["flights"] = fl
                print(f"kn_analytic flights.json reloaded: {', '.join(fl)}", flush=True)
        mt = os.path.getmtime(FLIGHT_FILE)
        if mt != s["flight_mtime"]:
            s["flight_mtime"] = mt
            name = open(FLIGHT_FILE).read().split()[0]
            s["auto"]["force_flight"] = name
            s["auto"]["on"] = True
    except (OSError, IndexError):
        pass
    look = s.setdefault("look", [0.0, 0.0])
    hat = xb.get("hat") or [0, 0]
    look[0] = (look[0] + float(hat[0]) * LOOK_RATE * dt + math.pi) % (2.0 * math.pi) - math.pi
    look[1] = min(max(look[1] - float(hat[1]) * LOOK_RATE * dt, -0.5 * math.pi), 0.5 * math.pi)
    prs = xb.get("press") or {}
    lp = s.setdefault("look_prs", {})
    for btn, tgt in ((LOOK_BUTTON_AWAY, [math.pi, 0.0]), (LOOK_BUTTON_HOLE, [0.0, 0.0])):
        cnt = int(prs.get(btn, 0))
        if lp.get(btn) is not None and cnt != lp[btn]:
            if btn == LOOK_BUTTON_AWAY and s["auto"]["on"]:
                s["auto"]["force_flight"] = FLIGHT_X
            else:
                look[:] = tgt
        lp[btn] = cnt
    api.render_uniform("u_kn_look", (look[0], look[1]))
    au = api.inputs.get("audio") or {}
    A = s["auto"]
    cnt = int((xb.get("press") or {}).get(AUTO_BUTTON, 0))
    if A["prs"] is not None and cnt != A["prs"]:
        A["on"] = not A["on"]
        print(f"kn_analytic AUTO CAM {'ON' if A['on'] else 'OFF'}", flush=True)
    A["prs"] = cnt
    if A["on"]:
        A["flights_ref"] = s.get("flights") or {}
        try:
            _director(c, v, A, au, dt)
        except Exception as e:
            if not A["err"]:
                print(f"kn_analytic director error: {e!r}", flush=True); A["err"] = True
            A["on"] = False
        api.render_uniform("u_cam_pose", (c["r"], c["th"], c["ph"], c.get("roll", 0.0)))
        api.render_uniform("u_kn_look", (_wrap(look[0] + c.get("yaw", 0.0)), look[1] + c.get("pitch", 0.0)))
        bass = min(max(float(au.get("u_bass", 0.0) or 0.0), 0.0), 1.0)
        s["clock"] += dt * (DISK_SPEED_IDLE + DISK_SPEED_BASS * bass ** 3)
        api.render_uniform("u_diskClock", s["clock"])
        _pose_readout(s, c, look, True)
        return
    want = [
        (_dz(rs[0]) + _dz(ls[0])) * RATE_ORBIT,
        _dz(rs[1]) * RATE_ORBIT,
        (_dz(ls[1]) - float(xb.get("rt", 0.0)) + float(xb.get("lt", 0.0))) * RATE_ZOOM,
    ]
    k = 1.0 - math.exp(-max(dt, 1e-3) / CAM_TAU)
    for i in range(3):
        v[i] += (want[i] - v[i]) * k
    c["ph"] = (c["ph"] + v[0] * dt + math.pi) % (2.0 * math.pi) - math.pi
    c["th"] = min(max(c["th"] + v[1] * dt, 0.02), math.pi - 0.02)
    c["r"] = min(max(c["r"] * math.exp(v[2] * dt), CAM_RMIN), CAM_RMAX)
    api.render_uniform("u_cam_pose", (c["r"], c["th"], c["ph"], 0.0))
    bass = min(max(float(au.get("u_bass", 0.0) or 0.0), 0.0), 1.0)
    s["clock"] += dt * (DISK_SPEED_IDLE + DISK_SPEED_BASS * bass ** 3)
    api.render_uniform("u_diskClock", s["clock"])
    _pose_readout(s, c, look, False)

def _pose_readout(s, c, look, auto):
    """pose_now.txt once a second: 'r elev_deg az_deg yaw_deg pitch_deg roll_deg auto' (copy into pose.txt / flights)"""
    import time
    now = time.monotonic()
    if now - s.get("readout_t", 0.0) < 1.0:
        return
    s["readout_t"] = now
    try:
        with open(POSE_NOW_FILE, "w") as f:
            f.write(f"{c['r']:.3f} {math.degrees(0.5 * math.pi - c['th']):.1f} {math.degrees(c['ph']):.1f} "
                    f"{math.degrees(_wrap(look[0] + (c.get('yaw', 0.0) if auto else 0.0))):.1f} {math.degrees(look[1]):.1f} "
                    f"{math.degrees(c.get('roll', 0.0) if auto else 0.0):.1f} {int(auto)}\n")
    except OSError:
        pass

def _f(au, k, d=0.0, j=None):
    """audio scalar k as float; j = component of a vec4 tuple. Unknown = -1 in the music-state layer."""
    v = au.get(k, None)
    if v is None:
        return d
    try:
        if j is not None:
            return float(v[j])
        return float(v)
    except (TypeError, ValueError, IndexError):
        return d

def _swing_f(sb):
    """orrery_kerr camSwingF: 0 -> 1 displacement, sb = beats relative to the change (negative = pre-roll)."""
    A_ = SWING_PRE * 13.0 / 35.0
    B_ = SWING_END / (SWING_P + 1.0)
    tot = A_ + B_
    if sb <= -SWING_PRE:
        return 0.0
    if sb < 0.0:
        x = (sb + SWING_PRE) / SWING_PRE
        return SWING_PRE * (1.8 * x ** 5 - 2.0 * x ** 6 + (4.0 / 7.0) * x ** 7) / tot
    if sb >= SWING_END:
        return 1.0
    return (A_ + B_ * (1.0 - (1.0 - sb / SWING_END) ** (SWING_P + 1.0))) / tot

def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi

def _targets_for(A, energy, impact):
    """pick the next shot: (elevation deg, log radius, roll rad) over the full ranges; variety first, energy nudges."""
    e = min(max(energy, 0.0), 1.0)
    rng = A.setdefault("rng", random.Random(7))
    hist = A.setdefault("shots", [])
    lo, hi = math.log(AUTO_RMIN), math.log(SHOT_R_MAX)
    best, best_s = None, -1e9
    for _ in range(24):
        el = rng.uniform(-SHOT_EL_MAX, SHOT_EL_MAX)
        if abs(el) < SHOT_EL_MIN:
            el = math.copysign(SHOT_EL_MIN, el if el != 0.0 else 1.0)
        lr = rng.uniform(lo, hi)
        if hist:
            pel, plr = hist[-1]
            if abs(el - pel) < SHOT_MIN_DEL or abs(lr - plr) < SHOT_MIN_DLOGR:
                continue
        fn = (lr - lo) / (hi - lo); fe = abs(el) / SHOT_EL_MAX
        fit = -(abs(fn - (1.0 - e)) + abs(fe - (1.0 - e))) / 2.0
        recent = sum(1 for (hel, hlr) in hist[-4:] if abs(hel - el) < SHOT_MIN_DEL and abs(hlr - lr) < SHOT_MIN_DLOGR)
        sc = SHOT_ENERGY_PULL * fit - 0.5 * recent + rng.random() * 0.25
        if sc > best_s:
            best_s, best = sc, (el, lr)
    if best is None:
        best = (rng.uniform(-SHOT_EL_MAX, SHOT_EL_MAX), rng.uniform(lo, hi))
    hist.append(best); del hist[:-8]
    roll = math.radians(rng.uniform(-SHOT_ROLL_MAX, SHOT_ROLL_MAX)) if rng.random() < SHOT_ROLL_CHANCE else 0.0
    return best[0], best[1], roll

def _director(c, v, A, au, dt):
    """v2: pockets per section with beat-timed swings (azimuth + tilt + radius), FLIGHTS (flights.json) on drops and
    long sections, orbit drift by energy in between. Everything is a continuous displacement; nothing cuts."""
    A["t"] += dt; A["since"] += dt
    beat = _f(au, "u_beat_count", -1.0)
    if beat < 0.0:
        beat = A["t"] * 2.0
    cached = _f(au, "u_ms_source", 0.0) > 0.5
    loud = min(max(_f(au, "u_rms", _f(au, "u_bass")), 0.0), 1.0)
    A["energy"] += (loud - A["energy"]) * (1.0 - math.exp(-max(dt, 1e-3) / AUTO_ENERGY_TAU))
    sec_e = _f(au, "u_ms_sec_a", -1.0, 0)
    if sec_e < 0.0:
        sec_e = A["energy"]
    impact = max(_f(au, "u_ms_cur_b", 0.0, 3), 0.0)
    flights = A.get("flights_ref") or {}
    if A["base"] is None:
        el0, lr0, ro0 = _targets_for(A, sec_e, impact)
        A["base"] = dict(az=c["ph"], el=math.degrees(0.5 * math.pi - c["th"]), lr=math.log(c["r"]), ro=0.0, yaw=0.0)
        A["swings"] = [dict(b0=beat, az=0.0, el=el0 - A["base"]["el"], lr=lr0 - A["base"]["lr"], ro=ro0)]
        A["last_change"] = _f(au, "u_ms_change", -1.0)

    def fold(at):
        """fold finished moves into the base and re-reference the running ones to `at` (continuous)"""
        az_now, el_now, lr_now, ro_now = _pose_at(A, at); yaw_now = _yaw_at(A, at)
        A["swings"] = [w for w in A["swings"] if at < w.get("b1", w["b0"] + SWING_END)]
        A["base"] = dict(az=az_now, el=el_now, lr=lr_now, ro=ro_now, yaw=_wrap(yaw_now))
        for w in A["swings"]:
            if "flight" in w:
                w["ref"] = at
                continue
            f = _prof(w, at)
            w["az"] *= (1.0 - f); w["el"] *= (1.0 - f); w["lr"] *= (1.0 - f); w["ro"] = w.get("ro", 0.0) * (1.0 - f)
            w["yaw"] = w.get("yaw", 0.0) * (1.0 - f)
            w["b0"] = max(w["b0"], at)
        return az_now, el_now, lr_now, ro_now

    def figure_running(at):
        return any(("b1" in w and w["b1"] > at) for w in A["swings"])

    def schedule(b0, d_az, el_to, lr_to, tag, rep=-1.0, ro_to=0.0):
        if rep >= 0.0 and rep in A["pockets"] and A["pockets"][rep][1] is not None:
            el_to, lr_to, ro_to = A["pockets"][rep][1], A["pockets"][rep][2], A["pockets"][rep][3]
        elif rep >= 0.0 and rep in A["pockets"]:
            A["pockets"][rep][1], A["pockets"][rep][2], A["pockets"][rep][3] = el_to, lr_to, ro_to
        """a swing peaking on beat b0: land azimuth base + d_az, elevation el_to, log radius lr_to (continuous:
        the running swings keep their remaining displacement; the new one carries the rest)"""
        fold(beat)
        az_e, el_e, lr_e, ro_e = _pose_at(A, 1e9)
        fig = figure_running(beat)
        d_el = 0.0 if fig else el_to - el_e
        d_lr = 0.0 if fig else lr_to - lr_e
        A["swings"].append(dict(b0=b0, az=d_az, el=d_el, lr=d_lr, ro=ro_to - ro_e))
        print(f"kn_analytic director: {tag} at beat {b0:.1f}: az {math.degrees(d_az):+.0f} deg, el -> {el_e + d_el:.0f}, r -> {math.exp(lr_e + d_lr):.1f}, roll {math.degrees(ro_to):+.0f}{' (flight running: az/roll only)' if fig else ''}", flush=True)

    def start_flight(fl, start_beat, anchor_beat, tag):
        az_e, el_e, lr_e, ro_e = _pose_at(A, 1e9); yaw_e = _yaw_at(A, 1e9)
        start = dict(r=math.exp(lr_e), el=el_e, az=math.degrees(az_e), yaw=math.degrees(_wrap(yaw_e)), pitch=0.0, roll=math.degrees(ro_e))
        try:
            keys, meta = FL.build_timeline(fl, start, start_beat, anchor_beat)
        except FL.FlightError as e:
            print(f"kn_analytic flight {fl['name']}: {e}", flush=True)
            return False
        A["swings"].append(dict(b0=start_beat, b1=meta["end_beat"], az=0.0, el=0.0, lr=0.0, ro=0.0, yaw=0.0,
                                flight=keys, ref=start_beat, dive=meta["min_r"] < AUTO_RMIN, cross=True, name=fl["name"]))
        print(f"kn_analytic director: FLIGHT {fl['name']} ({tag}) beats {start_beat:.0f} -> anchor {anchor_beat:.0f} -> {meta['end_beat']:.0f}, r {start['r']:.1f} -> min {meta['min_r']:.2f}", flush=True)
        return True

    lb = A.get("last_beat")
    if lb is not None and (beat < lb - 8.0 or beat > lb + 64.0):
        az_now, el_now, lr_now, ro_now = _pose_at(A, lb); yaw_now = _yaw_at(A, lb)
        A["base"] = dict(az=az_now, el=el_now, lr=lr_now, ro=ro_now, yaw=_wrap(yaw_now))
        A["swings"] = []; A["drop_armed"] = None; A["sched"] = None
        if math.exp(lr_now) < AUTO_RMIN:
            A["swings"].append(dict(b0=beat + SWING_PRE, az=0.0, el=0.0, lr=math.log(AUTO_RMIN * 1.5) - lr_now, ro=0.0, yaw=-yaw_now, dive=True))
        print(f"kn_analytic director: beat clock jumped {lb:.0f} -> {beat:.0f}: moves folded, continuing from the current pose", flush=True)
    A["last_beat"] = beat
    rng = A.setdefault("rng", random.Random(7))
    name = A.pop("force_flight", None)
    if name:
        fl = flights.get(name)
        if fl is None:
            print(f"kn_analytic director: no flight named {name!r} (have: {', '.join(flights) or 'none'})", flush=True)
        else:
            start_flight(fl, beat, beat + float(fl.get("length_beats", 16.0)), "manual")
    drop_in0 = _f(au, "u_ms_drop_in", -1.0); bpm0 = max(_f(au, "u_beat_bpm", 120.0), 40.0)
    change = _f(au, "u_ms_change", -1.0)
    next_in = _f(au, "u_ms_next_in", -1.0)
    next_e = _f(au, "u_ms_next_a", -1.0, 0)
    if cached and next_in >= 0.0 and next_in <= SWING_PRE and A["sched"] != change + 1:
        A["sched"] = change + 1
        rep = _f(au, "u_ms_repeat", -1.0)
        d_az = _pocket_delta(A, rep, max(next_e, 0.0), impact)
        el_to, lr_to, ro_to = _targets_for(A, max(next_e, 0.0), impact)
        schedule(beat + next_in, d_az, el_to, lr_to, "section (look-ahead)", rep, ro_to)
        A["since"] = 0.0
    if change != A["last_change"]:
        A["last_change"] = change
        drop_b = beat + drop_in0 * bpm0 / 60.0 if drop_in0 >= 0.0 else -1.0
        busy = figure_running(beat) or (0.0 <= drop_b <= beat + next_in)
        if cached and next_in >= 0.0 and not busy:
            r_e = math.exp(_pose_at(A, 1e9)[2])
            cands = [f for f in flights.values() if FL.trigger_matches(f, "change", r=r_e, energy=sec_e, section_beats=next_in)
                     and rng.random() < float(f.get("trigger", {}).get("chance", 1.0))]
            if cands:
                fl = rng.choice(cands); tr = fl.get("trigger", {})
                start_flight(fl, beat + float(tr.get("start_delay", 4.0)), beat + next_in - float(tr.get("end_margin", 4.0)), "section")
        if A["sched"] != change:
            rep = _f(au, "u_ms_repeat", -1.0)
            d_az = _pocket_delta(A, rep, sec_e, impact)
            el_to, lr_to, ro_to = _targets_for(A, sec_e, impact)
            schedule(beat + SWING_PRE, d_az, el_to, lr_to, "section (live)", rep, ro_to)
        A["since"] = 0.0
    if not cached and A["since"] > LIVE_RETARGET_S:
        d_az = _pocket_delta(A, -1.0, sec_e, impact)
        el_to, lr_to, ro_to = _targets_for(A, sec_e, impact)
        schedule(beat + SWING_PRE, d_az, el_to, lr_to, "retarget (live)", -1.0, ro_to)
        A["since"] = 0.0
    drop_in = _f(au, "u_ms_drop_in", -1.0)
    bpm = max(_f(au, "u_beat_bpm", 120.0), 40.0)
    if drop_in >= 0.0:
        drop_beat = beat + drop_in * bpm / 60.0
        lead = drop_in * bpm / 60.0
        if (A["drop_armed"] is None or abs(A["drop_armed"] - drop_beat) > 4.0) and not figure_running(beat):
            r_e = math.exp(_pose_at(A, 1e9)[2])
            cands = [f for f in flights.values() if FL.trigger_matches(f, "drop", lead=lead, r=r_e, energy=sec_e)]
            if cands:
                A["drop_armed"] = drop_beat
                start_flight(rng.choice(cands), beat, drop_beat, f"drop in {lead:.0f} beats")
            elif lead <= 2.0:
                A["drop_armed"] = drop_beat
                A["swings"].append(dict(b0=drop_beat, az=AUTO_DIR * DROP_AZ, el=0.0, lr=0.0))
    az, el, lr, ro = _pose_at(A, beat)
    rate = AUTO_DIR * (AUTO_AZ_RATE[0] + (AUTO_AZ_RATE[1] - AUTO_AZ_RATE[0]) * A["energy"])
    A["base"]["az"] += rate * dt
    az += rate * dt
    el += AUTO_BREATH[0] * math.sin(2.0 * math.pi * A["t"] / AUTO_BREATH[1])
    c["ph"] = _wrap(az)
    crossing = any(w.get("cross") and w["b0"] <= beat <= w["b1"] for w in A["swings"])
    if abs(el) < SHOT_EL_MIN and not crossing:
        el = math.copysign(SHOT_EL_MIN, el if el != 0.0 else 1.0)
    c["th"] = min(max(0.5 * math.pi - math.radians(min(max(el, -80.0), 80.0)), 0.05), math.pi - 0.05)
    diving = any(w.get("dive") and beat <= w.get("b1", w["b0"] + SWING_END) for w in A["swings"])
    floor = A.get("rfloor", AUTO_RMIN)
    floor = CAM_RMIN if diving else min(AUTO_RMIN, max(floor, math.exp(lr)) * math.exp(dt / RFLOOR_RELAX_S) if floor < AUTO_RMIN else AUTO_RMIN)
    A["rfloor"] = floor
    c["r"] = min(max(math.exp(lr), floor), CAM_RMAX)
    c["roll"] = ro
    if not any((w.get("yaw", 0.0) != 0.0 or "flight" in w) and beat <= w.get("b1", w["b0"] + SWING_END) for w in A["swings"]):
        total = _wrap(_yaw_at(A, beat))
        for w in A["swings"]:
            if "flight" in w:
                w["yaw_done"] = True
            else:
                w["yaw"] = 0.0
        A["base"]["yaw"] = total * math.exp(-dt / YAW_RELAX_S)
        if abs(A["base"]["yaw"]) < 1e-3:
            A["base"]["yaw"] = 0.0
    c["yaw"] = _yaw_at(A, beat)
    c["pitch"] = _pitch_at(A, beat)
    v[:] = [0.0, 0.0, 0.0]

def _prof(w, beat):
    """displacement fraction 0..1 of a move at this beat: swings use camSwingF, figures (with b1) a smooth window"""
    if "b1" in w:
        u = min(max((beat - w["b0"]) / max(w["b1"] - w["b0"], 1e-3), 0.0), 1.0)
        return u * u * u * (u * (6.0 * u - 15.0) + 10.0)
    pre = w.get("pre", 0.0)
    sb = beat - w["b0"]
    return _swing_f(sb) if pre <= 0.0 else _swing_f(sb * (SWING_PRE / (SWING_PRE + pre)) if sb < 0.0 else sb)

def _flight_delta(w, beat):
    """a flight move's displacement since its reference beat (radians / log r; el in radians here)"""
    p = FL.eval_keys(w["flight"], beat); p0 = FL.eval_keys(w["flight"], w["ref"])
    return {k: p[k] - p0[k] for k in FL.CHANNELS}

def _yaw_at(A, beat):
    y = A["base"].get("yaw", 0.0)
    for w in A["swings"]:
        if "flight" in w:
            if not w.get("yaw_done"):
                y += _flight_delta(w, beat)["yaw"]
        else:
            y += w.get("yaw", 0.0) * _prof(w, beat)
    return y

def _pitch_at(A, beat):
    return sum(_flight_delta(w, beat)["pitch"] for w in A["swings"] if "flight" in w and not w.get("yaw_done"))

def _pose_at(A, beat):
    az, el, lr, ro = A["base"]["az"], A["base"]["el"], A["base"]["lr"], A["base"].get("ro", 0.0)
    for w in A["swings"]:
        if "flight" in w:
            d = _flight_delta(w, beat)
            az += d["az"]; el += math.degrees(d["el"]); lr += d["lr"]; ro += d["roll"]
            continue
        f = _prof(w, beat)
        az += w["az"] * f; el += w["el"] * f; lr += w["lr"] * f; ro += w.get("ro", 0.0) * f
    return az, el, lr, ro

def _pocket_delta(A, repeat, energy, impact):
    """azimuth change to the section's pocket: a repeated section returns to its pocket (short way), a new one gets a
    swing of SWING_AZ (by impact) in the AUTO_DIR sense (against the disk's flow)"""
    az_now = _pose_at(A, 1e9)[0]
    if repeat >= 0.0 and repeat in A["pockets"]:
        return _wrap(A["pockets"][repeat][0] - az_now)
    amp = SWING_AZ[0] + (SWING_AZ[1] - SWING_AZ[0]) * min(max(impact, 0.0), 1.0)
    A["pocket_seq"] += 1
    d = AUTO_DIR * amp
    if repeat >= 0.0:
        A["pockets"][repeat] = [_wrap(az_now + d), None, None, 0.0]
    return d
