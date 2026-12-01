
import os, io, base64
import numpy as np, pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from replay_panel import show_replay

F1_RED = "#E10600"; F1_BLACK = "#0A0A0A"
st.set_page_config(page_title="PitWallX — Strategy Dash", layout="wide", page_icon="🏁")
# v13 patch: avoid writing to widget-backed keys

def set_state(**kwargs):
    for k, v in kwargs.items(): st.session_state[k] = v
def get_state(k, default=None): return st.session_state.get(k, default)

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Titillium+Web:wght@300;400;600;700&display=swap');
html, body, [class*="css"]  {{ font-family: 'Titillium Web', system-ui, -apple-system, Segoe UI, Roboto, 'Helvetica Neue', Arial; }}
.header-bar {{ display:flex; align-items:center; gap:12px; padding:10px 14px; background: linear-gradient(90deg, {F1_BLACK} 0%, #121212 100%); border-radius:12px; margin-bottom:10px; border:1px solid #1c1c1c; }}
.badge {{ background:{F1_RED}; color:white; padding:4px 10px; border-radius:999px; font-weight:700; letter-spacing:0.5px; }}
.header-title {{ color:white; font-size:22px; font-weight:700; letter-spacing:0.5px; }}
.acc {{ border-left:4px solid {F1_RED}; padding-left:10px; margin-top:6px; }}
.decision-pill {{ padding:8px 12px; border-radius:999px; font-weight:800; letter-spacing:0.4px; display:inline-block; }}
.ok {{ background:#16a34a; color:white; }}
.shadow {{ background:#0ea5e9; color:white; }}
.extend {{ background:#a16207; color:white; }}
</style>
<div class="header-bar"><span class="badge">PITWALLX</span>
<span class="header-title">F1 Strategy Dashboard — v12</span></div>
""", unsafe_allow_html=True)

# ---------- Data loader ----------
@st.cache_data(show_spinner=False)
def load_laps_csv_cached(path_or_buffer) -> pd.DataFrame:
    df = pd.read_csv(path_or_buffer)
    req = {"driver","lap","tyre","lap_time_s"}
    if not req.issubset(df.columns): raise ValueError(f"CSV must include: {req}")
    return df.sort_values(["driver","lap"]).reset_index(drop=True)

st.sidebar.header("Data Source")
source_list = ["Built-in samples", "Upload CSV", "FastF1"]
source = st.sidebar.radio("Choose data source", source_list, index=get_state("source_index", 0), key="source_radio")
set_state(source_index=source_list.index(st.session_state["source_radio"]))
if get_state("last_source") != st.session_state["source_radio"]:
    set_state(df=None, track_label=None, last_source=st.session_state["source_radio"], session_meta=None, loaded_session=None)

df = get_state("df"); track_label = get_state("track_label", "")

if st.session_state["source_radio"] == "Built-in samples":
    sample_map = {"Silverstone (52 laps)":"sample_data/synthetic_silverstone.csv",
                  "Barcelona (66 laps)":"sample_data/synthetic_barcelona.csv",
                  "Monza (53 laps)":"sample_data/synthetic_monza.csv",
                  "Monaco (78 laps)":"sample_data/synthetic_monaco.csv"}
    choice = st.sidebar.selectbox("Pick a sample", list(sample_map.keys()), index=get_state("sample_idx",0), key="sample_select")
    set_state(sample_idx=list(sample_map.keys()).index(choice))
    if df is None or track_label != choice.split(" (")[0]:
        df = load_laps_csv_cached(sample_map[choice]); track_label = choice.split(" (")[0]
        set_state(df=df, track_label=track_label, session_meta={"source":"samples"})

elif st.session_state["source_radio"] == "Upload CSV":
    track_label = st.sidebar.text_input("Track name for ERS/strategies", get_state("upload_track_label","Custom Track"), key="upload_track")
    set_state(upload_track_label=track_label)
    csv_file = st.sidebar.file_uploader("Upload lap CSV (driver,lap,tyre,lap_time_s)", type=["csv"], key="uploader")
    if csv_file is not None:
        df = load_laps_csv_cached(csv_file); set_state(df=df, track_label=track_label, session_meta={"source":"csv"})
    elif df is None:
        st.info("Upload a CSV to continue."); st.stop()

else:  # FastF1
    st.sidebar.caption("Uncached timing data may require an F1TV Access account or higher. Sign in on the machine running PitWallX.")
    ff1_mode = st.sidebar.radio("Loader mode", ["Event Name", "Year + Round"], index=get_state("ff1_mode_idx",0), key="ff1_mode")
    set_state(ff1_mode_idx=["Event Name","Year + Round"].index(st.session_state["ff1_mode"]))
    if st.session_state["ff1_mode"] == "Event Name":
        year = st.sidebar.number_input("Year", min_value=2018, max_value=2030, value=get_state("ff1_year", 2020), step=1, key="ff1_year")
        event = st.sidebar.text_input("Event name", get_state("ff1_event","British Grand Prix"), key="ff1_event")
    else:
        year = st.sidebar.number_input("Year", min_value=2018, max_value=2030, value=get_state("ff1_year", 2020), step=1, key="ff1_year_round")
        rnd = st.sidebar.number_input("Round", min_value=1, max_value=30, value=get_state("ff1_round", 10), step=1, key="ff1_round")
        event = None
    session_name = st.sidebar.selectbox("Session", ["R","Q","S","FP1","FP2","FP3"], index=get_state("ff1_sess_idx",0), key="ff1_sess")
    cache_dir = st.sidebar.text_input("FastF1 cache folder", get_state("ff1_cache",".fastf1_cache"), key="ff1_cache")
    fetch = st.sidebar.button("Fetch / Refresh via FastF1", key="ff1_fetch")
    if fetch:
        try:
            import fastf1 as f1
            os.makedirs(cache_dir, exist_ok=True)
            f1.Cache.configure(cache_dir=cache_dir)
            if st.session_state["ff1_mode"] == "Event Name":
                ses = f1.get_session(int(year), event, session_name)
            else:
                ses = f1.get_session(int(year), int(rnd), session_name)
            ses.load()
            laps = ses.laps
            use = laps.dropna(subset=["Driver", "LapNumber", "Compound", "LapTime"]).copy()
            use["tyre_age"] = use["TyreLife"]
            use["elapsed_s"] = use["Time"].dt.total_seconds()
            use["clean_lap"] = (
                use["PitInTime"].isna() & use["PitOutTime"].isna()
                & use["TrackStatus"].eq("1") & use["IsAccurate"].eq(True)
            )
            use["lap_time_s"] = use["LapTime"].dt.total_seconds()
            use = use.rename(columns={"Driver":"driver","LapNumber":"lap","Compound":"tyre"})
            mapping = {"SOFT":"S","MEDIUM":"M","HARD":"H","INTERMEDIATE":"I","WET":"W"}
            use["tyre"] = use["tyre"].astype(str).str.upper().map(mapping).fillna("M")
            use["lap"] = use["lap"].astype(int)
            loaded_df = use[["driver","lap","tyre","lap_time_s","tyre_age","elapsed_s","clean_lap"]].sort_values(["driver","lap"]).reset_index(drop=True)
            if loaded_df.empty:
                raise ValueError("No timed laps returned. Check FastF1 sign-in and session availability.")
            df = loaded_df
            track_label = event if event else f"Round {int(rnd)}"
            set_state(df=df, track_label=track_label, loaded_session=ses,
                      session_meta={"source":"fastf1", "session":session_name})
            st.success(f"Loaded {('round '+str(rnd)) if not event else event} {year} ({session_name}).")
        except Exception as e:
            st.error(f"FastF1 load failed: {e}")
    if df is None:
        st.info("Set parameters and click Fetch."); st.stop()

# ---------- Core modelling ----------
@st.cache_data(show_spinner=False)
def fit_tyre_from_data_cached(_df: pd.DataFrame):
    df2 = pd.DataFrame(_df).copy()
    out = {}
    for comp, sub in df2.groupby("tyre"):
        s = sub.copy(); s["stint_lap"] = 1
        for d, dsub in s.groupby("driver"):
            last = None; k = 0
            for idx in dsub.index:
                t = s.loc[idx,"tyre"]
                if t != last: k = 1; last = t
                else: k += 1
                s.loc[idx, "stint_lap"] = k
        x = s["stint_lap"].values.astype(float); y = s["lap_time_s"].values.astype(float)
        if len(x)>=3:
            import numpy as _np
            A = _np.vstack([x, _np.ones_like(x)]).T
            slope, intercept = _np.linalg.lstsq(A, y, rcond=None)[0]
            out[comp] = {"base": float(intercept), "wear": float(slope)}
        else:
            defaults = {"S": (90.0, 0.11), "M": (91.0, 0.08), "H": (92.2, 0.06)}
            base, wear = defaults.get(comp, (91.0, 0.08)); out[comp] = {"base": base, "wear": wear}
    return out

def predict_laptime(params, stint_lap: int):
    warm = 0.6 if stint_lap <= 1 else 0.0
    return params["base"] + params["wear"]*max(0, stint_lap-1) + warm

def cumulative_times(df, driver):
    sub = df[df.driver==driver].sort_values("lap")
    return np.cumsum(sub["lap_time_s"].values)


# ---------- Tyre helper ----------
def tyre_and_age_at_lap(df: pd.DataFrame, driver: str, lap: int):
    sub = df[df.driver==driver].sort_values("lap")
    if lap not in sub["lap"].values:
        return None, 0
    comp = sub.loc[sub["lap"]==lap, "tyre"].iloc[0]
    # count back until compound changes
    age = 1
    for L in range(int(lap)-1, 0, -1):
        row = sub[sub["lap"]==L]
        if row.empty: break
        if row["tyre"].iloc[0] == comp:
            age += 1
        else:
            break
    return comp, age

# ---------- Sidebar assumptions ----------
laps = int(df["lap"].max())
st.sidebar.header("Assumptions")
pit_loss = st.sidebar.number_input("Pit loss (s)", 15.0, 30.0, get_state("pit_loss",22.0), 0.1, key="pit_loss")
sc_prob = st.sidebar.slider("Safety Car prob / lap", 0.0, 0.20, get_state("sc_prob",0.05), 0.01, key="sc_prob")
sc_mult = st.sidebar.slider("Safety Car pace multiplier", 1.00, 1.30, get_state("sc_mult",1.10), 0.01, key="sc_mult")
n_iter = st.sidebar.slider("Monte Carlo iterations", 100, 3000, get_state("n_iter",600), 50, key="n_iter")

st.sidebar.header("ERS Attack Laps")
attack_on = st.sidebar.checkbox("Enable post-pit attack laps", value=get_state("attack_on", True), key="attack_on")
attack_N = st.sidebar.slider("Attack laps after each stop", 1, 5, get_state("attack_N", 2), 1, key="attack_N")
attack_delta = st.sidebar.number_input("Gain per attack lap (s)", 0.0, 1.0, get_state("attack_delta", 0.25), 0.05, key="attack_delta")

# ---------- Traffic Model ----------
st.sidebar.header("Traffic Model")
st.sidebar.caption("Estimate loss if you rejoin behind cars (per-lap pace buckets). Loss applies over next 3 laps.")
num_cars = st.sidebar.slider("Cars you'll rejoin behind", 0, 6, get_state("traf_n", 1), 1, key="traf_n")
buckets = {"Backmarker (+1.5 s/lap)": 1.5,"Midfield (+0.7 s/lap)": 0.7,"Top car (+0.3 s/lap)": 0.3,"Equal pace (+0.0 s/lap)": 0.0,"Faster (−0.3 s/lap)": -0.3}
traf_choices = []
for i in range(num_cars):
    choice = st.sidebar.selectbox(f"Car {i+1} pace bucket", list(buckets.keys()), index=1, key=f"traf_bucket_{i}")
    traf_choices.append(choice)
traffic_loss_model = 3.0 * sum(max(0.0, buckets[c]) for c in traf_choices)
st.sidebar.metric("Traffic loss (3 laps)", f"{traffic_loss_model:.2f} s")

# ---------- Drivers ----------
drivers = sorted(df["driver"].unique().tolist())
def safe_index(lst, value, default=0):
    try: return max(0, lst.index(value))
    except Exception: return default
target_driver = st.sidebar.selectbox("Target driver (fit tyre model)", drivers, index=safe_index(drivers, get_state("target_driver", drivers[0])), key="target_driver")
rival_driver = st.sidebar.selectbox("Rival (for pit-window)", drivers, index=safe_index(drivers, get_state("rival_driver", drivers[min(1,len(drivers)-1)])), key="rival_driver")

meta = get_state("session_meta") or {}
if meta.get("source") != "fastf1" or meta.get("session") in {"R", "S"}:
    show_replay(df, target_driver, pit_loss, n_iter)

# ---------- Tyre Degradation ----------
st.markdown(f"<div class='acc'><h3 style='margin:0;color:white'>Tyre Degradation — S/M/H (fitted on target)</h3></div>", unsafe_allow_html=True)
tyre_model = fit_tyre_from_data_cached(df[df.driver==target_driver])
x = np.arange(1, 26); fig_tyre, ax = plt.subplots()
for comp in ["S","M","H"]:
    if comp in tyre_model:
        y = [predict_laptime(tyre_model[comp], int(i)) for i in x]
        ax.plot(x, y, label=comp)
ax.set_xlabel("Stint lap"); ax.set_ylabel("Predicted laptime (s)"); ax.legend(); st.pyplot(fig_tyre)

# ---------- Decision Assistant ----------
def laptime_for(comp: str, stint_age: int):
    p = tyre_model.get(comp, {"base": 91.0, "wear": 0.08})
    return predict_laptime(p, max(1, stint_age))
def tyre_delta_over_3laps(our_new_comp: str, rival_comp: str, rival_stint_age: int):
    ours = sum(laptime_for(our_new_comp, k) for k in [1,2,3])
    rivals = sum(laptime_for(rival_comp, rival_stint_age + k - 1) for k in [1,2,3])
    return float(rivals - ours)

st.markdown(f"<div class='acc'><h3 style='margin:0;color:white'>Decision Assistant — Undercut / Overcut</h3></div>", unsafe_allow_html=True)
c1, c2, c3 = st.columns([1.2,1.2,1.2])
with c1:
    st.subheader("Inputs")
    rival_comp = st.selectbox("Rival current tyre", ["S","M","H"], index=1, key="da_rival_comp")
    rival_age = st.slider("Rival tyre age now (laps)", 1, 30, 8, 1, key="da_rival_age")
    our_new_comp = st.selectbox("If we box now, our tyre", ["S","M","H"], index=2, key="da_our_comp")
    sc_penalty = st.number_input("Safety Car penalty (expected, s)", 0.0, 5.0, 0.0, 0.1, key="da_sc_pen")
with c2:
    st.subheader("Derived deltas")
    tyre_delta3 = tyre_delta_over_3laps(st.session_state["da_our_comp"], st.session_state["da_rival_comp"], st.session_state["da_rival_age"])
    attack_gain = (min(3, attack_N) * attack_delta) if attack_on else 0.0
    traffic_loss = traffic_loss_model
    undercut_score = tyre_delta3 + attack_gain - traffic_loss - st.session_state["da_sc_pen"]
    st.metric("Tyre delta (3 laps)", f"{tyre_delta3:+.2f} s")
    st.metric("ERS attack gain", f"{attack_gain:+.2f} s")
    st.metric("Traffic loss (model, 3 laps)", f"{traffic_loss:+.2f} s")
    st.metric("UndercutScore", f"{undercut_score:+.2f} s")
with c3:
    st.subheader("Recommendation")
    current_gap_minus_pit = (get_state("live_gap_minus_pit") if get_state("live_gap_minus_pit") is not None else 0.0)
    if undercut_score >= 1.2 and current_gap_minus_pit >= -0.5:
        rec = ("BOX NOW — undercut", "ok"); reason = "Score ≥ +1.2s and margin near break-even."
    elif undercut_score >= 0.5 and current_gap_minus_pit < -0.5:
        rec = ("SHADOW — stop within ±1 lap", "shadow"); reason = "Moderate score but margin negative."
    elif undercut_score < 0.5 and current_gap_minus_pit <= -1.0:
        rec = ("EXTEND 2–4 laps — overcut/setup SC", "extend"); reason = "Low score and negative margin."
    else:
        rec = ("SHADOW", "shadow"); reason = "Keep options open; watch trend."
    st.markdown(f"<span class='decision-pill {rec[1]}'>{rec[0]}</span>", unsafe_allow_html=True); st.caption(reason)

# ---------- Pit-window live overlay ----------
st.markdown(f"<div class='acc'><h3 style='margin:0;color:white'>Gap to Pit Window — Live Overlay</h3></div>", unsafe_allow_html=True)

# Show current tyres at this lap for target/rival
lap_sel = int(get_state("live_current_lap", 1))
t_comp, t_age = tyre_and_age_at_lap(df, target_driver, lap_sel)
r_comp, r_age = tyre_and_age_at_lap(df, rival_driver, lap_sel)
st.markdown(f"<div style='margin:6px 0 6px 0;'><span style='background:#111;padding:6px 10px;border-radius:999px;color:white;'>Target: {target_driver} • L{lap_sel} • Tyre: <b>{t_comp or '?'}</b> • Age: {t_age}L</span>&nbsp;&nbsp;<span style='background:#111;padding:6px 10px;border-radius:999px;color:white;'>Rival: {rival_driver} • L{lap_sel} • Tyre: <b>{r_comp or '?'}</b> • Age: {r_age}L</span></div>", unsafe_allow_html=True)

cT = cumulative_times(df, target_driver); cR = cumulative_times(df, rival_driver)
n = min(len(cT), len(cR)); laps_arr = np.arange(1, n+1)
gap_minus_pit_series = (cR[:n] - cT[:n]) - pit_loss
current_lap = st.slider("Current lap for 'box now' overlay", 1, int(n), min(10, int(n//2)), 1, key="live_current_lap")
idx = int(current_lap) - 1
live_gap_minus_pit = float(gap_minus_pit_series[idx])
set_state(live_gap_minus_pit=live_gap_minus_pit)
fig, ax = plt.subplots(); ax.plot(laps_arr, gap_minus_pit_series, label="Gap − Pit Loss")
ax.axhline(0, linestyle="--", linewidth=1); ax.axvline(current_lap, linestyle=":", linewidth=1)
ax.scatter([current_lap], [live_gap_minus_pit], s=30)
ax.set_xlabel("Lap"); ax.set_ylabel("Gap − Pit Loss (s)")
st.pyplot(fig)

# ---------- Lap-by-Lap + ΔT + Corner labels + ERS ----------
st.markdown(f"<div class='acc'><h3 style='margin:0;color:white'>Lap-by-Lap, ΔT, Corner Labels & ERS Strategy</h3></div>", unsafe_allow_html=True)
drivers_sorted = drivers
cA, cB = st.columns(2)
with cA:
    dA = st.selectbox("Driver A (our reference)", drivers_sorted, index=safe_index(drivers_sorted, drivers_sorted[0]), key="lapcmp_dA")
    lapA = st.slider("Lap (Driver A)", 1, laps, 10, 1, key="lapcmp_lapA")
with cB:
    dB = st.selectbox("Driver B (comparison)", drivers_sorted, index=safe_index(drivers_sorted, drivers_sorted[min(1,len(drivers_sorted)-1)]), key="lapcmp_dB")
    lapB = st.slider("Lap (Driver B)", 1, laps, 10, 1, key="lapcmp_lapB")

# Show current tyre & age for the selected laps
tyA, ageA = tyre_and_age_at_lap(df, dA, int(lapA))
tyB, ageB = tyre_and_age_at_lap(df, dB, int(lapB))
st.markdown(f"<div style='margin:6px 0 0 0;'><span style='background:#222;padding:6px 10px;border-radius:999px;color:white;'>A: {dA} • L{lapA} • Tyre: <b>{tyA or '?'}</b> • Age: {ageA}L</span>&nbsp;&nbsp;<span style='background:#222;padding:6px 10px;border-radius:999px;color:white;'>B: {dB} • L{lapB} • Tyre: <b>{tyB or '?'}</b> • Age: {ageB}L</span></div>", unsafe_allow_html=True)


def synthetic_tel_for(laptime_s: float, seed: int=0):
    rng = np.random.default_rng(100+seed)
    dist = np.linspace(0, 5000, 350)
    speed = 80 + 120*np.abs(np.sin(2*np.pi*dist/5000)) + rng.normal(0, 2, size=dist.size)
    throttle = (np.sin(2*np.pi*dist/1000 - 0.5)+1)/2
    brake = (np.sin(2*np.pi*dist/700 + 1.0)>0.8).astype(float) * rng.uniform(0.3,1.0,size=dist.size)
    return pd.DataFrame({"Distance":dist, "Speed":speed, "Throttle":throttle, "Brake":brake})

# Attempt FastF1 telemetry
telA = telB = None
meta = get_state("session_meta") or {}
if meta.get("source") == "fastf1":
    try:
        ses = get_state("loaded_session")
        laps_full = ses.laps
        lap_a = laps_full[(laps_full["Driver"]==dA) & (laps_full["LapNumber"]==lapA)].iloc[0]
        lap_b = laps_full[(laps_full["Driver"]==dB) & (laps_full["LapNumber"]==lapB)].iloc[0]
        telA = lap_a.get_telemetry().add_distance()
        telB = lap_b.get_telemetry().add_distance()
        if "nDistance" in telA.columns: telA = telA.rename(columns={"nDistance":"Distance"})
        if "nDistance" in telB.columns: telB = telB.rename(columns={"nDistance":"Distance"})
    except Exception as e:
        st.warning(f"FastF1 telemetry not available ({e}). Using synthetic demo curves.")
        telA = None; telB = None

if telA is None or telB is None:
    tA = float(df[(df.driver==dA) & (df.lap==lapA)]["lap_time_s"].mean())
    tB = float(df[(df.driver==dB) & (df.lap==lapB)]["lap_time_s"].mean())
    telA = synthetic_tel_for(tA, seed=1); telB = synthetic_tel_for(tB, seed=2)

# ΔT vs Distance
def delta_time(grid, tA: pd.DataFrame, tB: pd.DataFrame):
    vA = np.interp(grid, tA["Distance"], tA["Speed"]) * (1000/3600)
    vB = np.interp(grid, tB["Distance"], tB["Speed"]) * (1000/3600)
    vA = np.clip(vA, 1.0, None); vB = np.clip(vB, 1.0, None)
    ds = np.gradient(grid)  # distance step
    TA = np.cumsum(ds / vA); TB = np.cumsum(ds / vB)
    dT = TA - TB  # A - B; positive means A slower
    return dT

# Corner detection & labeling
def track_corner_labels(track_label: str):
    name = (track_label or "").lower()
    if "silverstone" in name:
        return ["T1 Abbey","T2 Farm","T3 Village","T4 Loop","T5 Aintree","T6 Brooklands","T7 Luffield","T8 Woodcote","T9 Copse",
                "T10 Maggotts","T11 Becketts","T12 Chapel","T15 Stowe","T16 Vale","T17 Club"]
    if "monza" in name:
        return ["T1-2 Rettifilo","T4-5 Roggia","T6 Lesmo 1","T7 Lesmo 2","T8-10 Ascari","T11 Parabolica"]
    if "barcelona" in name or "catalunya" in name:
        return ["T1-3","T4","T5 Hairpin","T7-9 Campsa","T10 Hairpin","T12-14"]
    if "monaco" in name:
        return ["T1 Sainte Devote","Massenet","Casino","Tunnel","Chicane","Tabac","Swimming Pool","Rascasse","Noghes"]
    # fallback generic
    return [f"T{i+1}" for i in range(12)]

def detect_corners_from_brake(tA: pd.DataFrame, min_brake=0.2, min_len=3):
    on = (np.interp(tA["Distance"], tA["Distance"], tA.get("Brake", pd.Series(np.zeros(len(tA))))) > min_brake)
    segments = []; start=None; cnt=0
    for i,flag in enumerate(on):
        if flag:
            if start is None: start=i; cnt=1
            else: cnt+=1
        else:
            if start is not None and cnt>=min_len:
                segments.append((start, i-1))
            start=None; cnt=0
    if start is not None and cnt>=min_len:
        segments.append((start, len(on)-1))
    # merge close segments
    merged=[]; prev=None
    for seg in segments:
        if prev is None: prev=seg; continue
        if seg[0]-prev[1] <= 5:
            prev=(prev[0], seg[1])
        else:
            merged.append(prev); prev=seg
    if prev is not None: merged.append(prev)
    # representative centers
    centers=[int((a+b)/2) for a,b in merged]
    dists=[float(tA["Distance"].iloc[c]) for c in centers]
    return merged, centers, dists

def build_corner_table_and_ers(tA: pd.DataFrame, tB: pd.DataFrame, track_label: str, topk=6):
    # unify grid
    dmin = max(tA["Distance"].min(), tB["Distance"].min())
    dmax = min(tA["Distance"].max(), tB["Distance"].max())
    grid = np.linspace(dmin, dmax, 500)
    dT = delta_time(grid, tA, tB)
    # get corners
    segs, centers, dists = detect_corners_from_brake(tA)
    labels = track_corner_labels(track_label)
    # map corner names by order
    corner_names = [labels[i] if i < len(labels) else f"T{i+1}" for i in range(len(centers))]
    # classify entry/exit
    entries=[]; exits=[]; rows_loss=[]; rows_gain=[]
    for idx, (a,b) in enumerate(segs):
        c = centers[idx]; dist_c = tA["Distance"].iloc[c]
        # window for entry/exit: use throttle
        thr = float(np.interp(dist_c, tA["Distance"], tA.get("Throttle", pd.Series(np.zeros(len(tA))))))
        phase = "Entry/Mid" if thr < 0.3 else "Exit"
        # delta change across corner
        ia = np.searchsorted(grid, tA["Distance"].iloc[a]); ib = np.searchsorted(grid, tA["Distance"].iloc[b])
        ia = max(0, min(len(grid)-1, ia)); ib = max(0, min(len(grid)-1, ib))
        d_change = dT[ib] - dT[ia]
        sector = "S1" if dist_c <= (dmin + (dmax-dmin)/3) else ("S2" if dist_c <= (dmin + 2*(dmax-dmin)/3) else "S3")
        if d_change > 0:
            rows_loss.append((corner_names[idx], sector, float(dist_c), float(d_change), phase))
        else:
            rows_gain.append((corner_names[idx], sector, float(dist_c), float(-d_change), phase))
        # rough entry/exit markers
        entries.append((dist_c, phase))
        exits.append((dist_c, phase))
    # pick top-k by magnitude
    rows_loss = sorted(rows_loss, key=lambda r: r[3], reverse=True)[:topk]
    rows_gain = sorted(rows_gain, key=lambda r: r[3], reverse=True)[:topk]
    loss_df = pd.DataFrame(rows_loss, columns=["Corner","Sector","Dist (m)","ΔT Loss (s)","Phase"])
    gain_df = pd.DataFrame(rows_gain, columns=["Corner","Sector","Dist (m)","ΔT Gain (s)","Phase"])

    # ERS suggestions
    ers_rows=[]
    # straights: low brake, high throttle regions; propose deploy where dT slope positive (A losing on accel)
    thrA = np.interp(grid, tA["Distance"], tA.get("Throttle", pd.Series(np.zeros(len(tA)))))
    brkA = np.interp(grid, tA["Distance"], tA.get("Brake", pd.Series(np.zeros(len(tA)))))
    straight = (brkA < 0.1) & (thrA > 0.7)
    dT_deriv = np.gradient(dT, grid)
    # zones for deploy: straight & dT_deriv > small threshold
    mask_deploy = straight & (dT_deriv > 1e-5)
    # zones for harvest: heavy-brake or low-throttle corners
    mask_harvest = (brkA > 0.3) | (thrA < 0.3)
    def condense(mask):
        segs=[]; start=None
        for i,flag in enumerate(mask):
            if flag and start is None: start=i
            if (not flag) and start is not None:
                if i-start >= 5: segs.append((start, i-1))
                start=None
        if start is not None and (len(mask)-start)>=5: segs.append((start, len(mask)-1))
        return segs
    dep_segs=condense(mask_deploy); har_segs=condense(mask_harvest)
    for a,b in dep_segs:
        center = float(grid[int((a+b)/2)])
        sector = "S1" if center <= (dmin + (dmax-dmin)/3) else ("S2" if center <= (dmin + 2*(dmax-dmin)/3) else "S3")
        ers_rows.append(("Main straight" if sector=="S1" else "Straight", "Deploy", sector, center, "A loses on accel; deploy to convert/defend"))
    for a,b in har_segs:
        center = float(grid[int((a+b)/2)])
        sector = "S1" if center <= (dmin + (dmax-dmin)/3) else ("S2" if center <= (dmin + 2*(dmax-dmin)/3) else "S3")
        ers_rows.append(("Corner complex", "Harvest", sector, center, "Low-speed/braking zone; recharge battery"))
    ers_df = pd.DataFrame(ers_rows, columns=["Zone","Action","Sector","Dist (m)","Rationale"])
    # de-duplicate close-by rows
    ers_df = ers_df.sort_values("Dist (m)").reset_index(drop=True)
    if len(ers_df)>0:
        keep=[0]
        for i in range(1,len(ers_df)):
            if abs(ers_df.loc[i,"Dist (m)"] - ers_df.loc[keep[-1],"Dist (m)"]) > 120:
                keep.append(i)
        ers_df = ers_df.iloc[keep].reset_index(drop=True)
    return grid, dT, loss_df, gain_df, ers_df

grid, dT, loss_df, gain_df, ers_df = build_corner_table_and_ers(telA, telB, track_label, topk=6)

# Plots
fig_speed, axS = plt.subplots()
axS.plot(telA["Distance"], telA["Speed"], label=f"{dA} L{lapA}")
axS.plot(telB["Distance"], telB["Speed"], label=f"{dB} L{lapB}")
# ΔT heatband (normalized)
dT_norm = (dT - np.min(dT)) / (np.max(dT) - np.min(dT) + 1e-9)
for i in range(len(grid)-1):
    color = (1.0, 1.0-dT_norm[i], 1.0-dT_norm[i], 0.25)  # redder when A loses
    axS.axvspan(grid[i], grid[i+1], color=color, linewidth=0)
axS.set_xlabel("Distance (m)"); axS.set_ylabel("Speed (km/h)"); axS.legend()
st.pyplot(fig_speed)

fig_dt, axdt = plt.subplots()
axdt.plot(grid, dT, label="ΔT = A − B")
axdt.axhline(0, linestyle="--", linewidth=1)
axdt.set_xlabel("Distance (m)"); axdt.set_ylabel("ΔT (s)")
st.pyplot(fig_dt)
st.caption("ΔT > 0 means Driver A is slower (behind). Heatband on speed plot shows where A loses time.")

st.markdown("**Best corners to attack (A lost time vs B)**")
st.dataframe(loss_df if len(loss_df)>0 else pd.DataFrame(columns=["Corner","Sector","Dist (m)","ΔT Loss (s)","Phase"]), use_container_width=True)

st.markdown("**Where A gains vs B (keep doing this)**")
st.dataframe(gain_df if len(gain_df)>0 else pd.DataFrame(columns=["Corner","Sector","Dist (m)","ΔT Gain (s)","Phase"]), use_container_width=True)

st.markdown("**ERS deployment plan**")
st.dataframe(ers_df if len(ers_df)>0 else pd.DataFrame(columns=["Zone","Action","Sector","Dist (m)","Rationale"]), use_container_width=True)

# ---------- PDF Export: Performance Pack ----------
st.markdown("### Export")
if st.button("📄 Export Performance PDF (ΔT, corners, ERS)", key="export_pdf_perf"):
    try:
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors
        pdf_buf = io.BytesIO()
        doc = SimpleDocTemplate(pdf_buf, pagesize=A4, leftMargin=24, rightMargin=24, topMargin=36, bottomMargin=24)
        styles = getSampleStyleSheet()
        H1 = ParagraphStyle('H1', parent=styles['Heading1'], textColor=colors.HexColor(F1_RED))
        body = styles['BodyText']
        story=[]
        story.append(Paragraph(f"{track_label} — Lap-by-Lap Performance Pack", H1))
        story.append(Paragraph(f"Drivers: A={dA} L{lapA} vs B={dB} L{lapB}", body))
        # Save plots
        buf1 = io.BytesIO(); fig_speed.savefig(buf1, format="png", bbox_inches="tight"); buf1.seek(0)
        buf2 = io.BytesIO(); fig_dt.savefig(buf2, format="png", bbox_inches="tight"); buf2.seek(0)
        story.append(Image(buf1, width=420, height=260)); story.append(Spacer(1,6))
        story.append(Image(buf2, width=420, height=260)); story.append(Spacer(1,6))
        # Tables
        def tbl_from_df(df, header_bg="#eeeeee"):
            if df is None or len(df)==0: 
                return Paragraph("No data.", body)
            rows=[list(df.columns)] + df.copy().round(3).values.tolist()
            t = Table(rows, hAlign='LEFT')
            t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor(header_bg)),
                                   ('GRID',(0,0),(-1,-1),0.25,colors.grey),
                                   ('FONTSIZE',(0,0),(-1,-1),8)]))
            return t
        story.append(Paragraph("Best corners to attack", styles['Heading3'])); story.append(tbl_from_df(loss_df))
        story.append(Spacer(1,6))
        story.append(Paragraph("Where A gains vs B", styles['Heading3'])); story.append(tbl_from_df(gain_df))
        story.append(Spacer(1,6))
        story.append(Paragraph("ERS deployment plan", styles['Heading3'])); story.append(tbl_from_df(ers_df))
        doc.build(story)
        pdf_buf.seek(0)
        st.download_button("Download Performance PDF", data=pdf_buf, file_name=f"PitWallX_PerformancePack_{(track_label or 'Track').replace(' ','_')}.pdf", mime="application/pdf", key="dl_perf_pdf")
    except Exception as e:
        st.error(f"Export failed: {e}")
