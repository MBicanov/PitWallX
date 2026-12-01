"""Race replay from lap timing available at a decision point."""

import numpy as np


def prepare_laps(frame):
    """Keep explicit tyre age where available, including same-compound stops."""
    ordered = frame.sort_values(["driver", "lap"]).copy()
    drivers = ordered.groupby("driver")
    inferred_stint = (
        ordered["tyre"].ne(drivers["tyre"].shift())
        | drivers["lap"].diff().ne(1)
    ).groupby(ordered["driver"]).cumsum()
    inferred_age = ordered.groupby([ordered["driver"], inferred_stint]).cumcount() + 1
    age = ordered["tyre_age"] if "tyre_age" in ordered else inferred_age
    ordered["tyre_age"] = age.where(age.ge(1), inferred_age)
    if "elapsed_s" not in ordered:
        contiguous = drivers.cumcount().add(1).eq(ordered["lap"])
        contiguous = contiguous.groupby(ordered["driver"]).cummin()
        ordered["elapsed_s"] = drivers["lap_time_s"].cumsum().where(contiguous)
    return ordered


def _fit_pace(history, lap, fuel_gain, wear_prior):
    known = history[(history["lap"] <= lap) & (history["tyre"] == history.iloc[-1]["tyre"])]
    known = known[known["tyre_age"] >= 2]
    if "clean_lap" in known:
        known = known[known["clean_lap"]]
    known = known.tail(12)
    if len(known) < 3:
        return None
    ages = known["tyre_age"].to_numpy(dtype=float)
    pace = known["lap_time_s"].to_numpy(dtype=float) - fuel_gain * (lap - known["lap"])
    x = ages - ages.mean()
    # Shrink short or noisy stints toward the wear prior.
    wear = float(np.clip((x @ (pace - pace.mean()) + 30 * wear_prior) / (x @ x + 30), 0, 0.5))
    fresh_pace = float(np.median(pace - wear * (ages - 1)))
    residuals = pace - fresh_pace - wear * (ages - 1)
    noise = max(0.15, float(1.4826 * np.median(np.abs(residuals - np.median(residuals)))))
    return fresh_pace, wear, noise


def replay(frame, driver, lap, horizon, extend, pit_loss, fuel_gain, new_pace_delta,
           new_wear, warmup, traffic_laps, iterations):
    """Compare one-stop plans using shared draws, with positive gains favoring boxing."""
    target = frame[(frame["driver"] == driver) & (frame["lap"] == lap)]
    cutoff = target["elapsed_s"].iloc[-1] if not target.empty else np.nan
    if not np.isfinite(cutoff):
        raise ValueError("Replay needs a race clock at the selected lap.")
    history = frame[(frame["lap"] <= lap) & (frame["elapsed_s"] <= cutoff)]
    cars = {}
    for name, rows in history.groupby("driver"):
        last = rows.iloc[-1]
        laps_behind = lap - int(last["lap"])
        if laps_behind > 1:
            continue
        fitted = _fit_pace(rows, lap, fuel_gain, new_wear)
        if fitted is not None:
            fresh, wear, noise = fitted
            age = float(last["tyre_age"])
            clock = float(last["elapsed_s"])
            # A trailing car may still be on the decision lap when the target crosses.
            clock += laps_behind * (fresh + wear * age)
            cars[name] = (clock, age + laps_behind, fresh, wear, noise)

    if driver not in cars:
        raise ValueError("This driver needs a race clock and at least three usable laps on the current compound.")

    rng = np.random.default_rng(42)
    elapsed, age, fresh, wear, noise = cars[driver]
    steps = np.arange(1, horizon + 1)
    old_wear = np.clip(rng.normal(wear, noise / max(age, 4), iterations), 0, 0.5)
    fresh_delta = rng.normal(new_pace_delta, noise, iterations)
    next_wear = np.clip(rng.normal(new_wear, 0.035, iterations), 0, 0.5)
    shared_pit_loss = np.maximum(0, rng.normal(pit_loss, 0.5, iterations))
    fuel = fuel_gain * steps
    old_laps = fresh + old_wear[:, None] * (age + steps - 1) - fuel
    traffic_noise = {name: rng.normal(0, car[-1], iterations) for name, car in cars.items()}
    plans = {}

    for delay in (0, 1, extend):
        new_age = steps - delay
        new_laps = fresh + fresh_delta[:, None] + next_wear[:, None] * (new_age - 1) - fuel
        new_laps[:, delay] += warmup
        projected = np.where(steps <= delay, old_laps, new_laps)
        stop_step = delay + 1
        rejoin_clock = elapsed + projected[:, :stop_step].sum(axis=1) + shared_pit_loss
        ahead = np.zeros(iterations, dtype=int)
        gap = np.full(iterations, np.inf)
        traffic_penalty = np.zeros(iterations)
        nearest = np.full(iterations, "", dtype=object)

        for name, (clock, other_age, other_fresh, other_wear, _) in cars.items():
            if name == driver:
                continue
            rival_pace = other_fresh + other_wear * (other_age + stop_step - 1) - fuel[delay]
            rival_clock = clock + stop_step * (other_fresh + other_wear * (
                other_age + (stop_step - 1) / 2
            )) - fuel[:stop_step].sum()
            rival_gap = rejoin_clock - rival_clock
            ahead += rival_gap > 0
            closer = (rival_gap > 0) & (rival_gap < gap)
            gap[closer] = rival_gap[closer]
            nearest[closer] = name
            remaining = min(traffic_laps, horizon - stop_step)
            pace_loss = np.maximum(0, rival_pace - new_laps[:, delay] + warmup)
            sampled_loss = np.maximum(0, remaining * pace_loss + traffic_noise[name])
            traffic_penalty[closer] = sampled_loss[closer]

        traffic_penalty[(gap > 1.5) | (horizon == stop_step) | (traffic_laps == 0)] = 0
        clean_time = projected.sum(axis=1) + shared_pit_loss
        names, counts = np.unique(nearest, return_counts=True)
        plans[delay] = {
            "clean": clean_time,
            "total": clean_time + traffic_penalty,
            "traffic": traffic_penalty,
            "position": ahead + 1,
            "ahead": str(names[np.argmax(counts)]) or None,
        }

    return plans, len(cars)


def rank_plans(plans, extend):
    rows = []
    for delay, label in ((0, "Box now"), (1, "Box next lap"), (extend, f"Extend {extend} laps")):
        plan = plans[delay]
        gain = plans[extend]["total"] - plan["total"]
        p5, p50, p95 = np.percentile(gain, [5, 50, 95])
        rows.append({
            "Plan": label,
            "p5 gain (s)": round(float(p5), 2),
            "p50 gain (s)": round(float(p50), 2),
            "p95 gain (s)": round(float(p95), 2),
            "Median rejoin rank": int(np.percentile(plan["position"], 50, method="nearest")),
            "Most likely car ahead": plan["ahead"] or "—",
            "Median traffic loss (s)": round(float(np.median(plan["traffic"])), 2),
        })
    budget = np.median(plans[extend]["total"] - plans[0]["clean"])
    return rows, float(budget)
