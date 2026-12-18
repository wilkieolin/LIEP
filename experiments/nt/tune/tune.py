#!/usr/bin/env python3
"""LIEP-NT fair tuning: one Optuna study per arm and setting, driven in rounds over the launcher's run lists.

  tune.py step --dir <out> [--trials 30 --batch 10 --epochs 4 --ntrain 50000 --neval 10000 --seed 100]

records every finished trial, then writes the next list to <out>/tune/current.list and prints its length (0: all studies are
complete). Trials still unfinished stay on the list, so a job that ran out of time is picked up by the next. Only this script
touches the journal, and one job at a time should drive a directory. Budget and search space: ../README.md, "Fair tuning".
"""
import argparse, csv, hashlib, json, math, os, statistics, zlib
import optuna

BUDGET, T_FREE, DT = 3340, 200, 0.5
SETTINGS = {"clean": "clean",
            "cmos": "detune_0.3+trim+xi_0.045+gain_0.01+white_1e-3+pink_3e-4+offout_1e-5"}
ARMS = ("lockin", "static_sq", "centred")
AMP = (0.01, 1.0); LR = (3e-4, 3e-2); SPEND = (200, BUDGET - T_FREE)      # the same ranges for every arm


def sig(x, n=4):
    return float(f"{x:.{n - 1}e}")


def suggest(trial, arm):
    """Four parameters for every arm: amplitude, learning rate, steps after the free settle, and one on how those are used."""
    amp, lr = trial.suggest_float("amp", *AMP, log=True), trial.suggest_float("lr", *LR, log=True)
    spend = trial.suggest_int("spend", *SPEND, log=True)
    out = {"amp": sig(amp), "lr": sig(lr), "spend": spend}
    if arm == "centred":
        out["window"] = trial.suggest_categorical("window", [0.25, 0.5, 1.0])
        out["T_nudge"] = spend // 2
        out["steps"] = T_FREE + 2 * out["T_nudge"]
    else:
        out["n_cyc"] = trial.suggest_categorical("n_cyc", [1, 2, 4])
        period = spend // (1 + out["n_cyc"])                              # warm-up cycle + n_cyc
        out["omega_p"] = sig(2 * math.pi / (period * DT), 7)
        assert round(2 * math.pi / (out["omega_p"] * DT)) == period
        out["steps"] = T_FREE + (1 + out["n_cyc"]) * period
    assert out["steps"] <= BUDGET
    return out


def list_line(tag, arm, cond, p, a):
    env = [f"NT_TAG={tag}", "NT_VAL=1", f"NT_EPOCHS={a.epochs}", f"NT_NTRAIN={a.ntrain}", f"NT_NEVAL={a.neval}", f"NT_BUDGET={BUDGET}"]
    env += [f"NT_TNUDGE={p['T_nudge']}", f"NT_WINDOW={p['window']}"] if arm == "centred" else [f"NT_OMEGA_P={p['omega_p']}", f"NT_NCYC={p['n_cyc']}"]
    return " ".join(env + [arm, cond, repr(p["amp"]), repr(p["lr"]), str(a.seed)])


def line_id(line):                                                        # as launch/worker.sh
    return hashlib.md5(" ".join(line.split(" ")).encode()).hexdigest()[:12]


def read_result(train, tag):
    rows = list(csv.DictReader(open(os.path.join(train, tag + ".csv"))))
    last = max(int(r["epoch"]) for r in rows if r["metric"] == "val_acc")
    get = lambda m: next((float(r["value"]) for r in rows if r["metric"] == m and int(r["epoch"]) == last), float("nan"))
    with open(os.path.join(train, tag, "steps.csv")) as f:
        secs = [float(r["seconds"]) for r in csv.DictReader(f)]
    return {"value": get("val_acc"), "settled_frac": get("settled_frac"), "nonfinite": get("nonfinite_gradients"),
            "gradients": get("gradients"), "s_per_grad": sig(statistics.median(secs)) if secs else float("nan")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["step"])
    ap.add_argument("--dir", required=True)
    for k, d in dict(trials=30, batch=10, epochs=4, ntrain=50000, neval=10000, seed=100).items():
        ap.add_argument("--" + k, type=int, default=d)
    a = ap.parse_args()
    td = os.path.join(a.dir, "tune"); os.makedirs(td, exist_ok=True)
    train = os.path.join(a.dir, "train")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(os.path.join(td, "studies.journal")))
    pending_path, table_path = os.path.join(td, "pending.json"), os.path.join(td, "trials.csv")
    pending = json.load(open(pending_path)) if os.path.exists(pending_path) else {}   # tag -> study, number, arm, setting, params, line
    table = list(csv.DictReader(open(table_path))) if os.path.exists(table_path) else []
    studies = {}

    def study(setting, arm, n_round=0):
        name = f"{setting}_{arm}"
        sampler = optuna.samplers.TPESampler(seed=(zlib.crc32(name.encode()) + a.seed + n_round) % 2**31, multivariate=True,
                                             constant_liar=True, n_startup_trials=a.batch)
        return optuna.create_study(study_name=name, storage=storage, direction="maximize", sampler=sampler, load_if_exists=True)

    # record what finished
    for tag, t in list(pending.items()):
        s = studies.setdefault((t["setting"], t["arm"]), study(t["setting"], t["arm"]))
        failed = os.path.exists(os.path.join(a.dir, "failed", line_id(t["line"])))
        if os.path.exists(os.path.join(train, tag, "DONE")):
            r = read_result(train, tag); state = "complete"
            s.tell(t["number"], r["value"] if math.isfinite(r["value"]) else 0.0)
        elif failed:
            r = {}; state = "failed"
            s.tell(t["number"], state=optuna.trial.TrialState.FAIL)            # counts against the arm's budget; see trials.csv
        else:
            continue
        table.append({"tag": tag, "setting": t["setting"], "arm": t["arm"], "trial": t["number"], "state": state, **t["params"], **r})
        del pending[tag]

    # ask for the next round, unless one is still out
    if not pending:
        n_round = len(table)
        for setting, cond in SETTINGS.items():
            for arm in ARMS:
                s = study(setting, arm, n_round)
                for _ in range(min(a.batch, a.trials - len(s.trials))):
                    trial = s.ask(); p = suggest(trial, arm)
                    tag = f"{setting}_{arm}_t{trial.number:03d}"
                    pending[tag] = dict(setting=setting, arm=arm, number=trial.number, params=p, line=list_line(tag, arm, cond, p, a))
    keys = sorted({k for r in table for k in r}, key=lambda k: (k not in ("tag", "setting", "arm", "trial", "state", "value"), k))
    if table:
        with open(table_path + ".tmp", "w", newline="") as f:
            w = csv.DictWriter(f, keys, restval=""); w.writeheader(); w.writerows(table)
        os.replace(table_path + ".tmp", table_path)
    with open(pending_path + ".tmp", "w") as f:
        json.dump(pending, f, indent=0)
    os.replace(pending_path + ".tmp", pending_path)
    with open(os.path.join(td, "current.list.tmp"), "w") as f:
        f.writelines(t["line"] + "\n" for t in pending.values())
    os.replace(os.path.join(td, "current.list.tmp"), os.path.join(td, "current.list"))
    print(len(pending))


if __name__ == "__main__":
    main()
