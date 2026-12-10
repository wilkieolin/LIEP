# LIEP-NT trainer: the paper's network on one GPU (or the CPU) through the harness, any arm under any impairment.
# Weights and Adam live on the CPU; each estimator moves what it needs to the device. A run checkpoints and resumes, so
# it can span short jobs: rerun the same command until it exits 0.
# Usage (repo root):
#   julia -t 1 --project=<env> experiments/nt/train_nt.jl <cuda|oneapi|cpu> <lockin|static_sq|centred> <condition> <amp> <lr> <seed>
# <condition>: `clean`, or components joined by `+` (a combined platform is just a longer list):
#   xi_<ξ>  detune_<σ/γ>  trim (full emission trim of the detuning)  gain_<σ>  iso_<ν>  wdrift_<total>  gdrift_<total>
#   fdrift_<σ_ω/K over the budget>  fpink_<RMS σ_ω/K> (time-varying detuning, untrimmed; liep_lib `fwander!`)
#   ftau_<τ> fn_<n> fcarry: the 1/f wander's band (fastest τ, count) and persistence across estimates (LIEP-SLOW fpink check, 2026-11-12)
#   white_<σ>  pink_<σ>  offin_<σ>  offout_<σ>  adc_<bits>  ac
# <amp>: ε (lockin, static_sq) or β (centred). Matched time: every arm gets lockin_steps(Probe) integrator steps.
# Environment: NT_OUT (results/train), NT_EPOCHS (8), NT_NTRAIN (60000), NT_VAL (0; 1 = train 50k, score the held-out 10k),
#   NT_NEVAL (all), NT_TFREE (200), NT_MAX_SECONDS (none), NT_MAX_BATCHES (none), NT_CKPT_EVERY (50 batches).
#   NT_HEARTBEAT (a file touched after each gradient, for the launcher's stall watch).
#   How an arm spends its budget (decision 2026-11-04-liep-nt-tuning-budget): NT_OMEGA_P (0.02), NT_NCYC (4), and for centred
#   NT_TNUDGE (matched time) and NT_WINDOW (0.5). A setting over NT_BUDGET (3340) steps per gradient is refused.
#   NT_TAG names the run in place of the tag built from its settings (the tuning harness uses it).
#   Recovery (LIEP-RDRIFT): NT_INIT=<weights .jls> starts from those weights (REGEN's pretrain.jls), NT_DAMAGE=<kind>_<level>
#   damages them with REGEN's damage() (draw = seed; stuck devices masked on every update), NT_CODES_SEED sets the codebook
#   (the pretrained net's is 66 = 0x42; default: seed). Unset, the run is unchanged; set, every epoch is scored.
#   Fig 7's fine-tune recipe (LIEP-EPINIT): NT_BATCH (256), NT_WD (0; weight decay added to the weight gradients before the
#   stuck-device mask, as regen/recovery.jl `decayed`), NT_WARM (1; probe warm-up cycles, the library's T_warmup_cycles).
#   NT_WINDOW=0 reads centred EP's final nudged state (the library's StaticEP(centered = true)). Unset, the run is unchanged.
# Exit: 0 finished (or already finished), 85 stopped at a limit with a checkpoint saved, 86 no usable device here.
# Writes under NT_OUT: <tag>.csv (long format), and <tag>/ with ckpt.jls, weights_e<k>.jls (epochs 0/1/4/8),
#   steps.csv (seconds per gradient), provenance.toml and DONE.
const BACKEND = isempty(ARGS) ? get(ENV, "NT_BACKEND", "cpu") : ARGS[1]
BACKEND == "cuda" && (using LuxCUDA)
BACKEND == "oneapi" && (using oneAPI)
include(joinpath(@__DIR__, "..", "common", "liep_lib.jl"))
include(joinpath(@__DIR__, "..", "common", "provenance.jl"))
include(joinpath(@__DIR__, "..", "rdrift", "damage.jl"))
using CSV, DataFrames, Optimisers, Printf, Serialization, Statistics
const to = BACKEND == "cuda" ? cu : BACKEND == "oneapi" ? oneArray : identity
const dev = to === identity ? identity : to
const DIMS = (784, 256, 64)
const EXIT_LIMIT = 85; const EXIT_NO_DEVICE = 86

# ------------------------------------------------------------------ conditions (definitions as common/fidelity.jl)
function drive_medians(ps, x, cost, dt)
    c = Ctx(ps, x, cost, IDEAL, dt); Z = settle(c, 0f0, 2000, Xoshiro(0)); n = length(Z)
    map(1:n) do l
        g = l == 1 ? c.drive0 : c.Wc[l] * Z[l - 1] .+ c.b[l]
        l < n && (g = g .+ c.Wt[l + 1] * Z[l + 1])
        Float32(median(abs.(g)))
    end
end
cplx_offsets(σ, sizes, seed) = (r = Xoshiro(80_000 + seed);
    [σ .* (randn(r, Float32, sz) .+ 1f0im .* randn(r, Float32, sz)) for sz in sizes])

"Parse a condition into a fixed device (Dyn; per-unit draws set by `seed`) and a factory for a fresh Reader per gradient."
function build_condition(cond::AbstractString, seed::Int, ps, x0, cost0, p::Probe)
    dk = Dict{Symbol, Any}(); rk = Dict{Symbol, Any}(); pink = 0f0; trim = false; ac = false
    total = lockin_steps(Probe()) * p.dt                             # drift is a device rate: per matched-time gradient, whatever this arm spends
    sizes = [size(ps[k].weight) for k in keys(ps)]
    cond == "clean" && return IDEAL, _ -> EXACT, false
    for part in split(cond, "+")
        kind, val = occursin("_", part) ? split(part, "_"; limit = 2) : (part, "0")
        lv = parse(Float32, val)
        if kind == "xi"; dk[:ξ] = lv
        elseif kind == "detune"; dk[:δω] = draw_per_neuron(DIMS, lv, seed)
        elseif kind == "trim"; trim = true
        elseif kind == "gain"; dk[:gain] = draw_per_neuron(DIMS, lv, seed; mean = 1f0)
        elseif kind == "iso"; r = drive_medians(ps, x0, cost0, p.dt); dk[:iso] = lv ./ r; dk[:r_ref] = r
        elseif kind == "wdrift"; dk[:wdrift] = lv / Float32(total); dk[:drift_seed] = seed
        elseif kind == "gdrift"; dk[:gdrift] = lv / Float32(total); dk[:drift_seed] = seed
        elseif kind == "fdrift"; dk[:fdrift] = lv / Float32(total); dk[:drift_seed] = seed   # σ_ω/K reached over the budget
        elseif kind == "fpink"; dk[:fpink] = lv                                                # RMS σ_ω/K of the 1/f wander
        elseif kind == "ftau"; dk[:fpink_τ] = Float64(lv)                                      # the wander's fastest time constant (default 0.5); the band runs ftau·4^j, j < fn
        elseif kind == "fn"; dk[:fpink_n] = Int(lv)                                             # number of OU components (default 7)
        elseif kind == "fcarry"; dk[:fpink_carry] = Any[nothing for _ in sizes]                 # one 1/f process per device, carried across estimates and evaluation (not checkpointed: a resume restarts it)
        elseif kind == "white"; rk[:σh] = lv
        elseif kind == "pink"; pink = lv
        elseif kind == "offin"; O = dev.(cplx_offsets(lv, sizes, seed)); rk[:off_in] = l -> O[l]
        elseif kind == "offout"; O = dev.(cplx_offsets(lv, sizes, seed)); rk[:off_prod] = l -> O[l]
        elseif kind == "adc"; rk[:bits] = Int(lv)
        elseif kind == "ac"; ac = true; rk[:hp_τ] = 5f0 / p.ω_p
        else error("unknown condition component $part")
        end
    end
    if trim
        haskey(dk, :δω) || error("trim needs detune_<σ>")
        dk[:emit_c] = trim_factors(dk[:δω], p.dt; kind = :full)
    end
    haskey(rk, :bits) && (rk[:fs] = ac ? 0.005f0 : 1f0)
    # the 1/f state's clock is the estimate's, which restarts per gradient: one fresh process per gradient
    mk = pink > 0 ? (b -> Reader(; noise = PinkNoise(pink; seed = seed + 1_000_000 * b), rk...)) : (_ -> Reader(; rk...))
    return Dyn(; dk...), mk, ac
end

function gradient(arm::Symbol, ps, x, cost, p::Probe, dyn, reader, rng; T_nudge = nothing, window = 0.5)
    arm === :lockin && return est_lockin(ps, x, cost, p; dyn, reader, rng, to)
    arm === :static_sq && return est_static_sq(ps, x, cost, p; dyn, reader, rng, to)
    arm === :centred && return est_centred(ps, x, cost, Probe(p; T_nudge = something(T_nudge, (lockin_steps(p) - p.T_free) ÷ 2)); dyn, reader, rng, to, window)
    error("unknown arm $arm")
end
steps_per_gradient(arm::Symbol, p::Probe; T_nudge = nothing) = arm === :centred ? p.T_free + 2 * something(T_nudge, (lockin_steps(p) - p.T_free) ÷ 2) : lockin_steps(p)

# ------------------------------------------------------------------ evaluation on the device itself
function device_labels(ps, X, codes, dyn; T = 200, chunk = 2000, rng = Xoshiro(0))
    out = Int[]
    for i in 1:chunk:size(X, 2)
        logits = predict(ps, X[:, i:min(i + chunk - 1, size(X, 2))], codes, dyn; T, to, rng)
        append!(out, [argmax(view(logits, :, b)) for b in 1:size(logits, 2)])
    end
    return out
end
"Accuracy of the device's own settle, and the share of a subset whose class is unchanged by settling twice as long."
function evaluate(ps, Xe, ye, codes, dyn)
    pred = device_labels(ps, Xe, codes, dyn)
    n = min(2000, length(ye))
    long = device_labels(ps, Xe[:, 1:n], codes, dyn; T = 400)
    return mean(pred .== ye), mean(pred[1:n] .== long)
end

"Weight decay as regen/recovery.jl `decayed`: wd·θ added to the weight gradients only (not biases or dynamics parameters)."
decay_grad(g, p, wd) = NamedTuple(k => (g[k] === nothing ? nothing : NamedTuple(q => (q === :weight && g[k][q] !== nothing ? g[k][q] .+ wd .* p[k][q] : g[k][q])
                                         for q in keys(g[k]))) for k in keys(g))

atomic_serialize(path, x) = (tmp = path * ".tmp"; serialize(tmp, x); mv(tmp, path; force = true))
atomic_csv(path, rows) = (tmp = path * ".tmp"; CSV.write(tmp, DataFrame(rows)); mv(tmp, path; force = true))

# ------------------------------------------------------------------ the run
function train(; arm::Symbol, cond::AbstractString, amp::Real, lr::Real, seed::Int, data, out = get(ENV, "NT_OUT", joinpath(@__DIR__, "results", "train")),
               epochs = parse(Int, get(ENV, "NT_EPOCHS", "8")), T_free = parse(Int, get(ENV, "NT_TFREE", "200")),
               max_seconds = parse(Float64, get(ENV, "NT_MAX_SECONDS", "Inf")), max_batches = parse(Float64, get(ENV, "NT_MAX_BATCHES", "Inf")),
               ckpt_every = parse(Int, get(ENV, "NT_CKPT_EVERY", "50")), batch = parse(Int, get(ENV, "NT_BATCH", "256")), score = "test",
               wd = parse(Float32, get(ENV, "NT_WD", "0")), warm_c = parse(Int, get(ENV, "NT_WARM", "1")),
               ω_p = parse(Float32, get(ENV, "NT_OMEGA_P", "0.02")), n_cyc = parse(Int, get(ENV, "NT_NCYC", "4")),
               budget = parse(Int, get(ENV, "NT_BUDGET", "3340")),
               T_nudge = haskey(ENV, "NT_TNUDGE") ? parse(Int, ENV["NT_TNUDGE"]) : nothing,   # centred only; the defaults are matched time, windowed
               window = parse(Float64, get(ENV, "NT_WINDOW", "0.5")))
    Xtr, ytr, Xe, ye = data
    tag = get(ENV, "NT_TAG", "$(arm)_$(cond)_a$(amp)_lr$(lr)_s$(seed)" * (T_free != 200 ? "_tf$(T_free)" : "") *
          (T_nudge === nothing ? "" : "_tn$(T_nudge)") * (window == 0.5 ? "" : "_w$(window)") *
          (ω_p == 0.02f0 ? "" : "_wp$(ω_p)") * (n_cyc == 4 ? "" : "_nc$(n_cyc)"))
    dir = joinpath(out, tag); mkpath(dir); ck = joinpath(dir, "ckpt.jls"); done = joinpath(dir, "DONE")
    isfile(done) && (println("$tag: already done"); return 0)
    t0 = time()
    p = Probe(ε = Float32(amp), ω_p = ω_p, n_cyc = n_cyc, T_free = T_free, warm_c = warm_c)
    steps_per_gradient(arm, p; T_nudge) <= budget || error("$tag spends $(steps_per_gradient(arm, p; T_nudge)) steps per gradient, over the budget of $budget")
    arm === :centred && occursin(r"(^|\+)ac($|\+)", cond) && error("AC coupling is not defined for centred EP")
    codes = paper_codes(parse(Int, get(ENV, "NT_CODES_SEED", string(seed)))); codes_d = dev(codes)
    _, ps, _ = paper_net(seed)                                       # the device's draws depend on the seed and the initial net only
    M = nothing; init = haskey(ENV, "NT_INIT")
    if init                                                          # LIEP-RDRIFT: a pretrained (and damaged) start; the mask is rebuilt the same way on a resume
        ps = deserialize(ENV["NT_INIT"])
        haskey(ENV, "NT_DAMAGE") && ((ps, M) = damage_cell(ps, ENV["NT_DAMAGE"], seed))
    end
    x0 = Xe[:, 1:min(32, size(Xe, 2))]
    dyn, mk_reader, _ = build_condition(cond, seed, ps, x0, CodebookCost(codes, ye[1:min(32, length(ye))]), p)
    opt = Optimisers.setup(Optimisers.Adam(Float32(lr)), ps)
    rng = Xoshiro(seed); nrng = Xoshiro(10_000 + seed)
    ep, nb, perm, nonfinite, total = 1, 0, randperm(rng, length(ytr)), 0, 0
    rows = NamedTuple[]
    row!(e, metric, v) = push!(rows, (item = "LIEP-NT", arm = String(arm), model = String(cond), seed = seed, amp = Float64(amp),
                                      lr = Float64(lr), epoch = e, metric = metric, value = Float64(v)))
    report(e) = begin
        acc, settled = evaluate(ps, Xe, ye, codes, dyn)
        row!(e, score * "_acc", acc); row!(e, "settled_frac", settled)
        atomic_serialize(joinpath(dir, "weights_e$(e).jls"), ps); atomic_csv(joinpath(out, tag * ".csv"), rows)
        @printf("%s epoch %d %s_acc %.4f settled %.3f (%.0f s)\n", tag, e, score, acc, settled, time() - t0); flush(stdout)
    end
    if isfile(ck)
        s = deserialize(ck)
        ps, opt, rng, nrng, ep, nb, perm, nonfinite, total, rows = s.ps, s.opt, s.rng, s.nrng, s.ep, s.nb, s.perm, s.nonfinite, s.total, s.rows
        @printf("%s resumed at epoch %d batch %d\n", tag, ep, nb); flush(stdout)
    else
        row!(0, "steps_per_gradient", steps_per_gradient(arm, p; T_nudge)); report(0)
    end
    save() = atomic_serialize(ck, (; ps, opt, rng, nrng, ep, nb, perm, nonfinite, total, rows))
    log = open(joinpath(dir, "steps.csv"), "a"); position(log) == 0 && (println(log, "unix,epoch,batch,seconds"); flush(log))
    nbatches = length(ytr) ÷ batch
    while ep <= epochs
        while nb < nbatches
            idx = perm[nb * batch .+ (1:batch)]
            te = time()
            g = gradient(arm, ps, Xtr[:, idx], CodebookCost(codes_d, ytr[idx]), p, dyn, mk_reader(total + 1), nrng; T_nudge, window)
            wd == 0f0 || (g = decay_grad(g, ps, wd))                 # before the mask: a stuck device gets exactly zero
            M === nothing || (g = mask_grad(g, M))
            if all(isfinite, flatg(g))
                opt, ps = Optimisers.update(opt, ps, g)
            else
                nonfinite += 1                                       # the device gave no usable gradient: recorded, no step
            end
            nb += 1; total += 1
            @printf(log, "%.0f,%d,%d,%.3f\n", time(), ep, nb, time() - te); flush(log)
            haskey(ENV, "NT_HEARTBEAT") && touch(ENV["NT_HEARTBEAT"])
            nb % ckpt_every == 0 && save()
            if (time() - t0 > max_seconds || total >= max_batches) && !(nb == nbatches && ep == epochs)
                save(); close(log); @printf("%s stopped at epoch %d batch %d (limit)\n", tag, ep, nb); flush(stdout)
                return EXIT_LIMIT
            end
        end
        ep in (1, 4, 8) || ep == epochs || init ? report(ep) : (@printf("%s epoch %d (%.0f s)\n", tag, ep, time() - t0); flush(stdout))
        ep += 1; nb = 0; perm = randperm(rng, length(ytr)); save()
    end
    close(log)
    row!(epochs, "nonfinite_gradients", nonfinite); row!(epochs, "gradients", total)
    M === nothing || row!(epochs, "stuck_drift", stuck_drift(ps, ENV["NT_DAMAGE"], seed, M))   # must be 0: stuck devices never moved
    atomic_csv(joinpath(out, tag * ".csv"), rows)
    write_provenance(dir; seeds = [seed], config = Dict("arm" => String(arm), "condition" => String(cond), "amp" => Float64(amp), "lr" => Float64(lr),
        "epochs" => epochs, "batch" => batch, "T_free" => T_free, "omega_p" => Float64(p.ω_p), "n_cyc" => p.n_cyc, "budget" => budget, "steps_per_gradient" => steps_per_gradient(arm, p; T_nudge), "T_nudge" => something(T_nudge, -1), "window" => Float64(window), "backend" => BACKEND, "init" => get(ENV, "NT_INIT", ""), "weight_decay" => Float64(wd), "warm_c" => warm_c, "damage" => get(ENV, "NT_DAMAGE", ""), "codes_seed" => get(ENV, "NT_CODES_SEED", string(seed)),
        "score" => score, "NEOReadDebugKeys" => get(ENV, "NEOReadDebugKeys", ""), "ExperimentalEnableDeviceAllocationCache" => get(ENV, "ExperimentalEnableDeviceAllocationCache", "")))
    rm(ck; force = true); touch(done); println("DONE $tag")
    return 0
end

"(Xtr, ytr, Xe, ye) per the environment; a run scores either the 10k test set or the held-out last 10k of the training set."
function load_data()
    ntrain = parse(Int, get(ENV, "NT_NTRAIN", "60000")); val = get(ENV, "NT_VAL", "0") == "1"
    Xtr, ytr = fmnist(:train, val ? 60000 : ntrain)
    Xe, ye = val ? (Xtr[:, 50_001:end], ytr[50_001:end]) : fmnist(:test)
    val && ((Xtr, ytr) = (Xtr[:, 1:min(ntrain, 50_000)], ytr[1:min(ntrain, 50_000)]))
    neval = parse(Int, get(ENV, "NT_NEVAL", string(length(ye))))
    return (Xtr, ytr, Xe[:, 1:neval], ye[1:neval]), val ? "val" : "test"
end

if abspath(PROGRAM_FILE) == @__FILE__
    try
        Array(dev(ones(Float32, 4)) .+ 1f0)                          # a tile that didn't come up is the tile's fault, not the run's
    catch e
        println("NO DEVICE: ", sprint(showerror, e)[1:min(end, 300)]); exit(EXIT_NO_DEVICE)
    end
    data, score = load_data()
    exit(train(; arm = Symbol(ARGS[2]), cond = ARGS[3], amp = parse(Float64, ARGS[4]), lr = parse(Float64, ARGS[5]), seed = parse(Int, ARGS[6]), data, score))
end
