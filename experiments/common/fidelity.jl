# Gradient-fidelity runner shared by LIEP-GF (dynamics impairments) and LIEP-RDR (reader, drift, clock errors).
# One job = one condition × one network state: for each of 24 draws, the exact-gradient target(s), then every arm at
# every amplitude; one row per (draw, arm, amplitude, metric). Conditions, arms and levels: ../gf/README.md,
# ../rdr/README.md. Usage (repo root):
#   julia --project=. -t 1 experiments/common/fidelity.jl <card gf|rdr> <condition> <state init|trained>
include(joinpath(@__DIR__, "liep_lib.jl"))
include(joinpath(@__DIR__, "..", "common", "provenance.jl"))
using CSV, DataFrames, Printf, Serialization

const NDRAW = parse(Int, get(ENV, "FID_NDRAW", "24"))
const B = 32
const AMPS = Float32[0.01, 0.03, 0.1, 0.3]
const PB = Probe()                                          # point B: 3,340 steps per gradient
const TOTAL = lockin_steps(PB)
const T_MID = TOTAL * PB.dt / 2                             # drift target time (835)
const HP_τ = 5f0 / PB.ω_p                                   # AC coupling time constant (250)
const TRAINED = joinpath(@__DIR__, "trained", "paper_centred_e2_s1.jls")

# ------------------------------------------------------------------ arms (all 3,340 steps)
function arm_call(arm::Symbol, amp::Float32; dyn, reader, rng, clock = nothing, se = 1)
    p = Probe(PB; ε = amp, se = se)
    arm === :lockin && return (ps, x, c) -> est_lockin(ps, x, c, p; dyn = dyn, reader = reader, rng = rng, clock = clock)
    arm === :static_sq && return (ps, x, c) -> est_static_sq(ps, x, c, p; dyn = dyn, reader = reader, rng = rng)
    half = (TOTAL - PB.T_free) ÷ 2
    arm === :centred && return (ps, x, c) -> est_centred(ps, x, c, Probe(p; T_nudge = half); dyn = dyn, reader = reader,
                                                       rng = rng, window = 0.5)
    arm === :centred_snap && return (ps, x, c) -> est_centred(ps, x, c, Probe(p; T_nudge = half); dyn = dyn,
                                                            reader = reader, rng = rng, window = 0.0)
    arm === :classic && return (ps, x, c) -> est_classic(ps, x, c, Probe(p; T_free = TOTAL ÷ 2, T_nudge = TOTAL ÷ 2);
                                                       dyn = dyn, reader = reader, rng = rng, window = 0.5)
    error("unknown arm $arm")
end
const ARMS4 = [:lockin, :static_sq, :centred, :classic]
const MOD2 = [:lockin, :static_sq]                         # arms with a modulated signal (AC coupling defined)

# ------------------------------------------------------------------ states and draws
function load_state(state::String)
    chain, ps, st = paper_net(1)
    state == "init" && return ps
    state == "trained" && return deserialize(TRAINED)
    error("unknown state $state")
end
const XTE, YTE = fmnist(:test, NDRAW * B)
draw_data(d) = (idx = (d - 1) * B .+ (1:B); (XTE[:, idx], CodebookCost(paper_codes(1), YTE[idx])))
dims_of(ps) = (size(ps[first(keys(ps))].weight, 2), [size(ps[k].weight, 1) for k in keys(ps)]...)

"Median free-state drive magnitude per layer (r_ref for non-isochrony)."
function drive_medians(ps, x, cost)
    c = Ctx(ps, x, cost, IDEAL, PB.dt); Z = settle(c, 0f0, 2000, Xoshiro(0)); n = length(Z)
    map(1:n) do l
        g = l == 1 ? c.drive0 : c.Wc[l] * Z[l - 1] .+ c.b[l]
        l < n && (g = g .+ c.Wt[l + 1] * Z[l + 1])
        Float32(median(abs.(g)))
    end
end

# ------------------------------------------------------------------ conditions
# Each returns, for a draw: dyn, a reader factory (fresh per estimate: coloured noise is stateful), the arms, an
# optional clock factory, se, the physical-target Dyn (nothing = nominal only) and a parameter shift for drift.
Base.@kwdef struct Cond
    dyn::Any = (d, ps, x, c) -> IDEAL
    reader::Any = d -> EXACT
    arms::Vector{Symbol} = ARMS4
    clock::Any = d -> nothing
    se::Int = 1
    physical::Bool = false                                  # static impairment: also score against the device's gradient
    target_ps::Any = nothing                                # (d, ps) -> ps at the drift midpoint, or nothing
    target_dyn::Any = nothing                               # (d, ps, x, c) -> Dyn for the drift-midpoint target
end

cplx_offsets(σ, sizes, seed) = (r = Xoshiro(80_000 + seed);
    [σ .* (randn(r, Float32, sz) .+ 1f0im .* randn(r, Float32, sz)) for sz in sizes])
hebb_sizes(ps) = [size(ps[k].weight) for k in keys(ps)]

function condition(card::String, name::String)
    parts = split(name, "_"); kind = parts[1]; lv = length(parts) > 1 ? parse(Float32, parts[2]) : 0f0
    ac = "ac" in parts
    if card == "gf"
        kind == "clean" && return Cond(arms = [ARMS4; :centred_snap])
        kind == "xi" && return Cond(dyn = (d, ps, x, c) -> Dyn(ξ = lv), arms = [ARMS4; :centred_snap])
        if kind == "sig"
            trim = parts[3]                                 # untrimmed | phase | full
            mk = function (d, ps, x, c)
                δ = draw_per_neuron(dims_of(ps), lv, d)
                trim == "untrimmed" ? Dyn(δω = δ) : Dyn(δω = δ, emit_c = trim_factors(δ, PB.dt; kind = Symbol(trim)))
            end
            return Cond(dyn = mk, physical = true)
        end
        kind == "gain" && return Cond(dyn = (d, ps, x, c) -> Dyn(gain = draw_per_neuron(dims_of(ps), lv, d; mean = 1f0)),
                                      physical = true)
        if kind == "iso"
            mk = function (d, ps, x, c)
                r = drive_medians(ps, x, c)
                Dyn(iso = lv ./ r, r_ref = r)               # ν·γ/r_ref per layer, γ = 1
            end
            return Cond(dyn = mk, physical = true)
        end
    elseif card == "rdr"
        arms = ac ? MOD2 : ARMS4
        hp = ac ? HP_τ : 0f0
        kind == "range" && return Cond(reader = d -> Reader(hp_τ = hp, stats = ReadStats()), arms = arms)
        kind == "white" && return Cond(reader = d -> Reader(σh = lv, hp_τ = hp, stats = ReadStats()), arms = arms)
        kind == "pink" && return Cond(reader = d -> Reader(noise = PinkNoise(lv; seed = d), hp_τ = hp, stats = ReadStats()),
                                      arms = arms)
        if kind in ("offin", "offout")
            mk = function (d)
                O = cplx_offsets(lv, hebb_sizes(load_state("init")), d)
                kind == "offin" ? Reader(off_in = l -> O[l], hp_τ = hp, stats = ReadStats()) :
                                  Reader(off_prod = l -> O[l], hp_τ = hp, stats = ReadStats())
            end
            return Cond(reader = mk, arms = arms)
        end
        if kind == "wdrift"
            r = lv / Float32(TOTAL * PB.dt)
            tps = function (d, ps)
                Wdir, _ = drift_dirs(Dyn(wdrift = r, drift_seed = d), [Matrix{Float32}(ps[k].weight) for k in keys(ps)])
                NamedTuple(k => merge(ps[k], (weight = ps[k].weight .* (1f0 .+ (r * Float32(T_MID)) .* Wdir[i]),))
                           for (i, k) in enumerate(keys(ps)))
            end
            return Cond(dyn = (d, ps, x, c) -> Dyn(wdrift = r, drift_seed = d),
                        reader = d -> (ac ? Reader(hp_τ = hp) : EXACT), arms = arms, target_ps = tps)
        end
        if kind == "gdrift"
            r = lv / Float32(TOTAL * PB.dt)
            tdyn = function (d, ps, x, c)
                _, gdir = drift_dirs(Dyn(gdrift = r, drift_seed = d), [Matrix{Float32}(ps[k].weight) for k in keys(ps)])
                Dyn(gain = [1f0 .+ (r * Float32(T_MID)) .* g for g in gdir])
            end
            return Cond(dyn = (d, ps, x, c) -> Dyn(gdrift = r, drift_seed = d),
                        reader = d -> (ac ? Reader(hp_τ = hp) : EXACT), arms = arms, target_dyn = tdyn)
        end
        P = period_steps(PB); off = PB.T_free + PB.warm_c * P     # reference sample te ↔ absolute step off + te + 1
        if kind == "jit"                                    # (a) independent sampling jitter
            return Cond(reader = d -> (φ = lv .* randn(Xoshiro(60_000 + d), Float32, PB.n_cyc * P + 1);
                                      Reader(phase = te -> φ[te + 1])), arms = [:lockin])
        end
        if kind in ("clkanc", "clkfree")                    # (b) reader clock frequency error, anchored or not
            mk = function (d)
                φ0 = kind == "clkfree" ? Float32(π) * (2f0 * rand(Xoshiro(61_000 + d), Float32) - 1f0) : 0f0
                Reader(phase = te -> φ0 + PB.ω_p * lv * (off + te + 1) * PB.dt)
            end
            return Cond(reader = mk, arms = [:lockin])
        end
        if kind in ("walkshared", "walksep")                # (c) probe-clock random walk; reference shares it or not
            Nw = PB.warm_c * P + PB.n_cyc * P
            walk(d) = cumsum(Float32(lv / sqrt(Nw)) .* randn(Xoshiro(62_000 + d), Float32, Nw))
            return Cond(clock = d -> (w = walk(d); t -> w[t]),
                        reader = d -> (kind == "walkshared" ? (w = walk(d); Reader(phase = te -> w[PB.warm_c * P + te + 1])) :
                                       EXACT),
                        arms = [:lockin])
        end
        if kind == "adc"
            b = Int(lv)
            return Cond(reader = d -> Reader(bits = b, fs = ac ? 0.005f0 : 1f0, hp_τ = hp, stats = ReadStats()), arms = arms)
        end
        kind == "se" && return Cond(reader = d -> Reader(σh = 1f-3), se = Int(lv))
    end
    error("unknown condition $card/$name")
end

# ------------------------------------------------------------------ one job
function run_job(card, name, state)
    cond = condition(card, name)
    ps = load_state(state)
    out = joinpath(@__DIR__, "..", card, "results"); mkpath(joinpath(out, "fid"))
    haskey(ENV, "FID_DRY") && (out = joinpath(out, "dry"); mkpath(joinpath(out, "fid")))   # one-draw dry runs, not results
    rows = NamedTuple[]
    row!(d, arm, amp, target, metric, value) = push!(rows, (item = card == "gf" ? "LIEP-GF" : "LIEP-RDR", arm = String(arm),
        model = name, state = state, seed = d, amp = Float64(amp), target = target, metric = metric, value = Float64(value)))
    t0 = time()
    for d in 1:NDRAW
        x, cost = draw_data(d)
        dyn = cond.dyn(d, ps, x, cost)
        targets = Dict{String, Any}()
        gn, info = exact_gradient(ps, x, cost)
        targets["nominal"] = flatg(gn)
        row!(d, :exact, 0, "nominal", "settle_res", info.settle_res); row!(d, :exact, 0, "nominal", "adjoint_res", info.adjoint_res)
        if cond.physical
            gp, ip = exact_gradient(ps, x, cost, dyn)
            targets["physical"] = flatg(gp)
            row!(d, :exact, 0, "physical", "settle_res", ip.settle_res); row!(d, :exact, 0, "physical", "adjoint_res", ip.adjoint_res)
            row!(d, :exact, 0, "physical", "cos_vs_nominal", cosine(targets["physical"], targets["nominal"]))
            # the network is multistable per example: the nominal gradient in the device's own basin (nominal settle
            # started from the device's emitted fixed point), and how many examples sit in a different basin
            gl, il = exact_gradient(ps, x, cost; init = ip.emitted)
            targets["nominal_local"] = flatg(gl)
            row!(d, :exact, 0, "nominal_local", "settle_res", il.settle_res)
            row!(d, :exact, 0, "physical", "cos_vs_nominal_local", cosine(targets["physical"], targets["nominal_local"]))
            sw = sum(vec(maximum(reduce(vcat, [abs.(il.emitted[l] .- info.emitted[l]) for l in eachindex(il.emitted)]); dims = 1)) .> 0.1)
            row!(d, :exact, 0, "physical", "n_basin_switched", sw)
        end
        if cond.target_ps !== nothing || cond.target_dyn !== nothing
            pm = cond.target_ps === nothing ? ps : cond.target_ps(d, ps)
            dm = cond.target_dyn === nothing ? IDEAL : cond.target_dyn(d, ps, x, cost)
            gm, im = exact_gradient(pm, x, cost, dm)
            targets["midpoint"] = flatg(gm)
            row!(d, :exact, 0, "midpoint", "settle_res", im.settle_res)
            row!(d, :exact, 0, "midpoint", "cos_vs_nominal", cosine(targets["midpoint"], targets["nominal"]))
        end
        for (ai, arm) in enumerate(cond.arms), (ki, amp) in enumerate(AMPS)
            reader = cond.reader(d)
            f = arm_call(arm, amp; dyn = dyn, reader = reader, rng = Xoshiro(1_000_000 + 1000d + 10ai + ki),
                         clock = cond.clock(d), se = cond.se)
            g = flatg(f(ps, x, cost))
            for (tn, tg) in targets
                row!(d, arm, amp, tn, "cos", cosine(g, tg)); row!(d, arm, amp, tn, "norm_ratio", norm(g) / norm(tg))
            end
            if reader isa Reader && reader.stats !== nothing
                st = reader.stats                                 # flatg order: per layer weight, bias_real, bias_imag
                nw = [length(ps[k].weight) for k in keys(ps)]; nb = [length(ps[k].bias_real) for k in keys(ps)]
                o = cumsum([0; nw .+ 2 .* nb])
                gw = [g[o[l] .+ (1:nw[l])] for l in eachindex(nw)]
                for l in eachindex(nw)
                    row!(d, arm, amp, "layer$l", "in_rms", stat_rms(st, l)); row!(d, arm, amp, "layer$l", "in_peak", st.peak[l])
                    row!(d, arm, amp, "layer$l", "sig_rms", amp * sqrt(mean(abs2, gw[l])))    # Hebbian modulation ≈ amp·|g|
                end
            end
        end
        @printf("%s/%s/%s draw %d done (%.0f s)\n", card, name, state, d, time() - t0); flush(stdout)
    end
    df = DataFrame(rows)
    tag = "$(name)__$(state)"
    CSV.write(joinpath(out, "fid", "$tag.csv"), df)
    write_provenance(joinpath(out, "fid", tag); seeds = collect(1:NDRAW),
                     config = Dict("card" => card, "condition" => name, "state" => state, "amps" => string(AMPS),
                                   "n_draw" => NDRAW, "batch" => B))
    return df
end

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(parse(Int, get(ENV, "FID_BLAS", "1")))
    run_job(ARGS[1], ARGS[2], ARGS[3])
end
