# LIEP-KDMG: settling rate κ and single-batch gradient fidelity on REGEN's damaged pretrained networks (README).
# Usage (repo root, strongarm CPU): julia --project=. -t 40 experiments/kdmg/kdmg.jl [smoke]
# Writes results/kdmg.csv (long format) and results/summary.csv, with provenance.
include(joinpath(@__DIR__, "..", "common", "liep_lib.jl"))
include(joinpath(@__DIR__, "..", "common", "provenance.jl"))
using CSV, DataFrames, Printf, Serialization
BLAS.set_num_threads(1)
const SMOKE = length(ARGS) > 0 && ARGS[1] == "smoke"
const OUT = joinpath(@__DIR__, "results"); mkpath(OUT)
const SEED = 0x42; const B = 32
const NB = SMOKE ? 1 : 4; const DRAWS = SMOKE ? (1:1) : (1:3)
const CONDS = SMOKE ? [("none", 0f0), ("gaussian", 24f0)] :
    [("none", 0f0), ("gaussian", 0.3f0), ("gaussian", 2.35f0), ("gaussian", 7f0), ("gaussian", 12f0), ("gaussian", 24f0),
     ("lognormal", 2f0), ("stuck_sat", 0.5f0), ("stuck_sat", 0.9f0), ("stuck_zero", 0.99f0)]

ps = deserialize(joinpath(@__DIR__, "..", "regen", "results", "recovery", "pretrain.jls"))
codes = paper_codes(Int(SEED))
Xte, yte = fmnist(:test)
batches = [(Xte[:, (r - 1) * B .+ (1:B)], CodebookCost(codes, yte[(r - 1) * B .+ (1:B)])) for r in 1:NB]

"recovery.jl's damage(), unchanged (same per-draw seeding: Xoshiro(10_000·draw + round(1000·level)))."
function damage(ps, kind, level, rng)
    W = Dict{Symbol, Any}()
    for k in keys(ps)
        w = ps[k].weight
        if kind == "none"
            W[k] = w
        elseif kind == "gaussian"
            W[k] = w .+ (level * sqrt(mean(abs2, w))) .* randn(rng, Float32, size(w))
        elseif kind == "lognormal"
            W[k] = w .* exp.(level .* randn(rng, Float32, size(w)))
        else
            keep = Float32.(rand(rng, Float32, size(w)) .>= level)
            stuck = kind == "stuck_zero" ? zero(w) : rand(rng, [1f0, -1f0], size(w)) .* maximum(abs, w)
            W[k] = w .* keep .+ (1f0 .- keep) .* stuck
        end
    end
    NamedTuple(k => merge(ps[k], (weight = W[k],)) for k in keys(ps))
end

"grid_ext.jl's trace: distance to the final state per step, from the zero state, Float64."
function trace(ps, x; dt = 0.5, T = 6000)
    θ = _Φparts(ps); z0 = ComplexF64.(PN._phase_input_to_complex(x)); b = size(z0, 2)
    run(f) = (zr = [zeros(size(t.W, 1), b) for t in θ]; zi = [zeros(size(t.W, 1), b) for t in θ];
              for k in 1:T; o = _Φ(zr, zi, θ, real.(z0), imag.(z0), IDEAL, dt); zr = [q[1] for q in o]; zi = [q[2] for q in o]; f(k, zr, zi); end; (zr, zi))
    zs = run((k, a, c) -> nothing); e = zeros(T)
    run((k, a, c) -> (e[k] = sqrt(sum(sum(abs2, a[l] .- zs[1][l]) + sum(abs2, c[l] .- zs[2][l]) for l in eachindex(a)))))
    return e
end
slope(e, sel; dt = 0.5) = length(sel) < 10 ? NaN : -([ones(length(sel)) (sel .* dt)] \ log.(e[sel]))[2]
layer_w(ps, g, l) = (nw = [length(ps[k].weight) for k in keys(ps)]; nb = [length(ps[k].bias_real) for k in keys(ps)]; off = cumsum([0; nw .+ 2 .* nb]); g[off[l] .+ (1:nw[l])])

rows = NamedTuple[]; lk = ReentrantLock(); t0 = time()
row!(cond, arm, d, r, metric, v) = lock(lk) do
    push!(rows, (item = "LIEP-KDMG", arm = arm, model = cond, seed = d, batch = r, metric = metric, value = Float64(v)))
end
P02 = Probe(ε = 0.03f0, ω_p = 0.02f0, n_cyc = 4, warm_c = 2, T_free = 200)
P005 = Probe(ε = 0.03f0, ω_p = 0.005f0, n_cyc = 4, warm_c = 2, T_free = 200)
PC = Probe(ε = 0.1f0, T_free = 200, T_nudge = 100)
jobs = vec([(kind, lev, d, r) for (kind, lev) in CONDS, d in DRAWS, r in 1:NB])
Threads.@threads :dynamic for (kind, lev, d, r) in jobs
    cond = "$(kind)_$(lev)"
    pd = damage(ps, kind, lev, Xoshiro(10_000 * d + round(Int, 1000lev)))
    x, cost = batches[r]
    e = trace(pd, x)
    row!(cond, "settle", d, r, "kappa_tail", slope(e, findall(v -> 1e-9 < v < 1e-3, e)))
    row!(cond, "settle", d, r, "dist_at_1000", e[1000]); row!(cond, "settle", d, r, "dist_at_5000", e[5000])
    ge, info = exact_gradient(pd, x, cost); gx = flatg(ge)
    row!(cond, "exact", d, r, "settle_res", info.settle_res)
    for (arm, g) in (("lockin_w0.02", flatg(est_lockin(pd, x, cost, P02))), ("lockin_w0.005", flatg(est_lockin(pd, x, cost, P005))),
                     ("centred", flatg(est_centred(pd, x, cost, PC))))
        row!(cond, arm, d, r, "cos_exact", cosine(g, gx))
        for l in 1:2; row!(cond, arm, d, r, "cos_l$(l)_exact", cosine(layer_w(pd, g, l), layer_w(pd, gx, l))); end
        row!(cond, arm, d, r, "norm_ratio_exact", norm(Float64.(g)) / norm(Float64.(gx)))
    end
    @printf("%-16s d%d b%d done (%.0f s)\n", cond, d, r, time() - t0); flush(stdout)
end
df = DataFrame(rows); sm = SMOKE ? "_smoke" : ""
CSV.write(joinpath(OUT, "kdmg$(sm).csv"), df)
summ = combine(groupby(df, [:model, :arm, :metric]), :value => (v -> median(filter(isfinite, v))) => :median,
               :value => (v -> minimum(filter(isfinite, v); init = NaN)) => :min, :value => (v -> maximum(filter(isfinite, v); init = NaN)) => :max,
               :value => (v -> count(isfinite, v)) => :n)
summ = stack(summ, [:median, :min, :max, :n], variable_name = :stat, value_name = :value)
CSV.write(joinpath(OUT, "summary$(sm).csv"), summ)
write_provenance(joinpath(OUT, "kdmg$(sm)"); seeds = collect(DRAWS), config = Dict("conds" => string(CONDS), "batches" => NB, "B" => B,
                 "lockin" => "eps 0.03, omega 0.02/0.005, n_cyc 4, warm 2, T_free 200, dt 0.5", "centred" => "beta 0.1, T_free 200, T_nudge 100"))
println("DONE kdmg$(sm) ($(round(Int, time() - t0)) s)")
