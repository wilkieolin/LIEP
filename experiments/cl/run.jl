# LIEP-CL runs (README). Usage (repo root), one thread each:
#   julia --project=. -t 1 …/cl/run.jl train <arm> <σ/K0> <trim 0|1> <seed> <lr> <amp> <k> [val] [mu=1] [nu=0] [comp=0] [epochs=40]
#   julia --project=. -t 32 …/cl/run.jl fid <σ/K0> <trim 0|1> <state init|trained> <seed> <lockin_amp,k> <centred_amp,k> <train-file-prefix> [nu=0] [comp=0]
# Long-format CSV per run, with provenance. Devices (detunings) and weights are seeded by <seed>.
include(joinpath(@__DIR__, "cl_lib.jl"))
include(joinpath(@__DIR__, "..", "common", "provenance.jl"))
using CSV, DataFrames, Serialization, Printf
BLAS.set_num_threads(1)
const OUT = joinpath(@__DIR__, "results"); const K0 = 0.67    # median hidden drive at init (gates.jl, seed 42)
const NE_ = 12800; const BS = 64
opt(key, d) = (for a in ARGS; startswith(a, key * "=") && return parse(Float64, split(a, "=")[2]); end; d)
D = digits()
part = ARGS[1]
if part == "train"
    arm = Symbol(ARGS[2]); ratio = parse(Float64, ARGS[3]); trim = ARGS[4] == "1"; seed = parse(Int, ARGS[5])
    lr = parse(Float64, ARGS[6]); amp = parse(Float64, ARGS[7]); k = parse(Int, ARGS[8]); val = "val" in ARGS
    μ = opt("mu", 1.0); ν = opt("nu", 0.0); comp = opt("comp", 0.0) == 1; EPOCHS = Int(opt("epochs", 40.0)); ne = Int(opt("ne", NE_))
    tag = "$(arm)_r$(ratio)_t$(Int(trim))_s$(seed)_lr$(lr)_a$(amp)_k$(k)_mu$(μ)_nu$(ν)" * (val ? "_val" : "") * (EPOCHS == 40 ? "" : "_e$EPOCHS") * (ne == NE_ ? "" : "_ne$ne") * (comp ? "_comp" : "")
    sub = val ? "tune" : "train"; mkpath(joinpath(OUT, sub))
    u = detune(ratio * K0, seed; trim = trim, μ = μ, ν = ν, comp = comp); n = init_net(seed); est = Est(arm = arm, amp = amp, k = k, ne = ne)
    tr = val ? D.tr : vcat(D.tr, D.va); ev = val ? D.va : D.te; a = Adam(n); rng = Xoshiro(seed + 5000)
    rows = NamedTuple[]
    emit(ep, m, v) = push!(rows, (item = "LIEP-CL", arm = String(arm), model = "sl", seed = seed, sigma_over_K0 = ratio, trim = Int(trim), mu = μ, nu = ν, lr = lr, amp = amp, k = k, epoch = ep, metric = m, value = Float64(v)))
    function report(ep)
        ls = lockstats(n, u, D.X[:, ev[1:min(end, 200)]])
        for m in keys(ls); emit(ep, String(m), getfield(ls, m)); end
        emit(ep, "acc", accuracy(n, u, D.X[:, ev], D.y[ev]))
        emit(ep, "norm_W1", norm(n.W1)); emit(ep, "norm_W2", norm(n.W2))
    end
    t0 = time(); report(0); emit(0, "steps_per_gradient", steps_per_gradient(est))
    for ep in 1:EPOCHS
        p = shuffle(rng, tr); L = 0.0; c = 0
        for i in 1:BS:length(p) - BS + 1
            b = p[i:i + BS - 1]; g = estimate(n, u, D.X[:, b], target(D.y[b]), est)
            adam!(a, n, g, lr * 0.98^(ep - 1)); c += 1
        end
        (ep in (1, 3) || ep % 5 == 0 || ep == EPOCHS) && report(ep)
        any(isnan, flat(n)) && (emit(ep, "nan", 1); break)
        @printf("ep %d %.0f s acc %.4f\n", ep, time() - t0, rows[findlast(r -> r.metric == "acc", rows)].value); flush(stdout)
    end
    emit(EPOCHS, "seconds", time() - t0)
    val || (mkpath(joinpath(OUT, "ckpt")); serialize(joinpath(OUT, "ckpt", "$tag.jls"), n))
    CSV.write(joinpath(OUT, sub, "$tag.csv"), DataFrame(rows))
    write_provenance(joinpath(OUT, sub, tag); seeds = [seed], config = Dict("args" => join(ARGS, " ")))
    println("DONE $tag")
elseif part == "fid"
    ratio = parse(Float64, ARGS[2]); trim = ARGS[3] == "1"; state = ARGS[4]; seed = parse(Int, ARGS[5])
    la, lk = parse.(Float64, split(ARGS[6], ",")); ca, ck = parse.(Float64, split(ARGS[7], ","))
    ν = opt("nu", 0.0); comp = opt("comp", 0.0) == 1
    mkpath(joinpath(OUT, "fid")); tag = "fid_r$(ratio)_t$(Int(trim))_$(state)_s$(seed)" * (ν == 0 ? "" : "_nu$ν") * (comp ? "_comp" : "")
    u = detune(ratio * K0, seed; trim = trim, ν = ν, comp = comp); u0 = Unit()
    n = state == "init" ? init_net(seed) : deserialize(only(filter(f -> startswith(f, ARGS[8]) && endswith(f, ".jls"), readdir(joinpath(OUT, "ckpt"); join = false))) |> f -> joinpath(OUT, "ckpt", f))
    rows = NamedTuple[]
    for ex in 1:4
        i = D.te[ex]; x = D.X[:, i:i]; T = target(D.y[i:i])
        phys1, phys2 = fd_gradient(n, u, x, T; N0 = 20000, Nw = 2000)
        nom, _ = (ratio == 0 && ν == 0) ? (phys1, phys2) : fd_gradient(n, u0, x, T; N0 = 20000, Nw = 2000)
        ls = lockstats(n, u, x)
        emit(m, a, v) = push!(rows, (item = "LIEP-CL", arm = a, model = "sl", seed = seed, sigma_over_K0 = ratio, trim = Int(trim), nu = ν, comp = Int(comp), state = state, example = ex, metric = m, value = Float64(v)))
        emit("ref_self_cos", "reference", cosine(phys1, phys2)); emit("ref_physical_vs_nominal", "reference", cosine(phys1, nom))
        emit("lock_hidden", "reference", ls.lock_hidden); emit("lock_output", "reference", ls.lock_output)
        for (a, e) in (("lockin", Est(arm = :lockin, amp = la, k = Int(lk), ne = NE_)), ("centred", Est(arm = :centred, amp = ca, k = Int(ck), ne = NE_)))
            gi = flat(estimate(n, u, x, T, e))
            emit("cos_physical", a, cosine(gi, phys1)); emit("cos_nominal", a, cosine(gi, nom)); emit("norm_ratio_nominal", a, norm(gi) / norm(nom))
        end
    end
    CSV.write(joinpath(OUT, "fid", "$tag.csv"), DataFrame(rows))
    write_provenance(joinpath(OUT, "fid", tag); seeds = [seed], config = Dict("args" => join(ARGS, " ")))
    println("DONE $tag")
end
