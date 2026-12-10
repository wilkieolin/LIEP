# LIEP-GF/RDR trained state: the paper's network (seed 1) trained 2 epochs by centred EP (library StaticEP, β 0.1,
# T_free 200, T_nudge 100, the paper's static settings), Adam 1e-3, batch 256, full FashionMNIST train set.
# Usage (repo root): julia --project=. -t 1 experiments/gf/train_ref.jl
# Writes ../common/trained/paper_centred_e2_s1.jls (weights, DVC-tracked) and results/train_ref.csv.
include(joinpath(@__DIR__, "..", "common", "liep_lib.jl"))
include(joinpath(@__DIR__, "..", "common", "provenance.jl"))
using CSV, DataFrames, Optimisers, Printf, Serialization
BLAS.set_num_threads(8)
const OUT = joinpath(@__DIR__, "results"); mkpath(OUT)
const DST = joinpath(@__DIR__, "..", "common", "trained"); mkpath(DST)
Xtr, ytr = fmnist(:train); Xte, yte = fmnist(:test, 2000)
chain, ps, st = paper_net(1); codes = paper_codes(1)
est = StaticEP(β = 0.1f0, T_free = 200, T_nudge = 100, dt = 0.5f0, centered = true)
function accuracy(ps)
    logits = ep_predict(chain, ps, st, Xte, codes; T = 200, dt = 0.5f0, K_mode = :zero)
    mean([argmax(view(logits, :, b))[1] for b in 1:size(logits, 2)] .== yte)
end
rows = NamedTuple[]
push!(rows, (item = "LIEP-GF", arm = "centred", model = "train_ref", seed = 1, metric = "test_acc_2k_epoch0", value = accuracy(ps)))
opt = Optimisers.setup(Optimisers.Adam(1f-3), ps); rng = Xoshiro(1)
for ep in 1:2
    perm = randperm(rng, length(ytr)); t = time()
    for k in 1:(length(ytr) ÷ 256)
        idx = perm[(k - 1) * 256 .+ (1:256)]
        g = first(ep_gradient(est, chain, ps, st, Xtr[:, idx], CodebookCost(codes, ytr[idx])))
        global opt, ps = Optimisers.update(opt, ps, g)
    end
    a = accuracy(ps)
    push!(rows, (item = "LIEP-GF", arm = "centred", model = "train_ref", seed = 1, metric = "test_acc_2k_epoch$ep", value = a))
    @printf("epoch %d  test acc (2k) %.4f  (%.0f s)\n", ep, a, time() - t); flush(stdout)
end
serialize(joinpath(DST, "paper_centred_e2_s1.jls"), ps)
CSV.write(joinpath(OUT, "train_ref.csv"), DataFrame(rows))
write_provenance(joinpath(OUT, "train_ref"); seeds = [1], config = Dict("beta" => 0.1, "lr" => 1e-3, "batch" => 256, "epochs" => 2))
