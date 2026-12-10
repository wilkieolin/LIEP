# LIEP-RDRIFT: REGEN's weight damage (regen/recovery.jl `damage`, copied verbatim, same per-draw seeding), for nt/train_nt.jl.
# A cell is "<kind>_<level>" (gaussian_4.7, stuck_zero_0.9, stuck_sat_0.3, none_0); the draw is the run's seed, so draws 1-3
# are Fig 7's draws 1-3. Gradients of stuck devices are zeroed (`mask_grad`); no weight decay (README 'Departures').
using Random, Statistics

"Damage (legacy functions, Gaussian made relative): returns damaged weights and the stuck-device mask (or nothing)."
function damage(ps, kind, level, rng)
    M = Dict{Symbol, Any}(); W = Dict{Symbol, Any}()
    for k in keys(ps)
        w = ps[k].weight
        if kind == "none"                                    # the undamaged control: the same fine-tune from the clean network
            W[k] = w
        elseif kind == "gaussian"                                # σ = level × this layer's weight RMS
            W[k] = w .+ (level * sqrt(mean(abs2, w))) .* randn(rng, Float32, size(w))
        elseif kind == "lognormal"
            W[k] = w .* exp.(level .* randn(rng, Float32, size(w)))
        else
            keep = Float32.(rand(rng, Float32, size(w)) .>= level); M[k] = keep
            stuck = kind == "stuck_zero" ? zero(w) : rand(rng, [1f0, -1f0], size(w)) .* maximum(abs, w)
            W[k] = w .* keep .+ (1f0 .- keep) .* stuck
        end
    end
    NamedTuple(k => merge(ps[k], (weight = W[k],)) for k in keys(ps)), (isempty(M) ? nothing : NamedTuple(M))
end
"Split '<kind>_<level>' (the kind may contain '_') and damage with REGEN's seed for this draw."
function damage_cell(ps, cell::AbstractString, draw::Int)
    i = findlast('_', cell); kind = cell[1:i - 1]; level = parse(Float32, cell[i + 1:end])
    damage(ps, kind, level, Xoshiro(10_000 * draw + round(Int, 1000level)))
end
mask_grad(g, M) = NamedTuple(k => (haskey(M, k) && g[k].weight !== nothing ? merge(g[k], (weight = g[k].weight .* M[k],)) : g[k]) for k in keys(g))
"Largest move of a stuck device from its damaged value."
function stuck_drift(ps, cell, draw, M)
    d0, _ = damage_cell(deserialize(ENV["NT_INIT"]), cell, draw)
    maximum(maximum(abs.((Array(ps[k].weight) .- d0[k].weight) .* (1f0 .- M[k]))) for k in keys(M))
end
