# LIEP-CL: Stuart–Landau network on Digits (64-50-10), lock-in and centred EP, local CPU simulator (README: the library
# has no limit-cycle unit, SL1 is todo). In the frame rotating at the input sources' frequency, each free unit obeys
#   ż = (μ + iδω)z − |z|²z − iν(|z|² − 1)z + g,   g = Σ W z_neighbour + b + (nudge)
# which is gradient flow on an energy when δω = ν = 0. Heun (RK2) integration, as Rageau & Grollier.
using LinearAlgebra, Random, Statistics, DelimitedFiles

const DT = 0.05
const NH = 50; const NO = 10
Base.@kwdef struct Unit
    μ::Float64 = 1.0
    ν::Float64 = 0.0
    comp::Bool = false                               # stage 5: coupling and nudge × (1 + iν), so ν = 0's fixed points stay fixed points
    δh::Vector{Float64} = zeros(NH)      # hidden detuning, net of any trim
    δo::Vector{Float64} = zeros(NO)      # output detuning, net of any trim
end
mutable struct Net
    W1::Matrix{Float64}                  # input → hidden (unidirectional, clamped sources), NH × 64
    W2::Matrix{Float64}                  # hidden ↔ output (symmetric), NO × NH
    bh::Vector{ComplexF64}
    bo::Vector{ComplexF64}
end
copynet(n::Net) = Net(copy(n.W1), copy(n.W2), copy(n.bh), copy(n.bo))

"Weights U(±1/√N_presynaptic), biases zero: Rageau & Grollier A.4."
function init_net(seed)
    r = Xoshiro(seed)
    Net((2 .* rand(r, NH, 64) .- 1) ./ sqrt(64), (2 .* rand(r, NO, NH) .- 1) ./ sqrt(NH), zeros(ComplexF64, NH), zeros(ComplexF64, NO))
end

"Digits (sklearn's copy of UCI optdigits): pixels → source phases in ±π/2; a fixed 80/20 split, 20 % of train as validation."
function digits()
    A = readdlm(joinpath(@__DIR__, "data", "digits.txt"), ',', Float64)
    X = cis.((A[:, 1:64]' ./ 16 .- 0.5) .* π); y = Int.(A[:, 65]) .+ 1
    p = randperm(Xoshiro(20261104), length(y)); nte = 360; nva = 287
    te = p[1:nte]; va = p[nte + 1:nte + nva]; tr = p[nte + nva + 1:end]
    return (X = X, y = y, te = te, va = va, tr = tr)
end
# target source phases: f(c) = (π/2)c + π/2 of the one-hot label (Rageau & Grollier), so τ = −1 for the class, i otherwise
target(y) = (T = fill(1.0im + 0.0, NO, length(y)); for (b, c) in enumerate(y); T[c, b] = -1.0 + 0im; end; T)

# state and scratch for one batch
struct Sim
    n::Net; u::Unit; d1::Matrix{ComplexF64}          # d1: W1·input + bh, constant during a presentation
    Bo::Vector{ComplexF64}
end
Sim(n::Net, u::Unit, x) = Sim(n, u, n.W1 * x .+ n.bh, n.bo)

@inline _react(z, μ, δ, ν) = (a = abs2(z); complex(μ - a, δ - ν * (a - 1.0)) * z)
"dz/dt into Dh, Do, for nudge force `f` (a scalar amplitude × target matrix, or nothing)."
function force!(Dh, Do, s::Sim, h, o, T, amp)
    n = s.n; u = s.u
    mul!(Do, n.W2, h)                                # hidden → output
    mul!(Dh, transpose(n.W2), o)                     # output → hidden
    c = u.comp ? complex(1.0, u.ν) : complex(1.0, 0.0)
    @inbounds for b in axes(h, 2)
        for j in axes(h, 1)
            Dh[j, b] = c * (Dh[j, b] + s.d1[j, b]) + _react(h[j, b], u.μ, u.δh[j], u.ν)
        end
        for j in axes(o, 1)
            Do[j, b] = c * (Do[j, b] + s.Bo[j] + amp * (T[j, b] - o[j, b])) + _react(o[j, b], u.μ, u.δo[j], u.ν)
        end
    end
end
struct Buf{A}
    Dh::A; Do::A; Dh2::A; Do2::A; hx::A; ox::A
end
Buf(h, o) = Buf(similar(h), similar(o), similar(h), similar(o), similar(h), similar(o))
"One Heun step with the nudge amplitude at the step's start and end (a0, a1)."
function step!(h, o, s::Sim, T, a0, a1, B::Buf)
    force!(B.Dh, B.Do, s, h, o, T, a0)
    @. B.hx = h + DT * B.Dh; @. B.ox = o + DT * B.Do
    force!(B.Dh2, B.Do2, s, B.hx, B.ox, T, a1)
    @. h += 0.5 * DT * (B.Dh + B.Dh2); @. o += 0.5 * DT * (B.Do + B.Do2)
end
init_state(u::Unit, nb) = (r = sqrt(max(u.μ, 0.0)) * 0.1 + 0.1; (fill(complex(r, 0.0), NH, nb), fill(complex(r, 0.0), NO, nb)))

Base.@kwdef struct Est
    arm::Symbol = :lockin
    amp::Float64 = 0.1      # ε or β
    k::Int = 5              # lock-in: cycles in ne (first is warm-up). centred: window = 1/k of each phase
    nf::Int = 800           # free steps
    ne::Int = 3200          # estimator steps after the free phase, whichever the estimator
end
steps_per_gradient(e::Est) = e.nf + e.ne

mutable struct Acc
    z1::Matrix{ComplexF64}; H2::Matrix{Float64}; bo::Matrix{ComplexF64}
end
Acc(nb) = Acc(zeros(ComplexF64, NH, nb), zeros(NO, NH), zeros(ComplexF64, NO, nb))
# Input sources are static, so the input-side Hebbian is formed once from the time-weighted hidden state.
function add!(a::Acc, h, o, w)
    a.z1 .+= w .* h; a.bo .+= w .* o
    a.H2 .+= w .* real.(o * adjoint(h))
end
"(-1/scale) × weighted Hebbians → gradient of the mean cost, in the Net's shape."
function grad_of(a::Acc, x, scale)
    nb = size(x, 2); s = -scale / nb
    Net(s .* real.(a.z1 * adjoint(x)), s .* a.H2, s .* vec(sum(a.z1; dims = 2)), s .* vec(sum(a.bo; dims = 2)))
end

"Gradient estimate for a batch, from a fixed initial state. x: 64 × nb source phasors; T: NO × nb target sources."
function estimate(n::Net, u::Unit, x, T, e::Est)
    s = Sim(n, u, x); nb = size(x, 2); h, o = init_state(u, nb); B = Buf(h, o)
    NF = e.nf; NE = e.ne
    for _ in 1:NF; step!(h, o, s, T, 0.0, 0.0, B); end
    a = Acc(nb)
    if e.arm === :lockin
        per = NE ÷ e.k; ωp = 2π / (per * DT)
        for t in 1:NE
            c0 = cos(ωp * (t - 1) * DT); c1 = cos(ωp * t * DT)
            step!(h, o, s, T, e.amp * c0, e.amp * c1, B)
            t > per && add!(a, h, o, c1)     # first cycle is warm-up; the rest are whole cycles, so Σcos = 0
        end
        return grad_of(a, x, 2 / (e.amp * (NE - per)))
    elseif e.arm === :centred
        Nn = NE ÷ 2; w0 = Nn - Nn ÷ e.k
        for sg in (1.0, -1.0)
            hn = copy(h); on = copy(o)
            for t in 1:Nn
                step!(hn, on, s, T, sg * e.amp, sg * e.amp, B)
                t > w0 && add!(a, hn, on, sg)
            end
        end
        return grad_of(a, x, 1 / (2e.amp * (Nn ÷ e.k)))
    end
    error("arm $(e.arm)")
end

"Free run: outputs time-averaged over the last `Nav` of `Nt` steps. (The cost is ½Σ_o|z − τ|²; its nudge force is β(τ − z).)"
function free_scores(n::Net, u::Unit, x; Nt = 1600, Nav = 800)
    s = Sim(n, u, x); nb = size(x, 2); h, o = init_state(u, nb); B = Buf(h, o); T0 = zeros(ComplexF64, NO, nb)
    av = zeros(ComplexF64, NO, nb)
    for t in 1:Nt
        step!(h, o, s, T0, 0.0, 0.0, B)
        t > Nt - Nav && (av .+= o)
    end
    av ./= Nav
    return av
end
# Reading a class: closeness to −1 (the class target) against i (the non-class target).
class_scores(av) = @. -real(av) - imag(av)
predict(n, u, x) = [argmax(view(class_scores(a), :)) for a in eachcol(free_scores(n, u, x))]
function accuracy(n, u, X, y; bs = 200)
    c = 0
    for i in 1:bs:length(y)
        r = i:min(i + bs - 1, length(y)); c += sum(predict(n, u, X[:, r]) .== y[r])
    end
    c / length(y)
end
cost_of(o, T) = 0.5 * sum(abs2, o .- T) / size(o, 2)      # instantaneous; time-average it

"""Per-example lock fraction of hidden and output units: mean frequency over `Nw` steps, against half a turn over the
window, plus each unit's drive |g| (K) and the fraction meeting Adler's single-unit condition |δω| < |g|/r."""
function lockstats(n::Net, u::Unit, x; Nt = 2800, Nw = 2000)
    s = Sim(n, u, x); nb = size(x, 2); h, o = init_state(u, nb); B = Buf(h, o); T0 = zeros(ComplexF64, NO, nb)
    θh = zeros(size(h)); θo = zeros(size(o)); ph = copy(h); po = copy(o); gh = zeros(size(h)); go = zeros(size(o))
    for t in 1:Nt
        step!(h, o, s, T0, 0.0, 0.0, B)
        if t > Nt - Nw
            θh .+= angle.(h .* conj.(ph)); θo .+= angle.(o .* conj.(po))
            gh .+= abs.(s.d1 .+ transpose(n.W2) * o); go .+= abs.(n.W2 * h .+ s.Bo)
        end
        ph .= h; po .= o
    end
    tol = π / (Nw * DT)                               # half a turn over the window
    fh = abs.(θh ./ (Nw * DT)); fo = abs.(θo ./ (Nw * DT)); gh ./= Nw; go ./= Nw
    rh = abs.(h); ro = abs.(o)
    (lock_hidden = mean(fh .< tol), lock_output = mean(fo .< tol), K_hidden = median(gh), K_output = median(go),
     adler_hidden = mean(abs.(u.δh) .< gh ./ max.(rh, 1e-9)), adler_output = mean(abs.(u.δo) .< go ./ max.(ro, 1e-9)),
     amp_hidden = median(rh), amp_output = median(ro))
end

# ------------------------------------------------------------------ gradient reference by finite differences
"Time-averaged free cost of one example, over two consecutive windows (their FD gradients bound the reference's noise)."
function two_window_cost(n::Net, u::Unit, x, T; N0 = 2000, Nw = 2000)
    s = Sim(n, u, x); h, o = init_state(u, 1); B = Buf(h, o); T0 = zeros(ComplexF64, NO, 1)
    a = 0.0; b = 0.0
    for t in 1:N0 + 2Nw
        step!(h, o, s, T0, 0.0, 0.0, B)
        t > N0 + Nw ? (b += cost_of(o, T)) : t > N0 && (a += cost_of(o, T))
    end
    a / Nw, b / Nw
end
"Central differences on every weight and bias (threaded): returns two flat gradients, one per averaging window."
function fd_gradient(n::Net, u::Unit, x, T; δ = 1e-3, N0 = 2000, Nw = 2000)
    p0 = flat(n); g1 = zeros(length(p0)); g2 = zeros(length(p0))
    Threads.@threads for i in eachindex(p0)
        p = copy(p0)
        p[i] = p0[i] + δ; a1, a2 = two_window_cost(unflat(p), u, x, T; N0 = N0, Nw = Nw)
        p[i] = p0[i] - δ; b1, b2 = two_window_cost(unflat(p), u, x, T; N0 = N0, Nw = Nw)
        g1[i] = (a1 - b1) / 2δ; g2[i] = (a2 - b2) / 2δ
    end
    g1, g2
end
flat(n::Net) = vcat(vec(n.W1), vec(n.W2), real.(n.bh), imag.(n.bh), real.(n.bo), imag.(n.bo))
function unflat(p)
    a = 64NH; b = a + NO * NH
    Net(reshape(p[1:a], NH, 64), reshape(p[a + 1:b], NO, NH), complex.(p[b + 1:b + NH], p[b + NH + 1:b + 2NH]),
        complex.(p[b + 2NH + 1:b + 2NH + NO], p[b + 2NH + NO + 1:b + 2NH + 2NO]))
end
cosine(a, b) = dot(a, b) / (norm(a) * norm(b) + 1e-300)

# ------------------------------------------------------------------ devices
"Gaussian detunings σ per unit from the device seed; with trim, an independent residual of σ/20 (Graber: 6.7 % → 0.33 %)."
function detune(σ, seed; trim = false, μ = 1.0, ν = 0.0, comp = false)
    r = Xoshiro(910_000 + seed); s = trim ? σ / 20 : σ
    trim && (randn(r, NH + NO))                       # same stream position for reproducibility of the residual draw
    Unit(μ = μ, ν = ν, comp = comp, δh = s .* randn(r, NH), δo = s .* randn(r, NO))
end

# ------------------------------------------------------------------ Adam on the Net, rate decayed ×0.98 per epoch (R&G A.10.6)
mutable struct Adam
    m::Vector{Float64}; v::Vector{Float64}; t::Int
end
Adam(n::Net) = (k = length(flat(n)); Adam(zeros(k), zeros(k), 0))
function adam!(a::Adam, n::Net, g::Net, lr)
    a.t += 1; p = flat(n); G = flat(g)
    @. a.m = 0.9 * a.m + 0.1 * G; @. a.v = 0.999 * a.v + 0.001 * G^2
    c1 = 1 - 0.9^a.t; c2 = 1 - 0.999^a.t
    @. p -= lr * (a.m / c1) / (sqrt(a.v / c2) + 1e-8)
    q = unflat(p); n.W1 = q.W1; n.W2 = q.W2; n.bh = q.bh; n.bo = q.bo
end
