module VicsekNeuralSurrogate

using Random
using Statistics

export train_surrogate, predict, make_examples, cross_validate

struct Surrogate
    w1::Matrix{Float64}
    b1::Vector{Float64}
    w2::Matrix{Float64}
    b2::Vector{Float64}
    xmean::Vector{Float64}
    xscale::Vector{Float64}
end

function make_examples(path; train_seeds=0:7, test_seeds=8:9)
    blocks = Dict{Tuple{Int,Float64,Int},Vector{Tuple{Int,Float64}}}()
    for line in readlines(path)[2:end]
        f = split(line, ',')
        n, noise, seed, start = parse(Int, f[1]), parse(Float64, f[3]),
            parse(Int, f[4]), parse(Int, f[5])
        phi = parse(Float64, f[7])
        push!(get!(blocks, (n, noise, seed), Tuple{Int,Float64}[]), (start, phi))
    end
    features = [Matrix{Float64}(undef, 4, 0) for _ in 1:2]
    targets = [Vector{Float64}() for _ in 1:2]
    seed_sets = (Set(train_seeds), Set(test_seeds))
    for ((n, noise, seed), series) in blocks
        partition = findfirst(s -> seed in s, seed_sets)
        partition === nothing && continue
        sort!(series; by=first)
        for i in 1:(length(series) - 1)
            step, phi = series[i]
            next_step, next_phi = series[i + 1]
            next_step == step + 100 || error("expected contiguous 100-step blocks")
            x = [phi, noise, log(n / 300) / log(4), step / 3200]
            features[partition] = hcat(features[partition], x)
            push!(targets[partition], next_phi)
        end
    end
    all(values -> !isempty(values), targets) ||
        error("train and test partitions must both contain examples")
    return features[1], targets[1], features[2], targets[2]
end

function train_surrogate(x::Matrix{Float64}, y::Vector{Float64};
                         hidden=12, epochs=120, learning_rate=0.01, seed=41)
    size(x, 2) == length(y) || throw(ArgumentError("feature/target count mismatch"))
    size(x, 2) > 0 || throw(ArgumentError("training data is empty"))
    rng = MersenneTwister(seed)
    xmean = vec(mean(x; dims=2))
    xscale = vec(std(x; dims=2))
    xscale .= ifelse.(xscale .> 1e-12, xscale, 1.0)
    z = (x .- xmean) ./ xscale
    w1 = randn(rng, hidden, size(x, 1)) .* sqrt(2 / (hidden + size(x, 1)))
    b1 = zeros(hidden)
    w2 = randn(rng, 1, hidden) .* sqrt(2 / (hidden + 1))
    b2 = zeros(1)
    mw1, vw1, mb1, vb1 = zeros(size(w1)), zeros(size(w1)), zeros(size(b1)), zeros(size(b1))
    mw2, vw2, mb2, vb2 = zeros(size(w2)), zeros(size(w2)), zeros(size(b2)), zeros(size(b2))
    m = size(x, 2)
    yy = reshape(y, 1, :)
    for t in 1:epochs
        h = tanh.(w1 * z .+ b1)
        residual = w2 * h .+ b2 .- yy
        d2 = (2 / m) .* residual
        gw2, gb2 = d2 * h', vec(sum(d2; dims=2))
        d1 = (w2' * d2) .* (1 .- h .^ 2)
        gw1, gb1 = d1 * z', vec(sum(d1; dims=2))
        for (param, grad, mom, var) in ((w1,gw1,mw1,vw1),(b1,gb1,mb1,vb1),
                                        (w2,gw2,mw2,vw2),(b2,gb2,mb2,vb2))
            mom .= 0.9 .* mom .+ 0.1 .* grad
            var .= 0.999 .* var .+ 0.001 .* grad .^ 2
            param .-= learning_rate .* (mom ./ (1 - 0.9^t)) ./
                      (sqrt.(var ./ (1 - 0.999^t)) .+ 1e-8)
        end
    end
    return Surrogate(w1, b1, w2, b2, xmean, xscale)
end

function predict(model::Surrogate, x::Matrix{Float64})
    z = (x .- model.xmean) ./ model.xscale
    return vec(model.w2 * tanh.(model.w1 * z .+ model.b1) .+ model.b2)
end

function cross_validate(path; folds=5, epochs=120)
    folds >= 2 || throw(ArgumentError("folds must be at least 2"))
    results = NamedTuple[]
    for fold in 0:(folds - 1)
        test_seeds = filter(seed -> mod(seed, folds) == fold, 0:9)
        train_seeds = filter(seed -> !(seed in test_seeds), 0:9)
        train_x, train_y, test_x, test_y =
            make_examples(path; train_seeds, test_seeds)
        model = train_surrogate(train_x, train_y; epochs, seed=41 + fold)
        neural = predict(model, test_x)
        persistence = vec(test_x[1, :])
        push!(results, (
            fold=fold + 1,
            train_examples=length(train_y),
            test_examples=length(test_y),
            neural_mae=mean(abs.(neural .- test_y)),
            baseline_mae=mean(abs.(persistence .- test_y)),
            neural_rmse=sqrt(mean((neural .- test_y) .^ 2)),
            baseline_rmse=sqrt(mean((persistence .- test_y) .^ 2)),
        ))
    end
    return results
end

end

using .VicsekNeuralSurrogate
using Statistics

function main()
    input = length(ARGS) >= 1 ? ARGS[1] :
        joinpath(@__DIR__, "..", "results", "vicsek-sweep", "noise17-19-seeds10-3200.csv")
    results = cross_validate(input)
    for r in results
        println("fold=$(r.fold) train=$(r.train_examples) test=$(r.test_examples) neural_MAE=$(round(r.neural_mae,digits=5)) baseline_MAE=$(round(r.baseline_mae,digits=5)) neural_RMSE=$(round(r.neural_rmse,digits=5)) baseline_RMSE=$(round(r.baseline_rmse,digits=5))")
    end
    neural_mae = mean(r.neural_mae for r in results)
    baseline_mae = mean(r.baseline_mae for r in results)
    neural_rmse = mean(r.neural_rmse for r in results)
    baseline_rmse = mean(r.baseline_rmse for r in results)
    println("folds=$(length(results)) neural_MAE=$neural_mae baseline_MAE=$baseline_mae neural_RMSE=$neural_rmse baseline_RMSE=$baseline_rmse")
    println("MAE_improvement=$(1 - neural_mae / baseline_mae)")
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
