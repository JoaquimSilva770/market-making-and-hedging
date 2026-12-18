#ifndef MARKET_MODELS_HPP
#define MARKET_MODELS_HPP

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace models {

// Dealer bid and ask, in that order.
inline std::pair<double, double> fair_quotes(double p_high, double informed_share) {
    if (!(p_high >= 0 && p_high <= 1 && informed_share >= 0 && informed_share <= 1)) {
        throw std::domain_error("Both probabilities must be in [0, 1]");
    }

    const double noise = (1 - informed_share) / 2;
    const double high_buy = p_high * (informed_share + noise);
    const double low_buy = (1 - p_high) * noise;
    const double high_sell = p_high * noise;
    const double low_sell = (1 - p_high) * (informed_share + noise);

    const double buy = high_buy + low_buy;
    const double sell = high_sell + low_sell;
    if (buy == 0 || sell == 0) {
        throw std::domain_error("A two-sided quote requires both order directions to be possible");
    }
    return {100 * (high_sell / sell), 100 * (high_buy / buy)};
}

struct HedgeStep {
    double start;
    double end;
    double delta_before;
    double futures_held;
    double short_calls_pnl;
    double futures_pnl;
    double delta_after;

    double net() const { return short_calls_pnl + futures_pnl; }
};

inline std::vector<HedgeStep> hedge_steps(const std::vector<double>& prices, int n_short_calls,
                                        double initial_delta, double gamma, double point_value) {
    if (prices.empty()) {
        throw std::domain_error("Supply at least one price");
    }
    for (double price : prices) {
        if (!std::isfinite(price)) {
            throw std::domain_error("Prices must be finite");
        }
    }
    if (n_short_calls <= 0) {
        throw std::domain_error("The number of short calls must be a positive integer");
    }
    if (!(initial_delta >= 0 && initial_delta <= 1)) {
        throw std::domain_error("Initial call delta must be in [0, 1]");
    }
    if (!std::isfinite(gamma) || gamma < 0 || !std::isfinite(point_value) || point_value <= 0) {
        throw std::domain_error("Use finite, non-negative gamma and a finite, positive point value");
    }

    std::vector<HedgeStep> steps;
    steps.reserve(prices.size() - 1);
    double delta = initial_delta;
    for (std::size_t i = 1; i < prices.size(); ++i) {
        const double futures_held = n_short_calls * delta;
        const double move = prices[i] - prices[i - 1];
        const double call_change = delta * move + 0.5 * gamma * move * move;
        const double short_calls_pnl = -n_short_calls * point_value * call_change;
        const double futures_pnl = futures_held * point_value * move;
        const double next_delta = delta + gamma * move;
        steps.push_back({prices[i - 1], prices[i], delta, futures_held,
                         short_calls_pnl, futures_pnl, next_delta});
        delta = next_delta;
    }
    return steps;
}

inline double delta_hedged_pnl(const std::vector<double>& prices, int n_short_calls,
                               double initial_delta, double gamma, double point_value) {
    double pnl = 0;
    for (const auto& step : hedge_steps(prices, n_short_calls, initial_delta, gamma, point_value)) {
        pnl += step.net();
    }
    return pnl;
}

}  // namespace models

#endif
