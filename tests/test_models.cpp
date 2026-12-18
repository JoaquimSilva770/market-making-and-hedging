#include "../models.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

using models::delta_hedged_pnl;
using models::fair_quotes;
using models::hedge_steps;

void require(bool ok, const std::string& message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

void close(double actual, double expected) {
    const double tolerance = std::max(1e-8, 1e-10 * std::abs(expected));
    require(std::abs(actual - expected) <= tolerance,
            "Expected " + std::to_string(expected) + ", got " + std::to_string(actual));
}

template <typename F>
void rejects(F run) {
    try {
        run();
    } catch (const std::domain_error&) {
        return;
    }
    throw std::runtime_error("Expected a domain error");
}

void check_quotes(bool print_cases) {
    struct QuoteCase { double p, a, bid, ask; };
    const QuoteCase cases[] = {
        {0.5, 0, 50, 50}, {0.5, 0.2, 40, 60}, {0.5, 0.4, 30, 70}, {0.5, 0.8, 10, 90},
        {0.6, 0.2, 50, 900.0 / 13}, {0.4, 0.2, 400.0 / 13, 50},
        {0.25, 0.5, 10, 50}, {0.75, 0.5, 50, 90}, {0.6, 0, 60, 60}, {0.3, 0, 30, 30},
        {0.6, 1, 0, 100}, {0, 0.2, 0, 0}, {1, 0.2, 100, 100}
    };
    for (const auto& c : cases) {
        const auto [bid, ask] = fair_quotes(c.p, c.a);
        close(bid, c.bid);
        close(ask, c.ask);
        const auto mirror = fair_quotes(1 - c.p, c.a);
        close(bid, 100 - mirror.second);
        close(ask, 100 - mirror.first);
        const double buy = c.a * c.p + 0.5 * (1 - c.a);
        close(bid * (1 - buy) + ask * buy, 100 * c.p);
        if (print_cases) {
            std::cout << "quote " << c.p << ' ' << c.a << ' ' << bid << ' ' << ask << '\n';
        }
    }
    require(fair_quotes(1, 0.3) == std::make_pair(100., 100.), "Spread on certain payoff");
    rejects([] { fair_quotes(0, 1); });
    rejects([] { fair_quotes(1, 1); });
    for (double bad : {-0.01, 1.01, std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity()}) {
        rejects([=] { fair_quotes(bad, 0.5); });
        rejects([=] { fair_quotes(0.5, bad); });
    }
}

void check_hedge(bool print_cases) {
    const std::vector<double> trip{96.20, 96.70, 96.20};
    const auto steps = hedge_steps(trip, 30, 0.4, 0.2, 2500);
    require(steps.size() == 2, "Expected two price intervals");
    close(steps[0].futures_held, 12);
    close(steps[0].short_calls_pnl, -16875);
    close(steps[0].futures_pnl, 15000);
    close(steps[0].delta_after, 0.50);
    close(steps[1].futures_held, 15);
    close(steps[1].short_calls_pnl, 16875);
    close(steps[1].futures_pnl, -18750);
    close(steps[1].delta_after, 0.40);
    close(hedge_steps(trip, 30, 0.7, 0.2, 2500).front().futures_held, 21);

    struct HedgeCase {
        std::vector<double> path;
        int n;
        double delta, gamma, multiplier, expected;
    };
    const HedgeCase cases[] = {
        {{96.2, 96.7}, 30, 0.4, 0.2, 2500, -1875},
        {{96.2, 95.7}, 30, 0.4, 0.2, 2500, -1875},
        {{96.2, 96.45, 96.7}, 30, 0.4, 0.2, 2500, -937.5},
        {trip, 30, 0.4, 0.2, 2500, -3750},
        {{96.2, 96.7, 96.2, 96.7, 96.2}, 30, 0.4, 0.2, 2500, -7500},
        {{96.2}, 30, 0.4, 0.2, 2500, 0},
        {{96.2, 96.2}, 30, 0.4, 0.2, 2500, 0},
        {trip, 30, 0.4, 0, 2500, 0},
        {trip, 3, 0.4, 0.2, 2500, -375},
        {trip, 30, 0.7, 0.2, 2500, -3750},
        {{100, 101, 99, 100}, 10, 0.4, 0.1, 1, -3}
    };
    for (const auto& c : cases) {
        const auto pnl = delta_hedged_pnl(c.path, c.n, c.delta, c.gamma, c.multiplier);
        close(pnl, c.expected);
        double squares = 0;
        for (std::size_t i = 1; i < c.path.size(); ++i) {
            squares += std::pow(c.path[i] - c.path[i - 1], 2);
        }
        close(pnl, -0.5 * c.n * c.multiplier * c.gamma * squares);
        if (print_cases) {
            std::cout << "hedge " << c.n << ' ' << c.delta << ' ' << c.gamma << ' '
                      << c.multiplier << ' ' << pnl;
            for (double price : c.path) {
                std::cout << ' ' << price;
            }
            std::cout << '\n';
        }
    }

    rejects([] { hedge_steps({}, 1, 0.4, 0.2, 1); });
    rejects([] { hedge_steps({100}, 0, 0.4, 0.2, 1); });
    rejects([] { hedge_steps({100}, 1, 1.1, 0.2, 1); });
    rejects([] { hedge_steps({100}, 1, 0.4, -0.1, 1); });
    rejects([] { hedge_steps({100}, 1, 0.4, 0.2, 0); });
    for (double bad : {std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity()}) {
        rejects([=] { hedge_steps({100, bad}, 1, 0.4, 0.2, 1); });
        rejects([=] { hedge_steps({100}, 1, bad, 0.2, 1); });
        rejects([=] { hedge_steps({100}, 1, 0.4, bad, 1); });
        rejects([=] { hedge_steps({100}, 1, 0.4, 0.2, bad); });
    }
}

int main(int argc, char* argv[]) {
    try {
        // Python reads these cases back at double precision.
        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
        const bool print_cases = argc == 2 && std::string(argv[1]) == "--cases";
        check_quotes(print_cases);
        check_hedge(print_cases);
        if (!print_cases) {
            std::cout << "Quote and hedge checks passed.\n";
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
