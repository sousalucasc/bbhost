// host/framegen_clock.h: DLSS Frame Generation's pictures evenly apart.
#include "host/framegen_clock.h"

#include <cstdio>
#include <random>
#include <vector>

namespace {
int failures = 0;
#define CHECK(c)                                                    \
    do {                                                            \
        if (!(c)) {                                                 \
            std::printf("%s:%d: %s\n", __FILE__, __LINE__, #c);     \
            ++failures;                                             \
        }                                                           \
    } while (0)

struct Spread {
    double mean = 0, sd = 0, worst = 0, held = 0;  // ms; held: from a frame's coming to the game's own picture
};
// Frames of `ms`, coming `come` ms off their time (sd), their pictures ready
// 2 ms after, `ready` ms off (sd). `grid`: by the clock; else as each is ready
// and no sooner than 0.49 of a frame after the picture before, as before it.
Spread run(double ms, double come, double ready, bool grid, double hitch = 0.0) {
    std::mt19937 rng(7);
    std::normal_distribution<double> n(0.0, 1.0);
    framegen_clock::Clock c;
    std::vector<double> at;
    double last = 0, held = 0, est = ms * 1e-3, was = 0;
    int k = 0;
    for (int i = 1; i <= 4000; ++i) {
        const double t = 1.0 + (i * ms + std::clamp(n(rng), -3.0, 3.0) * come + (i > 2000 ? hitch : 0.0)) * 1e-3;
        const double r = t + std::max(0.5, 2.0 + std::clamp(n(rng), -3.0, 3.0) * ready) * 1e-3;
        double g, h;
        c.came(t, 1);
        if (grid) {
            g = c.show(std::max(r, last), r > last);
            h = c.half();
        } else {
            if (was > 0) est += (t - was - est) * 0.125;
            h = est * 0.49;
            g = std::max(r, last + h);
            if (g > std::max(r, last) + h) g = std::max(r, last);
        }
        was = t;
        CHECK(g >= r && g >= last);
        if (i > 400) {
            at.push_back(g);
            at.push_back(g + h);
            held += (g + h - t) * 1e3;
            ++k;
        }
        last = g + h;
    }
    Spread s;
    for (std::size_t i = 1; i < at.size(); ++i) s.mean += (at[i] - at[i - 1]) * 1e3;
    s.mean /= static_cast<double>(at.size() - 1);
    for (std::size_t i = 1; i < at.size(); ++i) {
        const double d = (at[i] - at[i - 1]) * 1e3 - s.mean;
        s.sd += d * d;
        s.worst = std::max(s.worst, std::fabs(d));
    }
    s.sd = std::sqrt(s.sd / static_cast<double>(at.size() - 1));
    s.held = held / k;
    return s;
}
// The whole way: frames made every `ms`, `wobble` off (sd) and a longer one
// now and then, handed over while one of four images is free and left out
// else; shown in turn by one thread. How many of them the display got.
double shown_share(double ms, double wobble, bool by_ready) {
    std::mt19937 rng(11);
    std::normal_distribution<double> n(0.0, 1.0);
    framegen_clock::Clock c;
    struct F { double t, ready; std::uint64_t id; };
    std::vector<F> q;  // waiting
    double now = 0, t = 1.0, busy_until = 0;
    std::uint64_t id = 0, last_id = 0, shown = 0;
    const auto drain = [&](double until) {
        while (!q.empty() && std::max(now, q.front().t) <= until) {
            const F f = q.front();
            q.erase(q.begin());
            const double from = std::max(now, f.t);
            c.came(f.t, last_id ? f.id - last_id : 1);
            last_id = f.id;
            const double r = std::max(from, f.ready);
            const double g = c.show(r, by_ready ? f.ready > from : true);
            now = g + c.half() + 0.0002;
            busy_until = now;
            ++shown;
        }
    };
    for (int i = 0; i < 6000; ++i) {
        t += (ms + std::clamp(n(rng), -3.0, 3.0) * wobble + (i % 400 == 399 ? 25.0 : 0.0)) * 1e-3;
        ++id;
        drain(t);
        // Four images: one the presenter's, one shown (its copy read until the next), so two wait.
        if (q.size() < 2) q.push_back({t, t + (2.0 + std::clamp(n(rng), -3.0, 3.0) * 0.3) * 1e-3, id});
    }
    return static_cast<double>(shown) / 6000.0;
}
}  // namespace

int main() {
    for (const double ms : {7.27, 8.33, 10.0}) {
        for (const double wobble : {0.3, 1.0}) {
            const double old = shown_share(ms, wobble, false), now = shown_share(ms, wobble, true);
            std::printf("%5.2f ms frames, %.1f ms wobble: %.1f%% of them shown (%.1f%% with a late grid unseen)\n", ms, wobble, now * 100, old * 100);
            CHECK(now > 0.985);
        }
    }
    for (const double ms : {7.27, 10.0, 16.67}) {
        for (const double wobble : {0.2, 0.5}) {
            const Spread a = run(ms, wobble, wobble, false), b = run(ms, wobble, wobble, true);
            std::printf("%5.2f ms frames, %.1f ms wobble: as ready sd %.3f worst %.2f held %.2f | on the clock sd %.3f worst %.2f held %.2f ms\n", ms,
                        wobble, a.sd, a.worst, a.held, b.sd, b.worst, b.held);
            CHECK(b.sd < a.sd * 0.5);
            CHECK(b.held < a.held + ms * 0.2);
            CHECK(std::fabs(b.mean - ms * 0.5) < 0.01);
        }
    }
    // A stall of 40 ms: even again after, and no later than before it.
    const Spread h = run(7.27, 0.2, 0.2, true, 40.0), e = run(7.27, 0.2, 0.2, true);
    CHECK(h.held < e.held + 0.3);
    // A new rate is taken up within some frames.
    framegen_clock::Clock c;
    double t = 1.0;
    for (int i = 0; i < 200; ++i) c.came(t += 0.00727, 1);
    for (int i = 0; i < 30; ++i) c.came(t += 0.0125, 1);
    CHECK(std::fabs(c.frame() - 0.0125) < 0.0004);
    std::printf(failures ? "framegen_clock_test: %d failed\n" : "framegen_clock_test: ok\n", failures);
    return failures != 0;
}
