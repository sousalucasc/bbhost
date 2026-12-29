#pragma once

// When DLSS Frame Generation's pictures go to the display
// (host/framegen_dlss.cpp): a clock of even half frames.
//
// A display with variable refresh shows each picture as it comes, and its
// brightness goes a little with how long it holds one: pictures 3 and 4 ms
// apart in turn show as a faint flicker. A generated picture is ready when the
// card gets to it, some tenths of a millisecond to more than one off the last
// one's time, so shown as it is ready the spacing wavers by as much. Here the
// pictures keep to a grid that follows the game's frames slowly: a small wait
// (kCushion of a frame) takes up what the ready times waver by, and only a
// picture later than that moves the grid at once.
//
// Seconds on any steady clock; no lock, nothing of Vulkan's:
// tests/framegen_clock_test.cpp.

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace framegen_clock {

constexpr double kCushion = 0.15;  // of a frame, between a picture ready and its time
constexpr double kPull = 0.04;     // of the grid's distance from where it should be, taken back a frame
constexpr double kCatchUp = 0.2;   // ... where the pictures run more than a quarter of a frame late
constexpr double kLongest = 0.1;   // a longer frame is a stall: the clock starts again

class Clock {
public:
    // A frame of the game came at `t`, `made` of its frames after the last one.
    void came(double t, std::uint64_t made) {
        const double d = (t - last_) / static_cast<double>(std::max<std::uint64_t>(made, 1));
        const bool first = last_ == 0.0;
        last_ = t;
        if (first) return;
        if (!(d > 0.0) || d > kLongest) {
            restart();
            return;
        }
        // Quickly over the first frames and at a new rate (eight in a row a
        // tenth or more off, on one side), slowly once it stands.
        const int side = d > frame_ * 1.1 ? 1 : d < frame_ * 0.9 ? -1 : 0;
        off_ = side && side == side_ ? off_ + 1 : side ? 1 : 0;
        side_ = side;
        if (off_ >= 8) n_ = 0, off_ = 0;
        // (One long or short frame alone is a hitch, not the game's rate.)
        if (n_ >= 8 && std::fabs(d - frame_) > frame_ * 0.5) return;
        n_ = std::min(n_ + 1, 32);
        frame_ += (d - frame_) / n_;
    }
    // The last frame's generated picture is ready at `t`: when to show it. The
    // game's own goes up half() after that. `waited`: the showing thread
    // waited for it, so `t` is when the card was done; else it had been ready
    // for some time, behind the frames before it. The grid goes by when it
    // should have been ready, or frames waiting behind a grid that runs late
    // would look on time for ever.
    double show(double t, bool waited) {
        if (waited) {
            const double took = t - last_;
            if (took > 0.0 && took < frame_ * 4.0) takes_ += (took - takes_) * (takes_ == 0.0 ? 1.0 : 0.1);
        }
        const double want = std::min(last_ + takes_, t) + frame_ * kCushion;
        double at = next_;
        if (next_ == 0.0 || std::fabs(want - next_) > frame_ * 0.75) {
            at = want;  // the first, after a stall, or a frame behind
        } else {
            at += (want - at) * (want < at - frame_ * 0.25 ? kCatchUp : kPull);
        }
        if (at < t) at = t;  // later than the cushion took up
        next_ = at + frame_;
        return at;
    }
    double half() const { return frame_ * 0.5; }
    double frame() const { return frame_; }
    // A frame shown with no generated picture: the grid begins again with the next.
    void skipped() { next_ = 0.0; }
    void restart() {
        next_ = 0.0;
        n_ = 0;
        off_ = 0;
    }

private:
    double last_ = 0.0, frame_ = 0.0, next_ = 0.0;
    double takes_ = 0.0;  // from a frame's coming to its generated picture ready
    int n_ = 0, off_ = 0, side_ = 0;
};

}  // namespace framegen_clock
