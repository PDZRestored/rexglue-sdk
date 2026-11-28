/**
 * PDZ Sat 28 Nov night: mouse motion as SDL's raw input thread reads it.
 *
 * In relative mode SDL 3 reads the mouse on a raw input thread of its own and queues each motion event; the window's
 * UI thread hands them on (OnMouseMove) when it gets to them, between paints. A title that wants the motion up to a
 * moment of its own (a game frame's clock) can collect it here instead: an SDL event watch, called on the raw input
 * thread as each event is queued, stores the event's motion with its time on the steady clock.
 */

#pragma once

#include <cstdint>

namespace rex::ui::raw_mouse {

// Starts collecting (installs the event watch once; any thread). Until then nothing is stored.
void Enable();
// Takes the motion of the events read at or before until_ns (std::chrono::steady_clock ns since its epoch); later
// events stay for the next take; events over 250 ms older than until_ns are dropped. Single consumer.
// events: how many were taken; newest_ns: the newest taken event's time (0 = none).
void TakeUntil(int64_t until_ns, double& dx, double& dy, uint32_t& events, int64_t& newest_ns);
// Forgets everything collected so far (while the title is not taking).
void Drop();
// The window's pixel density (the UI thread's mouse events use it; window_sdl.cpp).
void NoteDensity(float density);
// Events collected since Enable (0 = no event has come through the watch yet).
uint64_t Collected();

}  // namespace rex::ui::raw_mouse
