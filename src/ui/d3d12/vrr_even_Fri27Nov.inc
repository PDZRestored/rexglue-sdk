// PDZ Fri 27 Nov (day job): even presents under VRR (immediate present pacing). Included by d3d12_presenter.cpp.
//
// Under VRR the display shows each frame when it is presented, so the presents' spacing IS the motion's spacing on
// screen. The guest's vblanks are evenly timed at the cap (117 at 120 Hz), but each frame is presented as soon as it
// is ready, and the time from its vblank to ready varies with the frame's work (2-5 ms frame to frame), so the
// presents (and the picture) were uneven while every game step is the same 1/117 s: visible skipping.
// vrr_even_present (on): each new frame waits for its slot on a grid one cap period apart. A frame ready after its
// slot is presented at once and the grid moves to it (late frames set the phase); while frames are ready early the
// grid creeps back by 20 us a frame, so the added wait stays near the frames' own spread. Not used for other pacings
// or without a cap (front end, 60 fps scenes).
#include <rex/thread.h>

REXCVAR_DEFINE_BOOL(vrr_even_present, true, "UI/D3D12",
                    "VRR (immediate present pacing with a frame cap): present the frames evenly, one cap period "
                    "apart (a frame that is ready early waits for its slot; a late one goes at once and the slots "
                    "follow it), so the display, which shows each frame when it is presented, shows them evenly. "
                    "Off = each frame presented the moment it is ready");
REXCVAR_DEFINE_BOOL(vrr_even_present_log, false, "UI/D3D12",
                    "Log only: every 10 s, vrr_even_present's figures (frames, waits, late frames, grid moves)");
REXCVAR_DEFINE_BOOL(vrr_active_check, true, "UI/D3D12",
                    "VRR (immediate present pacing with a frame cap): read DXGI's frame statistics after each present and "
                    "warn in the log when the display does not follow the presents (it shows the frames on its own fixed "
                    "refresh, so some frames are shown twice: VRR is not active for this window; fixed pacing is even "
                    "there). Log only");

namespace {
struct VrrEven {
  int64_t next_ns = 0;  // the next frame's slot
  uint64_t last_seq = 0;
  // log figures
  uint64_t frames = 0, waited = 0, late = 0, rephased = 0;
  double wait_ms = 0.0, late_ms = 0.0;
  int64_t log_ns = 0;
};
VrrEven g_vrr_even;

int64_t VrrNowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// vrr_active_check: the display times of the frames (DXGI SyncQPCTime) against the presents' cap period.
struct VrrCheck {
  uint32_t last_present_count = 0;
  int64_t last_sync_qpc = 0, qpc_freq = 0;
  std::vector<double> gaps;  // ms between display changes
  int64_t next_ns = 0;
  bool warned = false, told_active = false;
};
VrrCheck g_vrr_check;

void VrrCheckAfterPresent(IDXGISwapChain* swap_chain) {
  using rex::graphics::null_gpu::GetPresentPacing;
  using rex::graphics::null_gpu::GuestVblankCapHz;
  using rex::graphics::null_gpu::PresentPacing;
  VrrCheck& c = g_vrr_check;
  const double cap = GuestVblankCapHz();
  if (!REXCVAR_GET(vrr_active_check) || GetPresentPacing() != PresentPacing::kImmediate || cap < 30.0 || !swap_chain) {
    c.gaps.clear();
    c.last_sync_qpc = 0;
    return;
  }
  DXGI_FRAME_STATISTICS stats = {};
  if (FAILED(swap_chain->GetFrameStatistics(&stats)) || !stats.SyncQPCTime.QuadPart) {
    return;
  }
  if (!c.qpc_freq) {
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    c.qpc_freq = f.QuadPart;
  }
  if (stats.PresentCount != c.last_present_count) {
    if (c.last_sync_qpc && stats.PresentCount == c.last_present_count + 1 && c.gaps.size() < 4096) {
      c.gaps.push_back(double(stats.SyncQPCTime.QuadPart - c.last_sync_qpc) * 1000.0 / double(c.qpc_freq));
    }
    c.last_present_count = stats.PresentCount;
    c.last_sync_qpc = stats.SyncQPCTime.QuadPart;
  }
  const int64_t now = VrrNowNs();
  if (!c.next_ns) {
    c.next_ns = now + 10'000'000'000ll;
  }
  if (now < c.next_ns || c.gaps.size() < 200) {
    return;
  }
  c.next_ns = now + 10'000'000'000ll;
  std::vector<double> g = c.gaps;
  c.gaps.clear();
  std::sort(g.begin(), g.end());
  const double med = g[g.size() / 2], period = 1000.0 / cap;
  size_t doubled = 0;
  for (double x : g) {
    doubled += x > 1.5 * med;
  }
  // Following the presents: the shown frames come one cap period apart. On a fixed refresh they come on its beat
  // (8.33 ms at 120 Hz) with a doubled gap (a frame shown twice) every few dozen frames.
  const bool follows = std::fabs(med - period) < 0.12 && doubled * 200 < g.size();
  if (!follows && !c.warned) {
    c.warned = true;
    REXLOG_WARN(
        "vrr_active_check: VRR is NOT active for this window: the presents come every {:.2f} ms ({:.1f} fps) but the "
        "display shows the frames on its own beat (median {:.2f} ms between shown frames, {} of {} gaps doubled: "
        "a frame shown twice about {:.1f} times a second). Visible skipping. On this display use fixed pacing "
        "(pdz_present_pacing = \"fixed\"), or turn VRR / G-Sync on for this display in the graphics driver and the TV",
        period, cap, med, doubled, g.size(), double(doubled) * 1000.0 / (double(g.size()) * med));
  } else if (follows && !c.told_active) {
    c.told_active = true;
    REXLOG_INFO("vrr_active_check: VRR is active: the shown frames follow the presents (median {:.2f} ms, {} of {} gaps doubled)",
                med, doubled, g.size());
  }
}

// Before an immediate Present of guest frame `seq`.
void VrrEvenBeforePresent(uint64_t seq) {
  using rex::graphics::null_gpu::GetPresentPacing;
  using rex::graphics::null_gpu::GuestVblankCapHz;
  using rex::graphics::null_gpu::PresentPacing;
  VrrEven& v = g_vrr_even;
  const double cap = GuestVblankCapHz();
  if (!REXCVAR_GET(vrr_even_present) || GetPresentPacing() != PresentPacing::kImmediate || cap < 30.0 ||
      !seq || seq == v.last_seq) {
    v.next_ns = 0;  // (a repaint of the same frame, or not paced: the grid starts again at the next new frame)
    return;
  }
  v.last_seq = seq;
  const int64_t period = int64_t(1e9 / cap);
  int64_t now = VrrNowNs();
  ++v.frames;
  if (!v.next_ns || now > v.next_ns + 4 * period) {
    v.next_ns = now;  // first frame, or after a stall / a scene change
    ++v.rephased;
  } else if (now > v.next_ns) {
    // late: presented now, and the slots follow it
    ++v.late;
    v.late_ms += double(now - v.next_ns) * 1e-6;
    v.next_ns = now;
  } else {
    const int64_t wait = v.next_ns - now;
    ++v.waited;
    v.wait_ms += double(wait) * 1e-6;
    for (int64_t remaining; (remaining = v.next_ns - VrrNowNs()) > 0;) {
      if (remaining > 2'000'000) {
        rex::thread::Sleep(std::chrono::microseconds((remaining - 1'500'000) / 1000));
      } else {
        rex::thread::MaybeYield();
      }
    }
    // ready this early: the slots creep earlier (20 us a frame) so the wait shrinks to the frames' spread
    if (wait > 1'000'000) {
      v.next_ns -= 20'000;
    }
    now = VrrNowNs();
  }
  v.next_ns += period;
  if (REXCVAR_GET(vrr_even_present_log) && now >= v.log_ns) {
    if (v.log_ns) {
      REXLOG_INFO(
          "vrr_even_present: {} frames at {:.1f} fps: {} waited for their slot (mean {:.2f} ms), {} late (mean {:.2f} ms "
          "past their slot), grid restarted {}",
          v.frames, cap, v.waited, v.waited ? v.wait_ms / double(v.waited) : 0.0, v.late,
          v.late ? v.late_ms / double(v.late) : 0.0, v.rephased);
    }
    v.frames = v.waited = v.late = v.rephased = 0;
    v.wait_ms = v.late_ms = 0.0;
    v.log_ns = now + 10'000'000'000ll;
  }
}
}  // namespace
