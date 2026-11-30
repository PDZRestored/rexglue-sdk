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
#include <atomic>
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
                    "log whether the display follows the presents (its refreshes counted against the frames, every 10 s "
                    "of steady play). When it does not (it refreshes on its own fixed beat, so some frames are shown "
                    "twice), the warning says why: presents waiting for the vblank, the window not in front or covered, "
                    "DXGI fullscreen, no tearing flag, or else the graphics driver / the TV. Fixed pacing is even there. "
                    "Log only");

REXCVAR_DEFINE_BOOL(pdz_vrr_drop_late_Sat28Nov, false, "UI/D3D12",
                    "EXPERIMENT, off (measured no clear gain: Trinity at the cap 2.70 -> 2.75 frames a second over 1 ms, p99 2.70 -> 2.24 ms; it drops 1-2 frames per 10 s). VRR present thread only (PDZ Sat 28 Nov night): a frame that reaches the screen over 1 ms late "
                    "when the next frame is due sooner after it than the display's fastest refresh is not shown (the "
                    "next one is, on time). Before, showing it made the display hold the next frame back and the frames "
                    "after it, a backlog that drains only 0.2 ms a frame at the 117 cap (the turn out of step for "
                    "10-20 frames). At most one frame in 10. Off = every frame shown, as on Fri 27 Nov night");
REXCVAR_DEFINE_BOOL(pdz_vrr_hold_limit_Sat28Nov, true, "UI/D3D12",
                    "VRR present thread (PDZ Sat 28 Nov, Outpost job): in a dip (the frames arrive over 0.3 ms slower "
                    "than the cap on average, or one was overtaken within the last 256 frames) a finished frame waits "
                    "for its time (its game clock + the latency) no longer than the shortest gap between two frames' "
                    "arrivals of the last 128 frames, less 0.4 ms (between 4 ms and the old limit). Before, the limit "
                    "was a cap period less 0.5 ms (8.05 ms at 117): in a long dip the latency grows to that, and "
                    "every frame whose successor arrived sooner (frames arrive 7-8 ms apart after a slow one) was "
                    "overtaken and never shown: 3.8% of the frames in a 106 fps Outpost fight, each a refresh of "
                    "twice the length. At the cap the old limit stays. Off = the old limit everywhere");
REXCVAR_DEFINE_BOOL(vrr_thread_rows_Sat28Nov, false, "UI/D3D12",
                    "Log only (needs frame_pacing_log): one 'J' row per frame the VRR present thread handles: a = guest "
                    "seq, b = clock -> GPU done us, c = latency us, d = flags (1 waited, 2 late, 4 capped at the next "
                    "refresh, 8 at once (a stall), 32 overtaken, 64 dropped as late), e = clock -> "
                    "paint request us, f = clock -> its time us");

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

// vrr_active_check (Fri 27 Nov, VRR job: rewritten). Counted from DXGI's own counters, which do not depend on how
// often the statistics are read: between two reads the present count moved dp and the display's refresh count dr.
// A display that follows the presents refreshes once per frame (dr == dp); a display on its own fixed beat refreshes
// with no new frame now and then (dr > dp: that frame was shown twice; 117 fps on 120 Hz = about 3 a second).
// The first version timed the gaps between the frames DXGI happened to report, so a report it skipped looked like a
// doubled frame and a good run was called "NOT active" (VRR job, run b5_today_4k_excl).
// Judged every 10 s of steady frames (at least 90% of the cap); a change of verdict is logged, at most once a minute.
// When VRR is not active the line says why, from what it can see: presents on the display's refresh instead of the
// cap (a vblank wait before the present), the window not in front or covered (Windows composes it), DXGI fullscreen,
// no tearing flag, the composition DXGI reports; otherwise the driver or the TV.
struct VrrCheck {
  uint32_t last_present_count = 0, last_refresh = 0;
  bool have_last = false;
  uint64_t frames = 0, refreshes = 0;           // sum of dp / dr this window
  std::vector<double> present_gaps;             // ms between our presents (QPC at the call)
  std::vector<double> shown_gaps;               // ms between frames DXGI reported one after the other
  int64_t last_present_qpc = 0, last_sync_qpc = 0, qpc_freq = 0;
  int64_t window_ns = 0, last_log_ns = 0;
  int state = -1;                               // -1 unknown, 0 not active, 1 active
  uint64_t windows_active = 0, windows_not = 0;
  uint32_t not_in_row = 0;                      // consecutive windows judged not active
};
VrrCheck g_vrr_check;

double VrrMedian(std::vector<double> v) {
  if (v.empty()) {
    return 0.0;
  }
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  return v[v.size() / 2];
}

// Why Windows may be composing this window (once per verdict, not per frame).
std::string VrrWhyNot(IDXGISwapChain* swap_chain, double present_med, double shown_med, double cap_ms) {
  std::vector<std::string> why;
  HWND hwnd = nullptr;
  Microsoft::WRL::ComPtr<IDXGISwapChain1> sc1;
  if (SUCCEEDED(swap_chain->QueryInterface(IID_PPV_ARGS(&sc1)))) {
    sc1->GetHwnd(&hwnd);
  }
  const double refresh_ms = shown_med;  // on a fixed beat the shown frames sit on the display's refresh
  if (present_med > 0.0 && std::fabs(present_med - cap_ms) > 0.1 && std::fabs(present_med - refresh_ms) < 0.1) {
    why.push_back(fmt::format("the presents themselves come every {:.2f} ms, the display's refresh, not the cap's "
                              "{:.2f} ms: something waits for the vblank before presenting",
                              present_med, cap_ms));
  }
  if (hwnd) {
    if (GetForegroundWindow() != hwnd) {
      why.push_back("the game window is not the foreground window (Windows composes a window that is not in front)");
    }
    HMONITOR mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
    MONITORINFO mi = {};
    mi.cbSize = sizeof(mi);
    GetMonitorInfoW(mon, &mi);
    RECT client = {};
    GetClientRect(hwnd, &client);
    POINT tl = {0, 0};
    ClientToScreen(hwnd, &tl);
    if (tl.x != mi.rcMonitor.left || tl.y != mi.rcMonitor.top || client.right != mi.rcMonitor.right - mi.rcMonitor.left ||
        client.bottom != mi.rcMonitor.bottom - mi.rcMonitor.top) {
      why.push_back(fmt::format("the window ({}x{} at {}, {}) does not cover its monitor exactly", client.right,
                                client.bottom, tl.x, tl.y));
    }
    struct Over {
      HWND game;
      DWORD pid;
      RECT mon;
      bool above;
      std::string names;
      int n;
    } o{hwnd, GetCurrentProcessId(), mi.rcMonitor, true, {}, 0};
    EnumWindows(
        [](HWND w, LPARAM p) -> BOOL {
          auto& o = *reinterpret_cast<Over*>(p);
          if (w == o.game) {
            o.above = false;
            return FALSE;
          }
          if (!o.above || !IsWindowVisible(w) || IsIconic(w) || vrr_diag::Cloaked(w)) {
            return TRUE;  // (cloaked: Windows' hidden helper windows, e.g. ThumbnailDeviceHelperWnd, are not drawn)
          }
          DWORD pid = 0;
          GetWindowThreadProcessId(w, &pid);
          RECT r = {}, x = {};
          GetWindowRect(w, &r);
          if (r.right - r.left <= 1 || r.bottom - r.top <= 1) {
            return TRUE;
          }
          const LONG_PTR ex = GetWindowLongPtrW(w, GWL_EXSTYLE);
          // a fully transparent layered overlay (a driver's) does not stop a flip; anything else over the monitor may
          if (pid == o.pid || !IntersectRect(&x, &r, &o.mon) || ((ex & WS_EX_LAYERED) && (ex & WS_EX_TRANSPARENT))) {
            return TRUE;
          }
          wchar_t cls[64] = {};
          GetClassNameW(w, cls, 63);
          std::string c;
          for (const wchar_t* q = cls; *q; ++q) c += *q < 128 ? char(*q) : '?';
          if (o.n < 4) {
            o.names += (o.n ? ", " : "") + c;
          }
          ++o.n;
          return TRUE;
        },
        reinterpret_cast<LPARAM>(&o));
    if (o.n) {
      why.push_back(fmt::format("{} other window(s) above the game over its monitor ({}): Windows composes it", o.n,
                                o.names));
    }
  }
  BOOL fs = FALSE;
  swap_chain->GetFullscreenState(&fs, nullptr);
  if (fs) {
    why.push_back("DXGI fullscreen is on (presented without the tearing flag)");
  }
  DXGI_SWAP_CHAIN_DESC1 d = {};
  if (sc1) {
    sc1->GetDesc1(&d);
    if (!(d.Flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING)) {
      why.push_back("the swap chain has no ALLOW_TEARING flag");
    }
  }
  Microsoft::WRL::ComPtr<IDXGISwapChainMedia> media;
  DXGI_FRAME_STATISTICS_MEDIA ms = {};
  if (SUCCEEDED(swap_chain->QueryInterface(IID_PPV_ARGS(&media))) && SUCCEEDED(media->GetFrameStatisticsMedia(&ms))) {
    if (ms.CompositionMode == DXGI_FRAME_PRESENTATION_MODE_COMPOSED) {
      why.push_back("DXGI reports the frames as composed by Windows (DWM)");
    }
  }
  if (why.empty()) {
    why.push_back("nothing on the game's side (window in front and alone, presents at the cap with tearing allowed): "
                  "the graphics driver or the TV has VRR off for this display (NVIDIA: G-SYNC on for this display, "
                  "'windowed and full screen'; the TV: VRR / G-Sync on in its game settings), or the mode is outside "
                  "its VRR range");
  }
  std::string out;
  for (size_t i = 0; i < why.size(); ++i) {
    out += (i ? "; " : "") + why[i];
  }
  return out;
}

void VrrCheckAfterPresent(IDXGISwapChain* swap_chain) {
  using rex::graphics::null_gpu::GetPresentPacing;
  using rex::graphics::null_gpu::GuestVblankCapHz;
  using rex::graphics::null_gpu::PresentPacing;
  VrrCheck& c = g_vrr_check;
  const double cap = GuestVblankCapHz();
  const int64_t now = VrrNowNs();
  if (!REXCVAR_GET(vrr_active_check) || GetPresentPacing() != PresentPacing::kImmediate || cap < 30.0 || !swap_chain) {
    c.have_last = false;
    c.window_ns = 0;
    return;
  }
  if (!c.qpc_freq) {
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    c.qpc_freq = f.QuadPart;
  }
  LARGE_INTEGER q;
  QueryPerformanceCounter(&q);
  if (c.last_present_qpc && c.present_gaps.size() < 4096) {
    c.present_gaps.push_back(double(q.QuadPart - c.last_present_qpc) * 1000.0 / double(c.qpc_freq));
  }
  c.last_present_qpc = q.QuadPart;
  DXGI_FRAME_STATISTICS stats = {};
  if (FAILED(swap_chain->GetFrameStatistics(&stats)) || !stats.PresentCount || !stats.SyncRefreshCount) {
    return;
  }
  if (!c.window_ns) {
    c.window_ns = now;
    c.frames = c.refreshes = 0;
    c.present_gaps.clear();
    c.shown_gaps.clear();
  }
  if (c.have_last && stats.PresentCount != c.last_present_count) {
    const uint32_t dp = stats.PresentCount - c.last_present_count, dr = stats.SyncRefreshCount - c.last_refresh;
    if (dp < 64 && dr < 256) {
      c.frames += dp;
      c.refreshes += dr;
      if (dp == 1 && stats.SyncQPCTime.QuadPart > c.last_sync_qpc && c.shown_gaps.size() < 4096) {
        c.shown_gaps.push_back(double(stats.SyncQPCTime.QuadPart - c.last_sync_qpc) * 1000.0 / double(c.qpc_freq));
      }
    }
  }
  if (!c.have_last || stats.PresentCount != c.last_present_count) {
    c.last_present_count = stats.PresentCount;
    c.last_refresh = stats.SyncRefreshCount;
    c.last_sync_qpc = stats.SyncQPCTime.QuadPart;
    c.have_last = true;
  }
  const double window_s = double(now - c.window_ns) * 1e-9;
  if (window_s < 10.0) {
    return;
  }
  const uint64_t frames = c.frames, refreshes = c.refreshes;
  const double present_med = VrrMedian(c.present_gaps), shown_med = VrrMedian(c.shown_gaps);
  c.window_ns = now;
  c.frames = c.refreshes = 0;
  c.present_gaps.clear();
  c.shown_gaps.clear();
  // Only steady stretches (a level at its cap; not loading, not the 60 fps front end).
  if (double(frames) < 0.5 * cap * window_s) {  // (Fri 27 Nov night: was 0.9: below-cap runs got no verdict)
    return;
  }
  const uint64_t extra = refreshes > frames ? refreshes - frames : 0;
  const double per_s = double(extra) / window_s;
  const bool active = extra * 100 <= frames;  // at most 1 extra refresh per 100 frames (a fixed beat: about 2.5)
  (active ? c.windows_active : c.windows_not)++;
  // Not active only after two such windows in a row: a level start's hitches (frames longer than the display's
  // VRR floor are repeated by the display, VRR or not) made one false warning (VRR job, run b6_new_check_front).
  c.not_in_row = active ? 0 : c.not_in_row + 1;
  if (!active && c.not_in_row < 2) {
    return;
  }
  const int state = active ? 1 : 0;
  if (state == c.state || (c.last_log_ns && now - c.last_log_ns < 60'000'000'000ll)) {
    return;
  }
  c.state = state;
  c.last_log_ns = now;
  if (active) {
    REXLOG_INFO(
        "vrr_active_check: VRR is active: {} frames in {:.0f} s on {} display refreshes (each frame its own refresh); "
        "presents every {:.2f} ms, shown every {:.2f} ms (median)",
        frames, window_s, refreshes, present_med, shown_med);
  } else {
    REXLOG_WARN(
        "vrr_active_check: VRR is NOT active for this window: {} frames in {:.0f} s took {} display refreshes, so {} "
        "frames were shown twice ({:.1f} a second: visible skipping); presents every {:.2f} ms ({:.1f} fps cap), shown "
        "every {:.2f} ms (median). Why: {}. With VRR off, use fixed pacing (pdz_present_pacing = \"fixed\")",
        frames, window_s, refreshes, extra, per_s, present_med, cap, shown_med,
        VrrWhyNot(swap_chain, present_med, shown_med, 1000.0 / cap));
  }
}

// PDZ Fri 27 Nov evening (VRR gameplay; the title's switch pdz_vrr_even_steps_Fri27Nov sets
// null_gpu::SetPresentOnFrameClock): each new frame is presented a steady latency after its game clock time (when the
// game read its clock for that frame; null_gpu::SetFrameClockNs, carried with the guest output). Under VRR the display
// shows a frame when it is presented, so the frames are then on screen exactly as far apart as the moments they show,
// at the cap and below it. The even grid above ignored the game's clock: its slots crept 20 us a frame and jumped to a
// late frame (and below the cap every frame went out when ready), so the time on screen and the game time drifted
// apart and snapped back by 1-2 ms several times a second: visible skipping while the camera turns.
// The latency: the 98th percentile of the last 128 frames' need (clock read -> ready to present) + 0.3 ms, at most 2.5
// cap periods, followed at no more than 15 us a frame either way (a smooth drift); a frame later than its time by more
// than the margin raises it at once (one step). The presenter waits for the frame's GPU work before this (a VRR display
// flips a frame when its GPU work is done). A frame whose clock did not move, came long after it (over 4 periods: a stall) or
// has no clock is presented at once and leaves the latency alone.
struct VrrClock {
  int64_t lat_ns = 0, last_clock = 0;
  int64_t need[128] = {};
  uint32_t need_n = 0, need_i = 0;
  uint64_t frames = 0, waited = 0, late = 0, skipped = 0, raised = 0;
  double wait_ms = 0.0, late_ms = 0.0, need_sum_ms = 0.0;
  int64_t lat_min = 0, lat_max = 0, log_ns = 0;
};
VrrClock g_vrr_clock;

void VrrClockPresent(int64_t clock_ns, double cap) {
  constexpr int64_t kMargin = 300'000, kSlew = 15'000;
  VrrClock& c = g_vrr_clock;
  const int64_t period = int64_t(1e9 / cap);
  int64_t now = VrrNowNs();
  const int64_t need = now - clock_ns;
  ++c.frames;
  if (need < 0 || need > 4 * period || clock_ns <= c.last_clock) {
    ++c.skipped;  // presented at once; the latency stays
  } else {
    c.need[c.need_i] = need;
    c.need_i = (c.need_i + 1) % 128;
    c.need_n = std::min<uint32_t>(c.need_n + 1, 128);
    c.need_sum_ms += double(need) * 1e-6;
    int64_t sorted[128];
    std::copy(c.need, c.need + c.need_n, sorted);
    const uint32_t at = uint32_t(double(c.need_n - 1) * 0.98);
    std::nth_element(sorted, sorted + at, sorted + c.need_n);
    const int64_t want = std::clamp<int64_t>(sorted[at] + kMargin, 1'000'000, period * 5 / 2);
    c.lat_ns = c.lat_ns ? std::clamp(want, c.lat_ns - kSlew, c.lat_ns + kSlew) : want;
    const int64_t target = clock_ns + c.lat_ns;
    if (now >= target) {
      ++c.late;
      c.late_ms += double(now - target) * 1e-6;
      // late by more than the margin (the record thread fell a frame behind: need 9 -> 16 ms): the latency takes it at
      // once, one step, instead of seconds of late frames while it slews up
      if (now - target > kMargin) {
        c.lat_ns = std::min<int64_t>(need + kMargin, period * 5 / 2);
        ++c.raised;
      }
    } else {
      ++c.waited;
      c.wait_ms += double(target - now) * 1e-6;
      for (int64_t remaining; (remaining = target - VrrNowNs()) > 0;) {
        if (remaining > 2'000'000) {
          rex::thread::Sleep(std::chrono::microseconds((remaining - 1'500'000) / 1000));
        } else {
          rex::thread::MaybeYield();
        }
      }
      now = VrrNowNs();
    }
    c.lat_min = c.lat_min ? std::min(c.lat_min, c.lat_ns) : c.lat_ns;
    c.lat_max = std::max(c.lat_max, c.lat_ns);
  }
  if (clock_ns > c.last_clock) {
    c.last_clock = clock_ns;
  }
  if (REXCVAR_GET(vrr_even_present_log) && now >= c.log_ns) {
    if (c.log_ns) {
      const uint64_t counted = c.waited + c.late;
      REXLOG_INFO(
          "vrr_even_present: on the game clock (pdz_vrr_even_steps_Fri27Nov): {} frames: {} waited for their time "
          "(mean {:.2f} ms), {} late (mean {:.2f} ms past it; {} raised the latency at once), {} presented at once (no clock / a stall); the game "
          "clock -> ready {:.2f} ms on average; latency now {:.2f} ms (range {:.2f}-{:.2f} ms over the last 10 s)",
          c.frames, c.waited, c.waited ? c.wait_ms / double(c.waited) : 0.0, c.late,
          c.late ? c.late_ms / double(c.late) : 0.0, c.raised, c.skipped, counted ? c.need_sum_ms / double(counted) : 0.0,
          double(c.lat_ns) * 1e-6, double(c.lat_min) * 1e-6, double(c.lat_max) * 1e-6);
    }
    c.frames = c.waited = c.late = c.skipped = c.raised = 0;
    c.wait_ms = c.late_ms = c.need_sum_ms = 0.0;
    c.lat_min = c.lat_max = 0;
    c.log_ns = now + 10'000'000'000ll;
  }
}

// PDZ Fri 27 Nov night (VRR night job): the present thread's latency (D3D12Presenter::VrrPresentThreadMain): the 98th
// percentile of the last 128 frames' need (frame clock -> GPU work done) + 0.3 ms, at most 2.5 cap periods, followed at
// no more than 15 us a frame; the thread raises it at once for a frame late by more than the margin.
thread_local bool t_vrr_present_thread = false;  // painting from the present thread: no grid, no wait of our own
// The newest frame the present thread has timed and asked the UI thread to paint: no grid wait for it there.
std::atomic<uint64_t> g_vrr_thread_timed_seq{0};
struct VrrThreadLat {
  int64_t lat_ns = 0;
  int64_t need[512] = {};
  uint32_t need_n = 0, need_i = 0;
  // 10 s figures
  uint64_t frames = 0, waited = 0, late = 0, raised = 0, skipped = 0, overtaken = 0, clamped = 0, gpu_waits = 0;
  double wait_ms = 0.0, late_ms = 0.0, need_ms = 0.0, gpu_wait_ms = 0.0;
  int64_t lat_min = 0, lat_max = 0, log_ns = 0;
  // PDZ Sat 28 Nov (pdz_vrr_hold_limit_Sat28Nov): the last frames' arrival-to-arrival gaps and the last arrival
  int64_t gap[128] = {};
  uint32_t gap_n = 0, gap_i = 0;
  int64_t last_ready_ns = 0;
  uint64_t held_short = 0;  // 10 s figure: frames whose wait the new limit shortened
  uint64_t since_overtaken = 1'000'000;  // frames since one was overtaken
  int64_t last_paint_ns = 0;  // PDZ Sat 28 Nov night: the last paint request
  int64_t last_target_ns = 0;  // its time (or, after a drop, where the dropped frame's would have been)
  uint64_t since_drop = 0, dropped_late = 0;
};
VrrThreadLat g_vrr_thread_lat;
// The GPU frame gate (null_gpu::WaitGpuFrames): the present thread's fence and the last value signalled on it.
std::atomic<ID3D12Fence*> g_vrr_gate_fence{nullptr};
std::atomic<uint64_t> g_vrr_gate_signalled{0};
std::atomic<int64_t> g_vrr_gate_last_ns{0};
// the frames handed over: their frame clock and fence value (the record thread writes, the game thread reads)
std::atomic<int64_t> g_vrr_gate_clock[16] = {};
std::atomic<uint64_t> g_vrr_gate_value[16] = {};
int64_t VrrGateWait(int64_t frame_clock_ns, uint32_t timeout_ms) {
  ID3D12Fence* const fence = g_vrr_gate_fence.load(std::memory_order_acquire);
  const int64_t last = g_vrr_gate_last_ns.load(std::memory_order_relaxed);
  // not active: no fence, or no frame handed over in the last 100 ms (front end, the switch off)
  if (!fence || !last || VrrNowNs() - last > 100'000'000 || frame_clock_ns <= 0) {
    return -1;
  }
  uint64_t want = 0;
  for (int i = 0; i < 16; ++i) {
    if (g_vrr_gate_clock[i].load(std::memory_order_acquire) == frame_clock_ns) {
      want = g_vrr_gate_value[i].load(std::memory_order_relaxed);
    }
  }
  if (!want) {
    return -2;  // that frame is not handed over yet (the record thread is behind): no wait here
  }
  if (fence->GetCompletedValue() >= want) {
    return 0;
  }
  const int64_t t0 = VrrNowNs();
  HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  if (!event) {
    return -1;
  }
  if (SUCCEEDED(fence->SetEventOnCompletion(want, event))) {
    WaitForSingleObject(event, timeout_ms);
  }
  CloseHandle(event);
  return (VrrNowNs() - t0) / 1000;
}
constexpr int64_t kVrrThreadMargin = 300'000;
// (Night run 2: the 98th percentile of 128 frames, slewed 15 us a frame, let the latency wander 5.4-7.4 ms at ~110
// fps: that wander alone was a turn error. Now the 99th percentile of 512 frames, slewed 3 us a frame.)
int64_t VrrThreadLatency(VrrThreadLat& c, int64_t need, int64_t period) {
  constexpr uint32_t kWindow = 512;
  c.need[c.need_i] = need;
  c.need_i = (c.need_i + 1) % kWindow;
  c.need_n = std::min<uint32_t>(c.need_n + 1, kWindow);
  static int64_t sorted[kWindow];
  std::copy(c.need, c.need + c.need_n, sorted);
  const uint32_t at = uint32_t(double(c.need_n - 1) * 0.99);
  std::nth_element(sorted, sorted + at, sorted + c.need_n);
  const int64_t want = std::clamp<int64_t>(sorted[at] + kVrrThreadMargin, 1'000'000, period * 5 / 2);
  c.lat_ns = c.lat_ns ? std::clamp(want, c.lat_ns - 3'000, c.lat_ns + 3'000) : want;
  return c.lat_ns;
}

// Before an immediate Present of guest frame `seq` (clock_ns: its game clock time, 0 = unknown).
void VrrEvenBeforePresent(uint64_t seq, int64_t clock_ns) {
  if (t_vrr_present_thread || (seq && seq == g_vrr_thread_timed_seq.load(std::memory_order_acquire))) {
    g_vrr_even.last_seq = seq;
    g_vrr_even.next_ns = 0;
    return;  // the present thread timed this frame itself
  }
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
  if (clock_ns > 0 && rex::graphics::null_gpu::PresentOnFrameClock()) {
    VrrClockPresent(clock_ns, cap);
    v.next_ns = 0;  // (the even grid starts again should the switch go off)
    return;
  }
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
