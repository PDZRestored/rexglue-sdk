// Sat 21 Nov (PDZ, VRR job): what Windows does with our presents. Included by d3d12_presenter.cpp.
//
// pdz_vrr_log (default on): once at start-up and on every change, "pdz_vrr:" lines with
//   - the swap chain (buffer size, format, scaling, flags, DXGI fullscreen state),
//   - our window (client size against the monitor's full rect, DPI and DPI awareness, styles and extended styles,
//     top-level or not, child windows),
//   - every OTHER visible window of our process, and every visible window of another process that is above ours in
//     the z-order and overlaps our monitor (any of those makes Windows compose the frame),
//   - how DXGI says the frames reach the screen (IDXGISwapChainMedia::GetFrameStatisticsMedia, CompositionMode:
//     composed by DWM / hardware overlay / none = flipped straight to the screen), counted per mode.
// pdz_vrr_display_stats (test aid, off): every present's DXGI frame statistics; every 2 s a line with the gaps between
//   our presents and between the times the frames were shown (MsBetweenPresents / MsBetweenDisplayChange as PresentMon
//   has them): a composed window at a fixed 120 Hz shows gaps of 8.33 ms and 16.67 ms (a repeat) while the presents
//   come every 8.55 ms; a flipped window on a VRR display shows gaps that follow the presents.
#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

REXCVAR_DEFINE_BOOL(pdz_vrr_log, true, "UI/D3D12",
                    "PDZ (Sat 21 Nov): log the swap chain, the game window against its monitor, any other visible "
                    "window over it, and how DXGI says the frames reach the screen (composed / overlay / flipped), at "
                    "start-up and on every change ('pdz_vrr:' lines)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(pdz_vrr_display_stats, false, "UI/D3D12",
                    "PDZ test aid (Sat 21 Nov): read DXGI's frame statistics after every present and log every 2 s the "
                    "gaps between presents and between the frames' display times ('pdz_vrr: display' lines)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

namespace vrr_diag {

const char* ModeName(int m) {
  switch (m) {
    case 0:
      return "composed by DWM";
    case 1:
      return "hardware overlay (MPO)";
    case 2:
      return "none (flipped straight to the screen: independent flip)";
    case 3:
      return "composition failure";
    default:
      return "unknown";
  }
}

std::string Hex(uint32_t v) { return fmt::format("{:08X}", v); }

std::string StyleText(LONG_PTR style, LONG_PTR ex) {
  std::string s;
  auto add = [&](bool on, const char* name) {
    if (on) {
      s += s.empty() ? "" : "|";
      s += name;
    }
  };
  add(style & WS_POPUP, "POPUP");
  add(style & WS_CHILD, "CHILD");
  add((style & WS_CAPTION) == WS_CAPTION, "CAPTION");
  add(style & WS_THICKFRAME, "THICKFRAME");
  add(style & WS_MAXIMIZE, "MAXIMIZE");
  add(style & WS_VISIBLE, "VISIBLE");
  std::string e;
  auto adde = [&](bool on, const char* name) {
    if (on) {
      e += e.empty() ? "" : "|";
      e += name;
    }
  };
  adde(ex & WS_EX_LAYERED, "LAYERED");
  adde(ex & WS_EX_TRANSPARENT, "TRANSPARENT");
  adde(ex & WS_EX_NOREDIRECTIONBITMAP, "NOREDIRECTIONBITMAP");
  adde(ex & WS_EX_TOPMOST, "TOPMOST");
  adde(ex & WS_EX_TOOLWINDOW, "TOOLWINDOW");
  adde(ex & WS_EX_APPWINDOW, "APPWINDOW");
  adde(ex & WS_EX_NOACTIVATE, "NOACTIVATE");
  adde(ex & WS_EX_COMPOSITED, "COMPOSITED");
  return fmt::format("style {:08X} ({}), ex {:08X} ({})", uint32_t(style), s.empty() ? "-" : s, uint32_t(ex),
                     e.empty() ? "-" : e);
}

bool Cloaked(HWND w) {
  using Fn = HRESULT(WINAPI*)(HWND, DWORD, PVOID, DWORD);
  static Fn fn = []() -> Fn {
    HMODULE m = LoadLibraryW(L"dwmapi.dll");
    return m ? reinterpret_cast<Fn>(reinterpret_cast<void*>(GetProcAddress(m, "DwmGetWindowAttribute"))) : nullptr;
  }();
  DWORD cloaked = 0;
  return fn && SUCCEEDED(fn(w, 14 /* DWMWA_CLOAKED */, &cloaked, sizeof(cloaked))) && cloaked;
}

std::string ExeOf(DWORD pid) {
  std::string name = fmt::format("pid {}", pid);
  HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
  if (h) {
    wchar_t path[MAX_PATH];
    DWORD n = MAX_PATH;
    if (QueryFullProcessImageNameW(h, 0, path, &n)) {
      std::wstring p(path, n);
      const size_t slash = p.find_last_of(L"\\/");
      std::wstring file = slash == std::wstring::npos ? p : p.substr(slash + 1);
      name = std::string(file.begin(), file.end());  // exe names are ASCII
    }
    CloseHandle(h);
  }
  return name;
}

std::string WindowText(HWND w) {
  wchar_t cls[128] = {}, title[128] = {};
  GetClassNameW(w, cls, 127);
  GetWindowTextW(w, title, 127);
  std::wstring c(cls), t(title);
  std::string cs, ts;
  for (wchar_t ch : c) cs += ch < 128 ? char(ch) : '?';
  for (wchar_t ch : t) ts += ch < 128 ? char(ch) : '?';
  RECT r = {};
  GetWindowRect(w, &r);
  return fmt::format("'{}' class '{}' rect ({}, {})-({}, {}) {}{}", ts, cs, r.left, r.top, r.right, r.bottom,
                     StyleText(GetWindowLongPtrW(w, GWL_STYLE), GetWindowLongPtrW(w, GWL_EXSTYLE)),
                     Cloaked(w) ? " CLOAKED" : "");
}

// The state of everything Windows looks at to decide whether our frames can be flipped straight to the screen.
struct State {
  std::mutex mutex;
  HWND hwnd = nullptr;
  std::string chain;  // the swap chain, from the present thread
  std::atomic<bool> thread_started{false};
  std::string last_window, last_chain;
  // Composition modes seen (present thread).
  uint64_t mode_count[5] = {};
  int last_mode = -1;
  uint64_t media_fail = 0;
  int64_t last_media_qpc = 0;
  // Display stats (pdz_vrr_display_stats, present thread).
  std::vector<double> present_gaps, display_gaps;
  int64_t last_present_qpc = 0, last_sync_qpc = 0, window_start_qpc = 0;
  UINT last_present_count = 0;
  uint64_t modes_in_window[5] = {};
};
State& S() {
  static State s;
  return s;
}

int64_t Qpc() {
  LARGE_INTEGER q;
  QueryPerformanceCounter(&q);
  return q.QuadPart;
}
double QpcMs(int64_t d) {
  static const double f = []() {
    LARGE_INTEGER q;
    QueryPerformanceFrequency(&q);
    return double(q.QuadPart);
  }();
  return double(d) * 1000.0 / f;
}

std::string WindowState(HWND hwnd) {
  std::string out;
  RECT client = {}, wr = {};
  GetClientRect(hwnd, &client);
  GetWindowRect(hwnd, &wr);
  POINT tl = {0, 0};
  ClientToScreen(hwnd, &tl);
  HMONITOR mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
  MONITORINFOEXW mi = {};
  mi.cbSize = sizeof(mi);
  GetMonitorInfoW(mon, &mi);
  const RECT& m = mi.rcMonitor;
  const bool covers = tl.x == m.left && tl.y == m.top && client.right == m.right - m.left &&
                      client.bottom == m.bottom - m.top;
  using DpiFn = UINT(WINAPI*)(HWND);
  using CtxFn = void*(WINAPI*)(HWND);
  using AwFn = int(WINAPI*)(void*);
  HMODULE u = GetModuleHandleW(L"user32.dll");
  auto dpi_fn = u ? reinterpret_cast<DpiFn>(reinterpret_cast<void*>(GetProcAddress(u, "GetDpiForWindow"))) : nullptr;
  auto ctx_fn =
      u ? reinterpret_cast<CtxFn>(reinterpret_cast<void*>(GetProcAddress(u, "GetWindowDpiAwarenessContext"))) : nullptr;
  auto aw_fn = u ? reinterpret_cast<AwFn>(
                       reinterpret_cast<void*>(GetProcAddress(u, "GetAwarenessFromDpiAwarenessContext")))
                 : nullptr;
  const int aw = ctx_fn && aw_fn ? int(aw_fn(ctx_fn(hwnd))) : -2;
  const char* aw_name = aw == 0 ? "UNAWARE (Windows scales the window: always composed)"
                        : aw == 1 ? "SYSTEM_AWARE"
                        : aw == 2 ? "PER_MONITOR_AWARE"
                                  : "unknown";
  const HWND root = GetAncestor(hwnd, GA_ROOT);
  uint32_t children = 0, visible_children = 0;
  EnumChildWindows(
      hwnd,
      [](HWND c, LPARAM p) -> BOOL {
        auto* n = reinterpret_cast<uint32_t*>(p);
        ++n[0];
        n[1] += IsWindowVisible(c) ? 1 : 0;
        return TRUE;
      },
      reinterpret_cast<LPARAM>(&children));
  std::string mon_name;
  for (wchar_t ch : std::wstring(mi.szDevice)) mon_name += ch < 128 ? char(ch) : '?';
  out += fmt::format(
      "window {} client {}x{} at ({}, {}), monitor {} ({}, {})-({}, {}) {}x{}: {}; window rect ({}, {})-({}, {}); DPI "
      "{} {}; {}; {}; child windows {} ({} visible); foreground {}; iconic {}",
      Hex(uint32_t(uintptr_t(hwnd))), client.right, client.bottom, tl.x, tl.y, mon_name, m.left, m.top, m.right,
      m.bottom, m.right - m.left, m.bottom - m.top,
      covers ? "the client area covers the monitor exactly" : "the client area does NOT cover the monitor exactly",
      wr.left, wr.top, wr.right, wr.bottom, dpi_fn ? dpi_fn(hwnd) : 0, aw_name,
      StyleText(GetWindowLongPtrW(hwnd, GWL_STYLE), GetWindowLongPtrW(hwnd, GWL_EXSTYLE)),
      root == hwnd ? "top-level (the swap chain is on the top-level window)"
                   : fmt::format("NOT top-level (root {})", Hex(uint32_t(uintptr_t(root)))),
      children, visible_children, GetForegroundWindow() == hwnd ? "yes" : "no", IsIconic(hwnd) ? "yes" : "no");
  // Every other visible window of ours; every visible window of another process above ours over our monitor.
  struct Ctx {
    HWND game;
    DWORD pid;
    RECT mon;
    bool above;  // true until the walk reaches our window (EnumWindows goes from the top of the z-order down)
    std::vector<std::string> ours, over;
  } c{hwnd, GetCurrentProcessId(), m, true, {}, {}};
  EnumWindows(
      [](HWND w, LPARAM p) -> BOOL {
        auto& c = *reinterpret_cast<Ctx*>(p);
        if (w == c.game) {
          c.above = false;
          return TRUE;
        }
        if (!IsWindowVisible(w)) {
          return TRUE;
        }
        DWORD pid = 0;
        GetWindowThreadProcessId(w, &pid);
        RECT r = {};
        GetWindowRect(w, &r);
        RECT x = {};
        const bool overlaps = IntersectRect(&x, &r, &c.mon) != 0;
        if (pid == c.pid) {
          if (c.ours.size() < 8) {
            c.ours.push_back(fmt::format("{}{}{}", WindowText(w), c.above ? " ABOVE ours" : " below ours",
                                         overlaps ? ", over our monitor" : ""));
          }
        } else if (c.above && overlaps && !Cloaked(w) && c.over.size() < 10) {
          c.over.push_back(fmt::format("{} of {}", WindowText(w), ExeOf(pid)));
        }
        return TRUE;
      },
      reinterpret_cast<LPARAM>(&c));
  out += fmt::format("; other visible windows of ours: {}", c.ours.empty() ? std::string("none") : "");
  for (size_t i = 0; i < c.ours.size(); ++i) out += (i ? " | " : "") + c.ours[i];
  out += fmt::format("; visible windows of other programs above ours over our monitor: {}",
                     c.over.empty() ? std::string("none") : "");
  for (size_t i = 0; i < c.over.size(); ++i) out += (i ? " | " : "") + c.over[i];
  return out;
}

void WindowThread() {
  for (;;) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1000));
    if (!REXCVAR_GET(pdz_vrr_log)) {
      continue;
    }
    HWND hwnd;
    std::string chain;
    {
      std::lock_guard<std::mutex> lock(S().mutex);
      hwnd = S().hwnd;
      chain = S().chain;
    }
    if (!hwnd || !IsWindow(hwnd)) {
      continue;
    }
    const std::string w = WindowState(hwnd);
    if (w != S().last_window) {
      S().last_window = w;
      REXLOG_INFO("pdz_vrr: {}", w);
    }
    if (chain != S().last_chain) {
      S().last_chain = chain;
      REXLOG_INFO("pdz_vrr: {}", chain);
    }
  }
}

// After every Present (the present thread). tearing / vblank_paced = how this present was made.
void AfterPresent(IDXGISwapChain3* chain, bool tearing_allowed, bool host_vblank_paced, bool present_paced) {
  State& s = S();
  if (!chain || !REXCVAR_GET(pdz_vrr_log)) {
    return;
  }
  const int64_t now = Qpc();
  const bool display_stats = REXCVAR_GET(pdz_vrr_display_stats);
  const bool second = QpcMs(now - s.last_media_qpc) >= 1000.0;
  if (!s.thread_started.exchange(true)) {
    std::thread(WindowThread).detach();
  }
  if (!second && !display_stats) {
    return;
  }
  DXGI_FRAME_STATISTICS_MEDIA st = {};
  Microsoft::WRL::ComPtr<IDXGISwapChainMedia> media;
  bool have = SUCCEEDED(chain->QueryInterface(IID_PPV_ARGS(&media))) && media &&
              SUCCEEDED(media->GetFrameStatisticsMedia(&st));
  int mode = have ? int(st.CompositionMode) : 4;
  if (!have) {
    ++s.media_fail;
    DXGI_FRAME_STATISTICS plain = {};
    if (SUCCEEDED(chain->GetFrameStatistics(&plain))) {
      st.PresentCount = plain.PresentCount;
      st.SyncQPCTime = plain.SyncQPCTime;
    }
  }
  if (second) {
    s.last_media_qpc = now;
    ++s.mode_count[std::min(mode, 4)];
    if (mode != s.last_mode) {
      REXLOG_INFO(
          "pdz_vrr: how the frames reach the screen (DXGI frame statistics): {} (was {}); seconds so far: composed "
          "{}, overlay {}, independent flip {}, failure {}, not reported {}; this present: {}",
          mode < 4 ? ModeName(mode) : "not reported (no frame statistics this time)",
          s.last_mode < 0 ? "-" : s.last_mode < 4 ? ModeName(s.last_mode) : "not reported", s.mode_count[0],
          s.mode_count[1], s.mode_count[2], s.mode_count[3], s.mode_count[4],
          host_vblank_paced || present_paced ? "Present(1, 0)"
          : tearing_allowed                  ? "Present(0, ALLOW_TEARING)"
                                             : "Present(0, 0)");
      s.last_mode = mode;
    }
    // The swap chain's description (the window thread logs it when it changes).
    DXGI_SWAP_CHAIN_DESC1 d = {};
    BOOL fs = FALSE;
    chain->GetDesc1(&d);
    chain->GetFullscreenState(&fs, nullptr);
    HWND hwnd = nullptr;
    chain->GetHwnd(&hwnd);
    const char* scaling = d.Scaling == DXGI_SCALING_NONE      ? "NONE"
                          : d.Scaling == DXGI_SCALING_STRETCH ? "STRETCH"
                                                              : "ASPECT_RATIO_STRETCH";
    std::string text = fmt::format(
        "swap chain {}x{} format {} scaling {} swap effect {} alpha {} buffers {} flags {:X}{}{}; DXGI fullscreen "
        "state {}; on window {}; presents: {}",
        d.Width, d.Height, int(d.Format), scaling,
        d.SwapEffect == DXGI_SWAP_EFFECT_FLIP_DISCARD ? "FLIP_DISCARD" : fmt::format("{}", int(d.SwapEffect)),
        int(d.AlphaMode), d.BufferCount, d.Flags, (d.Flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING) ? " (ALLOW_TEARING)" : "",
        (d.Flags & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT) ? " (FRAME_LATENCY_WAITABLE)" : "",
        fs ? "FULLSCREEN" : "windowed", Hex(uint32_t(uintptr_t(hwnd))),
        host_vblank_paced || present_paced ? "Present(1, 0)"
        : tearing_allowed                  ? "Present(0, ALLOW_TEARING)"
                                           : "Present(0, 0)");
    std::lock_guard<std::mutex> lock(s.mutex);
    s.hwnd = hwnd;
    s.chain = std::move(text);
  }
  if (!display_stats) {
    return;
  }
  if (!s.window_start_qpc) {
    s.window_start_qpc = now;
  }
  if (s.last_present_qpc) {
    s.present_gaps.push_back(QpcMs(now - s.last_present_qpc));
  }
  s.last_present_qpc = now;
  ++s.modes_in_window[std::min(mode, 4)];
  if (st.PresentCount && st.PresentCount != s.last_present_count && st.SyncQPCTime.QuadPart) {
    if (s.last_sync_qpc && st.SyncQPCTime.QuadPart > s.last_sync_qpc) {
      // A gap of more than one present means some frames' display times were not seen: per frame.
      const UINT n = st.PresentCount - s.last_present_count;
      const double gap = QpcMs(st.SyncQPCTime.QuadPart - s.last_sync_qpc);
      if (n == 1) {
        s.display_gaps.push_back(gap);
      }
    }
    s.last_present_count = st.PresentCount;
    s.last_sync_qpc = st.SyncQPCTime.QuadPart;
  }
  if (QpcMs(now - s.window_start_qpc) >= 2000.0) {
    auto pct = [](std::vector<double> v, double q) {
      if (v.empty()) return 0.0;
      std::sort(v.begin(), v.end());
      return v[std::min(v.size() - 1, size_t(q * double(v.size())))];
    };
    uint32_t near_120 = 0, repeats = 0;
    for (double g : s.display_gaps) {
      near_120 += std::fabs(g - 8.333) < 0.15 ? 1 : 0;
      repeats += g > 12.5 ? 1 : 0;
    }
    REXLOG_INFO(
        "pdz_vrr: display: {} presents in {:.1f} s: between presents p50 {:.2f} ms, p99 {:.2f}, max {:.2f}; between "
        "display changes (DXGI SyncQPCTime, {} frames seen one by one) p50 {:.2f} ms, p99 {:.2f}, max {:.2f}; {} of "
        "them at 8.33 +- 0.15 ms (a fixed 120 Hz), {} longer than 12.5 ms (a frame shown twice); composition per "
        "present: composed {}, overlay {}, independent flip {}, failure {}, not reported {}",
        s.present_gaps.size() + 1, QpcMs(now - s.window_start_qpc) / 1000.0, pct(s.present_gaps, 0.5),
        pct(s.present_gaps, 0.99), pct(s.present_gaps, 1.0), s.display_gaps.size(), pct(s.display_gaps, 0.5),
        pct(s.display_gaps, 0.99), pct(s.display_gaps, 1.0), near_120, repeats, s.modes_in_window[0],
        s.modes_in_window[1], s.modes_in_window[2], s.modes_in_window[3], s.modes_in_window[4]);
    s.present_gaps.clear();
    s.display_gaps.clear();
    std::fill(std::begin(s.modes_in_window), std::end(s.modes_in_window), 0);
    s.window_start_qpc = now;
  }
}

}  // namespace vrr_diag
