/**
 * @file        rex/input/mnk/mnk_input_driver.h
 * @brief       Keyboard/mouse input driver - maps MnK to Xbox 360 controller.
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */
#pragma once

#include <rex/input/input_driver.h>
#include <rex/ui/keybinds.h>
#include <rex/ui/window.h>
#include <rex/ui/window_listener.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <queue>
#include <string>
#include <vector>

namespace rex::input::mnk {

void SetMouseLookActive(bool active);
bool IsMouseLookActive();

/// Menu mode (set by the title while no gameplay look runs): the left mouse
/// button and Enter also press A, the right button and Escape also press B, the
/// wheel also presses D-pad up / down; the other binds don't see those keys.
void SetMenuMode(bool menu);
bool IsMenuMode();
/// steady_clock nanoseconds of the last key, button, wheel or mouse motion
/// (0 = none yet).
int64_t LastActivityNs();
/// Quiet tool keys (set by the title): while on, F1-F24, Print Screen, Pause and
/// Scroll Lock, and mouse motion events with no relative movement (the pointer
/// warped, e.g. by SDL when relative mode ends), do not count as activity.
void SetQuietToolKeys(bool on);

/// Zoom wheel (set by the title, e.g. step zoom): while on and the left
/// trigger's bind is held outside menu mode, wheel up / down don't press their
/// binds; their notches are counted for TakeZoomWheelSteps instead.
void SetZoomWheel(bool on);
/// Zoom wheel at any time (set by the title, e.g. while a zoomable gadget is
/// out): while on, outside menu mode, wheel up / down never press their binds,
/// held aim bind or not; their notches are counted for TakeZoomWheelSteps.
void SetZoomWheelAnyTime(bool on);
/// Wheel notches counted since the last call (+ up, - down), then cleared.
int TakeZoomWheelSteps();

class MnkInputDriver final : public InputDriver,
                             public rex::ui::WindowInputListener,
                             public rex::ui::WindowListener {
 public:
  explicit MnkInputDriver(rex::ui::Window* window, size_t window_z_order);
  ~MnkInputDriver() override;

  X_STATUS Setup() override;

  void EnumerateDevices(std::vector<DeviceInfo>& out) override;
  X_RESULT GetDeviceState(DeviceId id, X_INPUT_STATE* out_state) override;
  X_RESULT GetDeviceCapabilities(DeviceId id, uint32_t flags,
                                 X_INPUT_CAPABILITIES* out_caps) override;
  X_RESULT SetDeviceVibration(DeviceId id, X_INPUT_VIBRATION* vibration) override;
  X_RESULT GetDeviceKeystroke(DeviceId id, uint32_t flags,
                              X_INPUT_KEYSTROKE* out_keystroke) override;

  void OnWindowAvailable(rex::ui::Window* window) override;

  // WindowInputListener
  void OnKeyDown(rex::ui::KeyEvent& e) override;
  void OnKeyUp(rex::ui::KeyEvent& e) override;
  void OnKeyChar(rex::ui::KeyEvent& e) override;
  void OnMouseDown(rex::ui::MouseEvent& e) override;
  void OnMouseUp(rex::ui::MouseEvent& e) override;
  void OnMouseMove(rex::ui::MouseEvent& e) override;
  void OnMouseWheel(rex::ui::MouseEvent& e) override;

  // WindowListener
  void OnClosing(rex::ui::UIEvent& e) override;
  void OnLostFocus(rex::ui::UISetupEvent& e) override;
  void OnGotFocus(rex::ui::UISetupEvent& e) override;

 private:
  bool IsEnabled() const;
  void SetKeyState(uint16_t vk, bool down);
  /// Sets one input code (key, mouse button, wheel direction), logging it when
  /// mnk_log_inputs is on. Call with state_mutex_ held.
  void SetInputLocked(uint16_t code, bool down, const char* what);
  /// A key event's VirtualKey and scancode codes. Call with state_mutex_ held.
  void SetKeyEventLocked(const rex::ui::KeyEvent& e, bool down);
  /// mnk_test_script: pushes the inputs that are due as SDL events.
  void RunTestScript();
  /// Focus as the input handlers see it (always on while a test script runs).
  bool Focused() const;
  void EnqueueKeystroke(uint16_t vk_pad, bool down);
  /// Appends to the keystroke queue, evicting the oldest entry once it is full.
  void PushKeystroke(const X_INPUT_KEYSTROKE& ks);
  /// Queues one raw key for the guest, with its unicode and modifier state.
  /// Passthrough only.
  void EnqueueRawKeystroke(const rex::ui::KeyEvent& e, bool down);
  /// Re-evaluates every bind against the current key state and queues a
  /// keystroke for each pad button that changed. Call with state_mutex_ held
  /// after any key or mouse button moves.
  void RefreshBoundKeystrokesLocked();
  /// The pad binds pressed now (bit i = PadBinds()[i]), menu mode applied.
  uint32_t BoundMaskLocked() const;
  /// Lets go of the wheel's pseudo keys once their pulse is over.
  void ReleaseWheelLocked();

  // Called from the guest thread. The rest of the capture path stays on the UI
  // thread, since every Window call in it reaches SDL.
  void QueueMouseCaptureUpdate(bool should_capture);
  void ApplyMouseCaptureFromUIThread();
  void ReleaseMouseCaptureFromUIThread(rex::ui::Window* window);
  void RecenterCursorFromUIThread(int32_t x, int32_t y);
  // Safe to call from any thread.
  void DetachFromWindow();

  // Only the UI thread writes it, so only guest thread access needs the lock.
  rex::ui::Window* attached_window_ = nullptr;

  std::mutex state_mutex_;
  // Every input code (rex::ui::kInputCodeCount): keys by VirtualKey and by
  // scancode, mouse buttons 1-32, the wheel's four directions.
  bool key_down_[rex::ui::kInputCodeCount] = {};
  // Wheel pulses (up, down, left, right): steady_clock ns when the pseudo key
  // is let go (0 = up).
  int64_t wheel_release_ns_[4] = {};
  // Zoom wheel: scroll amounts not yet a whole notch.
  int zoom_wheel_acc_ = 0;

  // mnk_test_script.
  struct TestInput {
    double at = 0.0;
    std::string token;
    double hold = 0.15;
    int sent = 0;  // 0 none, 1 down, 2 down and up
  };
  std::mutex test_mutex_;
  bool test_parsed_ = false;
  int64_t test_start_ns_ = 0;
  std::vector<TestInput> test_inputs_;

  // Mouse delta tracking. Fractional because relative motion arrives in
  // fractions of a pixel, and truncating each event drops slow movement.
  // Filled on the UI thread, drained on the guest thread, hence the lock.
  float mouse_dx_ = 0.0f;
  float mouse_dy_ = 0.0f;

  // UI thread only.
  int32_t prev_mouse_x_ = 0;
  int32_t prev_mouse_y_ = 0;
  bool mouse_captured_ = false;
  // Whether the window has the pointer locked and is reporting relative motion.
  bool relative_mouse_mode_ = false;
  // Cursor visibility to restore on capture release - the window owner may run
  // an auto-hide policy that capture must not permanently override.
  rex::ui::Window::CursorVisibility precapture_cursor_visibility_ =
      rex::ui::Window::CursorVisibility::kVisible;

  // Guest thread to UI thread. The queued flag coalesces the posts.
  std::atomic<bool> mouse_capture_requested_{false};
  std::atomic<bool> mouse_capture_update_queued_{false};

  std::atomic<bool> has_focus_{true};

  // Keystroke queue. In passthrough it carries raw keys; otherwise the
  // VK_PAD_* codes of the bound buttons.
  std::queue<X_INPUT_KEYSTROKE> keystroke_queue_;
  // Which binds were pressed at the last evaluation, to diff against. One bit
  // per entry of the bind table.
  uint32_t bound_pressed_ = 0;

  // Packet number incremented on state change
  uint32_t packet_number_ = 0;
};

}  // namespace rex::input::mnk
