/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <atomic>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#include <rex/assert.h>
#include <rex/audio/conversion.h>
#include <rex/audio/downmix.h>
#include <rex/audio/flags.h>
#include <rex/audio/host_stream.h>
#include <rex/audio/sdl/sdl_audio_driver.h>
#include <rex/cvar.h>
#include <rex/dbg.h>
#include <rex/logging.h>
#include <rex/perf/counter.h>
#include <SDL3/SDL.h>

REXCVAR_DEFINE_BOOL(audio_mute, false, "Audio", "Mute audio output");
REXCVAR_DEFINE_DOUBLE(audio_stereo_fold_gain_db, 0.0, "Audio",
                      "Extra gain in dB on the 5.1 -> stereo fold, which is normalised to 0.586 "
                      "(-4.6 dB) so it can't clip. +4.6 undoes that, to match a console's stereo "
                      "level; a soft limiter then rounds off the peaks. 0 = the normalised fold "
                      "(default). Stereo devices only; -12 to +12");
REXCVAR_DEFINE_BOOL(audio_channel_meter_log, false, "Audio",
                    "Log only: every 100 ms, the level (RMS and peak, dBFS) of each of the guest's six "
                    "output channels (fl fr fc lf bl br) and of the stereo fold sent to a 2-channel "
                    "device, measured before audio_mute. For checking what a stereo device gets of "
                    "the centre and rear channels");

namespace rex::audio {
namespace {
std::atomic<uint64_t> g_frames_played{0};
std::atomic<uint64_t> g_frames_silent{0};
}  // namespace

OutputClock GetOutputClock() {
  OutputClock clock;
  clock.played = g_frames_played.load(std::memory_order_relaxed);
  clock.silent = g_frames_silent.load(std::memory_order_relaxed);
  return clock;
}
}  // namespace rex::audio

namespace rex::audio::sdl {
namespace {
// audio_channel_meter_log: sums over a 100 ms window (about 19 frames of 256 samples).
struct ChannelMeter {
  double sum[8] = {};
  float peak[8] = {};
  uint32_t frames = 0;
  uint64_t window = 0;
};
ChannelMeter g_meter;
float MeterDb(double mean_square) {
  return mean_square > 1e-12 ? static_cast<float>(10.0 * std::log10(mean_square)) : -120.0f;
}
float PeakDb(float peak) {
  return peak > 1e-6f ? static_cast<float>(20.0 * std::log10(peak)) : -120.0f;
}
void MeterFrame(const float* input, const StereoFold& fold, float gain) {
  // input: the guest's frame, six channels one after another, big-endian floats.
  ChannelMeter& m = g_meter;
  const size_t n = 256;  // (channel_samples_)
  const float scale = fold.scale * gain;
  for (size_t i = 0; i < n; ++i) {
    float c[6];
    for (size_t ch = 0; ch < 6; ++ch) {
      c[ch] = rex::byte_swap(input[ch * n + i]);
      if (!std::isfinite(c[ch])) {
        c[ch] = 0.0f;
      }
    }
    const float mid = c[2] * fold.center + c[3] * fold.lfe;
    const float lr[2] = {(c[0] + mid + c[4] * fold.surround) * scale,
                         (c[1] + mid + c[5] * fold.surround) * scale};
    for (size_t ch = 0; ch < 8; ++ch) {
      const float v = ch < 6 ? c[ch] : lr[ch - 6];
      m.sum[ch] += double(v) * double(v);
      m.peak[ch] = std::max(m.peak[ch], std::fabs(v));
    }
  }
  if (++m.frames >= 19) {
    const double k = 1.0 / (double(m.frames) * double(n));
    REXAPU_INFO(
        "audio_meter: window {} (100 ms): rms dB fl {:.1f} fr {:.1f} fc {:.1f} lf {:.1f} bl {:.1f} br {:.1f} | "
        "stereo fold L {:.1f} R {:.1f} | peak dB fl {:.1f} fr {:.1f} fc {:.1f} lf {:.1f} bl {:.1f} br {:.1f} | "
        "fold L {:.1f} R {:.1f}",
        m.window, MeterDb(m.sum[0] * k), MeterDb(m.sum[1] * k), MeterDb(m.sum[2] * k),
        MeterDb(m.sum[3] * k), MeterDb(m.sum[4] * k), MeterDb(m.sum[5] * k), MeterDb(m.sum[6] * k),
        MeterDb(m.sum[7] * k), PeakDb(m.peak[0]), PeakDb(m.peak[1]), PeakDb(m.peak[2]),
        PeakDb(m.peak[3]), PeakDb(m.peak[4]), PeakDb(m.peak[5]), PeakDb(m.peak[6]),
        PeakDb(m.peak[7]));
    const uint64_t w = m.window + 1;
    m = {};
    m.window = w;
  }
}
}  // namespace

SDLAudioDriver::SDLAudioDriver(memory::Memory* memory, rex::thread::Semaphore* semaphore)
    : AudioDriver(memory), semaphore_(semaphore) {}

SDLAudioDriver::~SDLAudioDriver() {
  assert_true(frames_queued_.empty());
  assert_true(frames_unused_.empty());
}

bool SDLAudioDriver::Initialize() {
  // Set audio category for proper OS audio handling
  SDL_SetHint(SDL_HINT_AUDIO_CATEGORY, "playback");

  // Set app name for audio device identification
  SDL_SetAppMetadataProperty(SDL_PROP_APP_METADATA_NAME_STRING, "rexglue");

  if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
    REXAPU_ERROR("SDL_InitSubSystem(SDL_INIT_AUDIO) failed: {}", SDL_GetError());
    return false;
  }
  sdl_initialized_ = true;

  SDL_AudioSpec desired_spec = {};
  SDL_AudioSpec obtained_spec = {};
  desired_spec.freq = frame_frequency_;
  desired_spec.format = SDL_AUDIO_F32LE;
  desired_spec.channels = frame_channels_;
  sdl_device_channels_ = frame_channels_;
  sdl_stream_ = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &desired_spec,
                                          SDLCallback, this);
  if (!sdl_stream_) {
    REXAPU_ERROR("SDL_OpenAudioDeviceStream() failed: {}", SDL_GetError());
    return false;
  }

  SDL_AudioDeviceID sdl_device = SDL_GetAudioStreamDevice(sdl_stream_);
  if (!sdl_device) {
    REXAPU_ERROR("SDL_GetAudioStreamDevice() failed: {}", SDL_GetError());
    return false;
  }

  if (!SDL_GetAudioDeviceFormat(sdl_device, &obtained_spec, NULL)) {
    REXAPU_WARN("SDL_GetAudioDeviceFormat() failed: {}", SDL_GetError());
    obtained_spec = desired_spec;
  }

  // A 1-channel device gets the stereo fold too, then SDL collapses to mono.
  // Handing it a 6ch stream instead would use SDL's own downmix.
  if (obtained_spec.channels <= 2) {
    SDL_DestroyAudioStream(sdl_stream_);
    sdl_stream_ = nullptr;
    desired_spec.channels = 2;
    sdl_device_channels_ = 2;
    sdl_stream_ = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &desired_spec,
                                            SDLCallback, this);
    if (!sdl_stream_) {
      REXAPU_ERROR("SDL_OpenAudioDeviceStream() stereo fallback failed: {}", SDL_GetError());
      return false;
    }
    sdl_device = SDL_GetAudioStreamDevice(sdl_stream_);
    if (!sdl_device) {
      REXAPU_ERROR("SDL_GetAudioStreamDevice() failed after stereo fallback: {}", SDL_GetError());
      return false;
    }
  }

  // The endpoint layout decides which mix the callback runs, and it is the
  // first thing worth knowing when a report says the balance is wrong on one
  // speaker setup and right on another.
  const char* device_name = SDL_GetAudioDeviceName(sdl_device);
  REXAPU_INFO("audio endpoint '{}': {} ch, {} Hz, format 0x{:04X}; submitting {} ch",
              device_name ? device_name : "?", obtained_spec.channels, obtained_spec.freq,
              static_cast<uint32_t>(obtained_spec.format), static_cast<int>(sdl_device_channels_));

  if (!SDL_ResumeAudioDevice(sdl_device)) {
    REXAPU_ERROR("SDL_ResumeAudioDevice() failed: {}", SDL_GetError());
    return false;
  }

  return true;
}

void SDLAudioDriver::SubmitFrame(uint32_t frame_ptr) {
  const auto input_frame = memory_->TranslateVirtual<float*>(frame_ptr);
  float* output_frame;
  {
    std::unique_lock<std::mutex> guard(frames_mutex_);
    if (frames_unused_.empty()) {
      output_frame = new float[frame_samples_];
    } else {
      output_frame = frames_unused_.top();
      frames_unused_.pop();
    }
  }

  std::memcpy(output_frame, input_frame, frame_samples_ * sizeof(float));

  static uint32_t sdl_submit_count = 0;
  if (sdl_submit_count < 10) {
    REXAPU_DEBUG("SDLAudioDriver::SubmitFrame: frame_ptr={:08X} queued_count={}", frame_ptr,
                 frames_queued_.size() + 1);
    sdl_submit_count++;
  }

  {
    std::unique_lock<std::mutex> guard(frames_mutex_);
    frames_queued_.push(output_frame);
    PROFILE_BUFFER_QUEUE_DEPTH(static_cast<int64_t>(frames_queued_.size()));
  }
}

void SDLAudioDriver::Shutdown() {
  if (sdl_stream_) {
    SDL_DestroyAudioStream(sdl_stream_);
    sdl_stream_ = nullptr;
  }
  if (sdl_initialized_) {
    SDL_QuitSubSystem(SDL_INIT_AUDIO);
    sdl_initialized_ = false;
  }
  std::unique_lock<std::mutex> guard(frames_mutex_);
  while (!frames_unused_.empty()) {
    delete[] frames_unused_.top();
    frames_unused_.pop();
  }
  while (!frames_queued_.empty()) {
    delete[] frames_queued_.front();
    frames_queued_.pop();
  }
}

void SDLAudioDriver::SDLCallback(void* userdata, SDL_AudioStream* stream, int additional_amount,
                                 [[maybe_unused]] int total_amount) {
  SCOPE_profile_cpu_f("apu");
  if (!userdata || !stream) {
    REXAPU_ERROR("SDLAudioDriver::SDLCallback called with nullptr.");
    return;
  }
  const auto driver = static_cast<SDLAudioDriver*>(userdata);
  const int sample_count =
      static_cast<int>(channel_samples_ * std::max<uint8_t>(driver->sdl_device_channels_, 1));
  const int len = static_cast<int>(sizeof(float) * sample_count);
  float* data = SDL_stack_alloc(float, sample_count);
  if (!data) {
    REXAPU_ERROR("SDLAudioDriver::SDLCallback failed to allocate {} samples", sample_count);
    return;
  }
  // Snapshot once. A change mid-callback would split the frame across two mixes.
  const StereoFold fold = GetStereoFold();
  const SurroundMix mix = GetSurroundMix();
  const float gain = GetOutputGain();
  const double fold_gain_db = std::clamp(REXCVAR_GET(audio_stereo_fold_gain_db), -12.0, 12.0);
  const float fold_gain = static_cast<float>(std::pow(10.0, fold_gain_db / 20.0));
  while (additional_amount > 0) {
    static uint32_t sdl_callback_count = 0;
    std::unique_lock<std::mutex> guard(driver->frames_mutex_);
    if (driver->frames_queued_.empty()) {
      if (sdl_callback_count < 10) {
        REXAPU_DEBUG("SDLCallback: no frames queued (silence)");
        sdl_callback_count++;
      }
      std::memset(data, 0, len);
      // A host stream (host_stream.h) keeps playing through a guest underrun.
      if (!REXCVAR_GET(audio_mute)) {
        host_stream::MixInto(data, channel_samples_, driver->sdl_device_channels_, gain);
      }
      if (!SDL_PutAudioStreamData(stream, data, len)) {
        REXAPU_ERROR("SDL_PutAudioStreamData() failed while filling silence: {}", SDL_GetError());
        break;
      }
      g_frames_silent.fetch_add(1, std::memory_order_relaxed);
      additional_amount -= len;
    } else {
      auto buffer = driver->frames_queued_.front();
      driver->frames_queued_.pop();
      if (REXCVAR_GET(audio_channel_meter_log)) {
        MeterFrame(buffer, fold, gain);
      }
      if (REXCVAR_GET(audio_mute)) {
        std::memset(data, 0, len);
      } else {
        switch (driver->sdl_device_channels_) {
          case 2:
            if (fold_gain_db != 0.0) {
              conversion::sequential_6_BE_to_interleaved_2_LE_limited(data, buffer, channel_samples_,
                                                                      fold, gain * fold_gain);
            } else {
              conversion::sequential_6_BE_to_interleaved_2_LE(data, buffer, channel_samples_, fold,
                                                              gain);
            }
            break;
          case 6:
            conversion::sequential_6_BE_to_interleaved_6_LE(data, buffer, channel_samples_, mix,
                                                            gain);
            break;
          default:
            assert_unhandled_case(driver->sdl_device_channels_);
            break;
        }
        // A host stream over the guest's mix (host_stream.h), under the same output gain.
        host_stream::MixInto(data, channel_samples_, driver->sdl_device_channels_, gain);
      }
      if (!SDL_PutAudioStreamData(stream, data, len)) {
        REXAPU_ERROR("SDL_PutAudioStreamData() failed: {}", SDL_GetError());
        driver->frames_unused_.push(buffer);
        break;
      }
      driver->frames_unused_.push(buffer);
      g_frames_played.fetch_add(1, std::memory_order_relaxed);

      auto ret = driver->semaphore_->Release(1, nullptr);
      assert_true(ret);
      additional_amount -= len;
    }
  }
  SDL_stack_free(data);
}

}  // namespace rex::audio::sdl
