/**
 * KeBugCheck / KeBugCheckEx: the title's own "stop" (the console's bug check screen).
 *
 * The stop line (code, its four parameters, the guest caller and a short guest stack walk) is always logged at
 * error level. A title may set a hook that runs before the break (for example to write a crash dump).
 */
#pragma once

#include <cstdint>

namespace rex::kernel::xboxkrnl {

// code, the four parameters, the guest return address (LR) of the call, and the guest stack walk as text
// (return addresses, newest first). Runs on the thread that called the bug check, before the break.
using BugCheckHook = void (*)(uint32_t code, const uint32_t params[4], uint32_t guest_lr, const char* guest_stack);

void SetBugCheckHook(BugCheckHook hook);

}  // namespace rex::kernel::xboxkrnl
