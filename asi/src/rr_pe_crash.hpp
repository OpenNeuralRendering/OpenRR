// SPDX-License-Identifier: MIT
// Adapted from mochi / DLSSNR-AMD (MIT, Copyright (c) 2026 mochizuki0323).
#pragma once

// Where a game died. A vectored handler (games replace the unhandled-exception
// filter with their own crash reporters, so that one is not enough) logs the
// first few fatal-looking exceptions with module + offset and an unwound stack,
// and writes one minidump beside the game's executable: openrr-amd-crash.dmp.
// First-chance: an exception the game later handles is logged too, which is
// why the count is small and the log says "exception", not "crash".
namespace openrr::pe {
void install_crash_watch(void* host_module);
void remove_crash_watch();
}
