// What differs between machines: which GPU to use, where files can be written,
// and how a failure reaches the user.
#pragma once
#include <string>

// Prints the message and exits. A double-clicked program on Windows also
// shows it in a message box, so it does not just vanish.
[[noreturn]] void fatalError(const std::string& message);

// Selects the first CUDA device this build supports. Exits with a readable
// message if there is none.
void requireGpu();

// Creates `name` in the working directory, or in <home>/CS380-Particles if the
// working directory is read-only (Program Files, a network share), and returns
// its path. Returns "" if neither can be written.
std::string writableDir(const std::string& name);
