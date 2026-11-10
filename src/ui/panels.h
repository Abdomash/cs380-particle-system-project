// The two panels: controls (top left) and performance (top right).
#pragma once
#include "ui/ui.h"

namespace ui {

constexpr float kPanelsWidth = 860.f;  // both panels side by side at their default widths, unscaled

void drawPanels(Model& m);
// Changes the UI zoom by delta (0 resets to 100%) and says so in a toast.
void zoomBy(float delta);

}  // namespace ui
