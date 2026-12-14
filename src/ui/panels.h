// The two panels: controls (top left) and performance (top right).
#pragma once
#include "ui/ui.h"

namespace ui {

constexpr float kPanelsWidth = 860.f;  // both panels side by side at their default widths, unscaled

void drawPanels(Model& m);
// One line of context in the top-left corner while the panels are hidden.
void drawStatusLine(const Model& m);
// The shortcuts window, shown after toggleHelp() (F1 or the ? button).
void drawHelp();
void toggleHelp();

// Switches scene: restarts the simulation and resets the camera.
void setScene(Model& m, SceneId scene);
// "Sorted back to front", "Unsorted", "Order-independent (OIT)"
const char* transparencyLabel(Transparency t);
// Changes the UI zoom by delta (0 resets to 100%) and says so in a toast.
void zoomBy(float delta);

}  // namespace ui
