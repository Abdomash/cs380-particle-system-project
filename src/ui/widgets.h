// Reusable controls built on Dear ImGui, styled by theme.h.
#pragma once
#include <string>

namespace ui {

// Muted section title with a rule after it.
void sectionHeader(const char* title);
// On the current line, moves the cursor so an item `width` wide ends at the right edge.
void alignRight(float width);

// Two-column property grid: muted labels left, full-width widgets right.
//   if (beginProps("id")) { prop("Label"); ImGui::SliderFloat(...); ...; ImGui::EndTable(); }
bool beginProps(const char* id);
void prop(const char* label, const char* tooltip = nullptr);

// Equal-width buttons with one selected; becomes a combo box when the labels
// don't fit. Returns true on change.
bool segmented(const char* id, int* value, const char* const* names, int count);
// On/off switch. Returns true on change.
bool toggle(const char* id, bool* value);

enum class Icon { Minus, Plus, ChevronDown, ChevronRight, Help };
// Small round button showing an icon, for title bars.
bool iconButton(const char* id, Icon icon, const char* tooltip);

// A keyboard key drawn as a keycap.
void keycap(const char* label);
float keycapWidth(const char* label);
float keycapFaceHeight();

// 1048576 -> "1,048,576"
std::string withThousands(int n);

}  // namespace ui
