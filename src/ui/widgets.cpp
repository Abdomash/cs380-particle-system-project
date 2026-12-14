#include "ui/widgets.h"

#include <imgui.h>

#include <algorithm>

#include "ui/theme.h"

namespace ui {
namespace {

constexpr float kLabelWidth = 104.f;  // property grid label column, unscaled
constexpr float kKeycapDepth = 2.f;   // height of the keycap's bottom edge, unscaled

ImU32 color(const ImVec4& c) { return ImGui::GetColorU32(c); }

}  // namespace

void sectionHeader(const char* title) {
    ImGui::Dummy(ImVec2(0, 2 * scale()));
    ImGui::PushStyleColor(ImGuiCol_Text, kMuted);
    ImGui::SeparatorText(title);
    ImGui::PopStyleColor();
}

void alignRight(float width) {
    ImGui::SameLine();
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.f, ImGui::GetContentRegionAvail().x - width));
}

bool beginProps(const char* id) {
    if (!ImGui::BeginTable(id, 2, ImGuiTableFlags_SizingFixedFit)) return false;
    ImGui::TableSetupColumn("label", ImGuiTableColumnFlags_WidthFixed, kLabelWidth * scale());
    ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch);
    return true;
}

void prop(const char* label, const char* tooltip) {
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(kMuted, "%s", label);
    if (tooltip && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tooltip);
    ImGui::TableSetColumnIndex(1);
    ImGui::SetNextItemWidth(-FLT_MIN);
}

bool segmented(const char* id, int* value, const char* const* names, int count) {
    ImGui::PushID(id);
    float s = scale(), gap = 4 * s;
    float width = (ImGui::GetContentRegionAvail().x - gap * (count - 1)) / count;
    float needed = 0;
    for (int i = 0; i < count; ++i) needed = std::max(needed, ImGui::CalcTextSize(names[i]).x + 8 * s);

    bool changed = false;
    if (width < needed) {
        ImGui::SetNextItemWidth(-FLT_MIN);
        changed = ImGui::Combo("##combo", value, names, count);
    } else {
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(2 * s, ImGui::GetStyle().FramePadding.y));
        for (int i = 0; i < count; ++i) {
            bool selected = *value == i;
            if (selected) {
                ImGui::PushStyleColor(ImGuiCol_Button, withAlpha(kAccent, 0.85f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, withAlpha(kAccent, 0.95f));
                ImGui::PushStyleColor(ImGuiCol_ButtonActive, kAccent);
                ImGui::PushStyleColor(ImGuiCol_Text, rgb(0x0B0D12));
            }
            if (i > 0) ImGui::SameLine(0, gap);
            if (ImGui::Button(names[i], ImVec2(width, 0)) && !selected) {
                *value = i;
                changed = true;
            }
            if (selected) ImGui::PopStyleColor(4);
        }
        ImGui::PopStyleVar();
    }
    ImGui::PopID();
    return changed;
}

bool toggle(const char* id, bool* value) {
    float frame = ImGui::GetFrameHeight(), h = frame * 0.8f, w = h * 1.8f;
    ImVec2 p = ImGui::GetCursorScreenPos();
    p.y += (frame - h) * 0.5f;
    bool changed = ImGui::InvisibleButton(id, ImVec2(w, frame));
    if (changed) *value = !*value;
    bool hovered = ImGui::IsItemHovered();

    ImVec4 track = *value ? (hovered ? kAccentHover : kAccent) : (hovered ? rgb(0x343B4A) : kSurfaceHover);
    float knobX = *value ? p.x + w - h * 0.5f : p.x + h * 0.5f;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), color(track), h * 0.5f);
    dl->AddCircleFilled(ImVec2(knobX, p.y + h * 0.5f), h * 0.5f - 2.5f * scale(), IM_COL32(245, 247, 250, 255));
    return changed;
}

bool iconButton(const char* id, Icon icon, const char* tooltip) {
    float h = ImGui::GetFrameHeight();
    ImVec2 p = ImGui::GetCursorScreenPos();
    bool pressed = ImGui::InvisibleButton(id, ImVec2(h, h));
    bool hovered = ImGui::IsItemHovered();
    if (hovered) ImGui::SetTooltip("%s", tooltip);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 c(p.x + h * 0.5f, p.y + h * 0.5f);
    if (hovered) dl->AddCircleFilled(c, h * 0.5f, color(kSurfaceHover));
    ImU32 col = color(hovered ? kText : kMuted);
    float r = h * 0.18f, thickness = 2.f * scale();
    switch (icon) {
        case Icon::Plus:
            dl->AddLine(ImVec2(c.x, c.y - r), ImVec2(c.x, c.y + r), col, thickness);
            [[fallthrough]];
        case Icon::Minus:
            dl->AddLine(ImVec2(c.x - r, c.y), ImVec2(c.x + r, c.y), col, thickness);
            break;
        case Icon::ChevronDown: {
            ImVec2 pts[3] = {{c.x - r, c.y - r * 0.5f}, {c.x, c.y + r * 0.5f}, {c.x + r, c.y - r * 0.5f}};
            dl->AddPolyline(pts, 3, col, 0, thickness);
            break;
        }
        case Icon::ChevronRight: {
            ImVec2 pts[3] = {{c.x - r * 0.5f, c.y - r}, {c.x + r * 0.5f, c.y}, {c.x - r * 0.5f, c.y + r}};
            dl->AddPolyline(pts, 3, col, 0, thickness);
            break;
        }
        case Icon::Help: {
            ImVec2 q = ImGui::CalcTextSize("?");
            dl->AddCircle(c, r * 1.7f, col, 0, thickness * 0.75f);
            dl->AddText(ImVec2(c.x - q.x * 0.5f, c.y - q.y * 0.5f), col, "?");
            break;
        }
    }
    return pressed;
}

float keycapWidth(const char* label) {
    return std::max(ImGui::CalcTextSize(label).x + 16 * scale(), ImGui::GetFrameHeight());
}

float keycapFaceHeight() { return ImGui::GetFrameHeight() - kKeycapDepth * scale(); }

void keycap(const char* label) {
    float s = scale(), depth = kKeycapDepth * s, round = 5 * s;
    float w = keycapWidth(label), h = keycapFaceHeight();
    ImVec2 text = ImGui::CalcTextSize(label);
    ImVec2 p = ImGui::GetCursorScreenPos();
    ImVec2 face(p.x + w, p.y + h);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(ImVec2(p.x, p.y + depth), ImVec2(face.x, face.y + depth), color(rgb(0x0A0C10)), round);
    dl->AddRectFilled(p, face, color(kBorder), round);
    dl->AddRect(p, face, color(rgb(0x3D4452)), round, 0, s);
    dl->AddText(ImVec2(p.x + (w - text.x) * 0.5f, p.y + (h - text.y) * 0.5f), color(kText), label);
    ImGui::Dummy(ImVec2(w, h + depth));
}

std::string withThousands(int n) {
    std::string digits = std::to_string(n), out;
    for (size_t i = 0; i < digits.size(); ++i) {
        if (i > 0 && (digits.size() - i) % 3 == 0) out += ',';
        out += digits[i];
    }
    return out;
}

}  // namespace ui
