#pragma once

#include <string_view>

#include "scene.h"

namespace bvhview {

struct Rect {
    int x, y, width, height;

    bool contains(int px, int py) const {
        return px >= x && px < x + width && py >= y && py < y + height;
    }
};

struct Color {
    float r, g, b, a = 1.0f;
};

inline constexpr Color kHierarchyColor{0.42f, 0.76f, 0.98f, 0.63f};
inline constexpr Color kPassedColor{0.30f, 0.89f, 0.72f, 0.90f};
inline constexpr Color kCulledColor{0.47f, 0.54f, 0.65f, 0.56f};
inline constexpr Color kActiveColor{1.0f, 0.72f, 0.34f};
inline constexpr std::size_t kVisibleBoxLimit = 8192;

struct BitmapFont {
    unsigned int lists;
    int width;
    int ascent;
};

void beginOverlay(int width, int height);
void fillRect(const Rect& rect, Color color);
void outlineRect(const Rect& rect, Color color);
void drawText(const BitmapFont& font, int x, int y, std::string_view text, Color color);
void drawAxes(const CameraPose& pose, const BitmapFont& font, int x, int y);

class Viewport {
public:
    explicit Viewport(const Scene& scene);
    ~Viewport();
    Viewport(const Viewport&) = delete;
    Viewport& operator=(const Viewport&) = delete;

    void draw(const Rect& area, int windowHeight, const CameraPose& pose, const std::vector<const Box*>* hierarchy,
              bool xray, const RayTrace* trace, std::size_t step) const;

private:
    const Scene& scene_;
    unsigned int meshBuffer_ = 0;
    int vertexCount_ = 0;
};

}  // namespace bvhview
