#include <GL/glx.h>
#include <X11/Xutil.h>
#include <X11/cursorfont.h>
#include <X11/keysym.h>
#include <poll.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "viewport.h"

namespace {

using namespace bvhview;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

constexpr int kStartWidth = 1240;
constexpr int kStartHeight = 760;
constexpr int kPanelWidth = 294;
constexpr int kPaneGap = 4;
constexpr int kBuilderHeaderHeight = 72;
constexpr int kPaneHeaderHeight = 110;
constexpr auto kStepInterval = 250ms;

constexpr Color kPanel{0.083f, 0.104f, 0.139f};
constexpr Color kBorder{0.21f, 0.26f, 0.33f};
constexpr Color kText{0.92f, 0.95f, 0.98f};
constexpr Color kMuted{0.64f, 0.71f, 0.79f};

class DesktopWindow {
public:
    DesktopWindow() = default;
    DesktopWindow(const DesktopWindow&) = delete;
    DesktopWindow& operator=(const DesktopWindow&) = delete;

    ~DesktopWindow() {
        if (!display) return;
        if (context_) {
            if (glXGetCurrentContext() == context_) {
                if (font.lists) glDeleteLists(font.lists, 128);
                if (heading.lists) glDeleteLists(heading.lists, 128);
                if (titleFont.lists) glDeleteLists(titleFont.lists, 128);
                glXMakeCurrent(display, None, nullptr);
            }
            glXDestroyContext(display, context_);
        }
        if (crosshair_) XFreeCursor(display, crosshair_);
        if (id) XDestroyWindow(display, id);
        if (colormap_) XFreeColormap(display, colormap_);
        XCloseDisplay(display);
    }

    void open(const std::string& title, bool comparing) {
        display = XOpenDisplay(nullptr);
        if (!display) throw std::runtime_error("cannot open the X display. Run bvhview in your Linux desktop session");

        int attributes[] = {GLX_RGBA, GLX_DOUBLEBUFFER, GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8, GLX_BLUE_SIZE, 8,
                            GLX_DEPTH_SIZE, 24, None};
        XVisualInfo* visual = glXChooseVisual(display, DefaultScreen(display), attributes);
        if (!visual) throw std::runtime_error("the desktop has no compatible OpenGL visual");

        const Window root = RootWindow(display, visual->screen);
        if (comparing) {
            width = std::clamp(DisplayWidth(display, visual->screen) - 80, 780, 1480);
            height = std::clamp(DisplayHeight(display, visual->screen) - 100, 660, 900);
        }
        colormap_ = XCreateColormap(display, root, visual->visual, AllocNone);
        XSetWindowAttributes config{};
        config.colormap = colormap_;
        config.event_mask = ExposureMask | StructureNotifyMask | KeyPressMask | ButtonPressMask |
                            ButtonReleaseMask | PointerMotionMask | LeaveWindowMask | FocusChangeMask;
        id = XCreateWindow(display, root, 0, 0, width, height, 0, visual->depth, InputOutput,
                           visual->visual, CWColormap | CWEventMask, &config);
        context_ = glXCreateContext(display, visual, nullptr, True);
        XFree(visual);
        if (!context_ || !glXMakeCurrent(display, id, context_)) {
            throw std::runtime_error("could not create the desktop OpenGL context");
        }

        XStoreName(display, id, title.c_str());
        close = XInternAtom(display, "WM_DELETE_WINDOW", False);
        XSetWMProtocols(display, id, &close, 1);
        XSizeHints hints{};
        hints.flags = PMinSize;
        hints.min_width = 780;
        hints.min_height = 660;
        XSetWMNormalHints(display, id, &hints);
        crosshair_ = XCreateFontCursor(display, XC_crosshair);

        font = loadFont("8x13");
        heading = loadFont("9x15bold");
        titleFont = loadFont("12x24", "9x15bold");
    }

    void show() const { XMapWindow(display, id); }

    void setPicking(bool picking) const {
        if (picking) XDefineCursor(display, id, crosshair_);
        else XUndefineCursor(display, id);
    }

    Display* display = nullptr;
    Window id = 0;
    Atom close = 0;
    BitmapFont font{}, heading{}, titleFont{};
    int width = kStartWidth, height = kStartHeight;

private:
    GLXContext context_ = nullptr;
    Colormap colormap_ = 0;
    Cursor crosshair_ = 0;

    BitmapFont loadFont(const char* name, const char* fallback = nullptr) const {
        XFontStruct* source = XLoadQueryFont(display, name);
        if (!source && fallback) source = XLoadQueryFont(display, fallback);
        if (!source) source = XLoadQueryFont(display, "fixed");
        if (!source) throw std::runtime_error("the desktop has no X11 bitmap font for viewer labels");
        const GLuint lists = glGenLists(128);
        if (lists) glXUseXFont(source->fid, 32, 95, int(lists + 32));
        const BitmapFont result{lists, source->max_bounds.width, source->ascent};
        XFreeFont(display, source);
        if (!lists) throw std::runtime_error("could not allocate viewer label glyphs");
        return result;
    }
};

enum class Action {
    DepthDown, DepthUp, Hierarchy, Xray, Pick, Clear, Previous, Play, Next, SavedPrevious, SavedNext
};

struct Button {
    Rect rect;
    Action action;
    std::string_view text;
    bool enabled = true;
    bool active = false;
};

std::string fitLabel(std::string text, const BitmapFont& font, int pixels) {
    for (char& c : text) {
        if (static_cast<unsigned char>(c) < 32 || static_cast<unsigned char>(c) > 126) c = '?';
    }
    const std::size_t limit = std::size_t(std::max(0, pixels / std::max(1, font.width)));
    if (text.size() > limit && limit >= 3) text = text.substr(0, limit - 3) + "...";
    return text.substr(0, limit);
}

struct TreeInput {
    std::string name;
    TreeFile tree;
};

Box combinedBounds(const std::vector<TreeInput>& trees) {
    Box bounds = trees.front().tree.header().sceneBox;
    for (const TreeInput& input : trees) {
        const Box& box = input.tree.header().sceneBox;
        for (int axis = 0; axis < 3; ++axis) {
            bounds.lo[axis] = std::min(bounds.lo[axis], box.lo[axis]);
            bounds.hi[axis] = std::max(bounds.hi[axis], box.hi[axis]);
        }
    }
    return bounds;
}

struct Pane {
    Pane(const TreeInput& input, const Box& bounds) : name(input.name), scene(input.tree, bounds), viewport(scene) {}

    std::string name;
    Scene scene;
    Viewport viewport;
    std::optional<RayTrace> trace;
};

struct BuilderLabel {
    std::string_view name;
    std::string_view description;
    Color color;
};

BuilderLabel builderLabel(const TreeHeader& header) {
    switch (static_cast<TreeKind>(header.treeKind)) {
        case TreeKind::BinarySah: return {"SAH2", "Binary surface-area build", {0.53f, 0.76f, 1.0f}};
        case TreeKind::SahCollapse: return {"SAH4", "Surface-area cost", {0.78f, 0.69f, 1.0f}};
        case TreeKind::MsahCostCollapse: return {"MSAH4", "Memory-sector cost", {1.0f, 0.68f, 0.80f}};
        case TreeKind::MemoryAware: return {"Mem4", "Cache-aware sector cost", {0.55f, 0.94f, 0.67f}};
        case TreeKind::Test: return {"Test tree", "", kText};
    }
    return {"BVH", "", kText};
}

std::string visitLocation(const Visit& visit) {
    return refIsLeaf(visit.ref) ? "Leaf sector " + std::to_string(refLeafSector(visit.ref))
                                : "Node " + std::to_string(refNode(visit.ref));
}

std::string finishedLabel(std::size_t visits) {
    return "Finished after " + std::to_string(visits) + (visits == 1 ? " visit" : " visits");
}

bool didHit(const RayTrace& trace) { return trace.hit.triId != UINT32_MAX; }

class ViewerApp {
public:
    ViewerApp(DesktopWindow& window, const std::vector<TreeInput>& trees, const std::vector<Ray>& savedRays)
        : window_(window), savedRays_(savedRays), width_(window.width), height_(window.height),
          columns_(int(std::ceil(std::sqrt(double(trees.size()))))),
          rows_(int((trees.size() + columns_ - 1) / columns_)) {
        const Box bounds = combinedBounds(trees);
        panes_.reserve(trees.size());
        for (const TreeInput& tree : trees) {
            panes_.push_back(std::make_unique<Pane>(tree, bounds));
            maxDepth_ = std::max(maxDepth_, panes_.back()->scene.maxDepth());
        }
        depth_ = std::min<std::size_t>(2, maxDepth_);
        camera_.frame(aspect());
        if (!savedRays_.empty()) selectSaved(0);
    }

    void run() {
        window_.show();
        while (running_) {
            while (running_ && XPending(window_.display)) {
                XEvent next;
                XNextEvent(window_.display, &next);
                handle(next);
            }
            if (!running_) break;
            if (playing_ && Clock::now() >= nextStep_) {
                const auto count = maxVisits();
                if (step_ < count) ++step_;
                playing_ = step_ < count;
                nextStep_ = Clock::now() + kStepInterval;
                dirty_ = true;
            }
            const Rect area = modelArea(0);
            if (dirty_ && area.width > 0 && area.height > 0) draw();
            dirty_ = false;

            if (XPending(window_.display)) continue;
            const int timeout = playing_ ? int(std::max(0ms, std::chrono::ceil<std::chrono::milliseconds>(
                nextStep_ - Clock::now())).count()) : -1;
            pollfd connection{ConnectionNumber(window_.display), POLLIN, 0};
            if (poll(&connection, 1, timeout) < 0 && errno != EINTR) {
                throw std::runtime_error("desktop event polling failed");
            }
        }
    }

private:
    DesktopWindow& window_;
    const std::vector<Ray>& savedRays_;
    std::vector<std::unique_ptr<Pane>> panes_;
    OrbitCamera camera_;
    std::optional<std::size_t> savedIndex_;
    std::string rayError_;
    std::size_t maxDepth_ = 0, depth_ = 0, step_ = 0;
    int width_, height_;
    const int columns_, rows_;
    int mouseX_ = -1, mouseY_ = -1;
    unsigned int drag_ = 0;
    bool dragPan_ = false;
    bool showHierarchy_ = true, xray_ = true, picking_ = false, playing_ = false;
    bool running_ = true, dirty_ = true;
    Clock::time_point nextStep_{};

    int viewWidth() const { return width_ - kPanelWidth; }
    bool comparing() const { return panes_.size() > 1; }
    Rect tile(std::size_t index) const {
        const int gap = comparing() ? kPaneGap : 0;
        const int width = std::max(0, (viewWidth() - (columns_ - 1) * gap) / columns_);
        const int height = std::max(0, (height_ - (rows_ - 1) * gap) / rows_);
        return {int(index % columns_) * (width + gap), int(index / columns_) * (height + gap), width, height};
    }
    Rect modelArea(std::size_t index) const {
        Rect area = tile(index);
        const int header = comparing() ? std::min(kPaneHeaderHeight, area.height / 3) : 0;
        area.y += header;
        area.height -= header;
        return area;
    }
    double aspect() const {
        const Rect area = modelArea(0);
        return double(std::max(1, area.width)) / std::max(1, area.height);
    }
    int left() const { return viewWidth() + 18; }
    bool hasTrace() const { return panes_.front()->trace.has_value(); }
    // The playback position equal to the longest trace length shows completion.
    std::size_t maxVisits() const {
        std::size_t longest = 0;
        for (const auto& pane : panes_) {
            if (pane->trace) longest = std::max(longest, pane->trace->visits.size());
        }
        return longest;
    }
    const std::vector<const Box*>* hierarchy(const Pane& pane) const {
        return depth_ <= pane.scene.maxDepth() ? &pane.scene.boxes(depth_) : nullptr;
    }
    std::size_t paneStep(const RayTrace& trace) const {
        return trace.visits.empty() ? 0 : std::min(step_, trace.visits.size() - 1);
    }

    std::vector<Button> buttons() const {
        const int x = left();
        const auto count = maxVisits();
        std::vector<Button> controls{
            {{x, 143, 34, 30}, Action::DepthDown, "-", depth_ > 0},
            {{x + 224, 143, 34, 30}, Action::DepthUp, "+", depth_ < maxDepth_},
            {{x, 184, 124, 30}, Action::Hierarchy, "Show hierarchy", true, showHierarchy_},
            {{x + 134, 184, 124, 30}, Action::Xray, "X-ray overlay", true, xray_},
            {{x, 290, 158, 32}, Action::Pick, picking_ ? "Picking ray" : "Pick ray", true, picking_},
            {{x + 168, 290, 90, 32}, Action::Clear, "Clear", hasTrace() || picking_ || !rayError_.empty()},
            {{x, 360, 78, 32}, Action::Previous, "Prev", step_ > 0},
            {{x + 88, 360, 82, 32}, Action::Play, playing_ ? "Pause" : "Play", count > 0, playing_},
            {{x + 180, 360, 78, 32}, Action::Next, "Next", step_ < count},
        };
        if (!savedRays_.empty()) {
            controls.push_back({{x, 480, 124, 30}, Action::SavedPrevious, "Prev saved ray",
                                !savedIndex_ || *savedIndex_ > 0});
            controls.push_back({{x + 134, 480, 124, 30}, Action::SavedNext, "Next saved ray",
                                !savedIndex_ || *savedIndex_ + 1 < savedRays_.size()});
        }
        return controls;
    }

    void drawButton(const Button& button) const {
        constexpr Color normal{0.12f, 0.16f, 0.21f};
        constexpr Color hover{0.19f, 0.25f, 0.32f};
        constexpr Color selected{0.13f, 0.31f, 0.36f};
        const bool over = button.enabled && button.rect.contains(mouseX_, mouseY_);
        const Color background = button.active ? selected : over ? hover : normal;
        fillRect(button.rect, background);
        outlineRect(button.rect, button.active ? Color{0.30f, 0.60f, 0.64f} : kBorder);
        const int x = button.rect.x + (button.rect.width - int(button.text.size()) * window_.font.width) / 2;
        const int y = button.rect.y + (button.rect.height - window_.font.ascent) / 2 - 2;
        drawText(window_.font, x, y, button.text, button.enabled ? kText : Color{0.43f, 0.49f, 0.55f});
    }

    void line(int y) const { fillRect({left(), y, kPanelWidth - 36, 1}, kBorder); }

    void label(int y, std::string text, Color color = kMuted) const {
        drawText(window_.font, left(), y, fitLabel(std::move(text), window_.font, kPanelWidth - 36), color);
    }

    void legend(int x, int y, Color swatch, std::string_view text) const {
        fillRect({x, y + 4, 10, 7}, swatch);
        drawText(window_.font, x + 16, y, text, kMuted);
    }

    void drawBuilderHeader(const Pane& pane, const Rect& area) const {
        if (area.height < 22) return;
        const TreeHeader& header = pane.scene.header();
        const BuilderLabel builder = builderLabel(header);
        const int x = area.x + 12;
        const int available = area.width - 24;
        const bool compact = area.height < 35;
        const BitmapFont& title = compact ? window_.heading : window_.titleFont;
        const std::string width = std::to_string(header.width) + "-wide";
        const int widthLabel = int(width.size()) * window_.font.width;
        fillRect({area.x, area.y, 3, area.height}, builder.color);
        drawText(title, x, area.y + (compact ? 4 : 7), fitLabel(std::string(builder.name), title, available),
                 builder.color);
        if (available >= int(builder.name.size()) * title.width + widthLabel + 12) {
            drawText(window_.font, x + available - widthLabel, area.y + (compact ? 5 : 14), width, kText);
        }
        if (area.height >= 52) {
            drawText(window_.font, x, area.y + 35,
                     fitLabel(std::string(builder.description), window_.font, available), kText);
        }
        if (area.height >= 69) {
            drawText(window_.font, x, area.y + 53, fitLabel(pane.name, window_.font, available), kMuted);
        }
    }

    void drawPaneHeader(const Pane& pane, const Rect& frame, int height) const {
        fillRect({frame.x, frame.y, frame.width, height}, kPanel);
        drawBuilderHeader(pane, {frame.x, frame.y, frame.width, std::min(height, kBuilderHeaderHeight)});
        if (height < kBuilderHeaderHeight + 16) return;
        const int x = frame.x + 12;
        const int available = frame.width - 24;
        const int statsY = frame.y + kBuilderHeaderHeight + 3;
        fillRect({x, statsY - 4, std::max(0, available), 1}, kBorder);
        const RayTrace* trace = pane.trace ? &*pane.trace : nullptr;
        const auto* boxes = hierarchy(pane);
        const std::string stats = trace ? std::to_string(trace->nodes) + " nodes / " +
                                std::to_string(trace->visits.size() - trace->nodes) + " leaves / " +
                                std::to_string(trace->triangles) + " tri tests"
            : std::to_string(boxes ? boxes->size() : 0) + " boxes at depth " + std::to_string(depth_);
        drawText(window_.font, x, statsY, fitLabel(stats, window_.font, available), kMuted);
        if (!trace || height < kBuilderHeaderHeight + 34) return;

        const std::string hit = didHit(*trace) ? "Hit " + std::to_string(trace->hit.triId) : "Miss";
        const int hitWidth = int(hit.size()) * window_.font.width;
        std::string step;
        if (trace->visits.empty()) {
            step = "Ray missed scene bounds";
        } else if (step_ >= trace->visits.size()) {
            step = finishedLabel(trace->visits.size());
        } else {
            step = "Step " + std::to_string(step_ + 1) + " / " + std::to_string(trace->visits.size()) +
                   "   " + visitLocation(trace->visits[step_]);
        }
        const int stepY = statsY + 18;
        drawText(window_.font, x, stepY, fitLabel(step, window_.font, available - hitWidth - 12), kText);
        if (available >= hitWidth) {
            drawText(window_.font, x + available - hitWidth, stepY, hit, didHit(*trace) ? kActiveColor : kMuted);
        }
    }

    void drawTraceDetails() const {
        const auto& first = panes_.front()->trace;
        const auto count = maxVisits();
        if (picking_) {
            label(335, "Click a viewport to cast", kActiveColor);
        } else if (!rayError_.empty()) {
            label(335, rayError_, kActiveColor);
        } else if (!first) {
            label(335, comparing() ? "Right-click any pane to cast" : "Right-click to cast a ray");
        } else if (comparing()) {
            const auto hits = std::count_if(panes_.begin(), panes_.end(),
                                            [](const auto& pane) { return didHit(*pane->trace); });
            label(335, "Hit in " + std::to_string(hits) + " of " + std::to_string(panes_.size()) + " trees", kActiveColor);
        } else if (didHit(*first)) {
            label(335, "Hit triangle " + std::to_string(first->hit.triId), kActiveColor);
        } else {
            label(335, count ? "No triangle hit" : "Ray missed the scene bounds");
        }

        if (!count) return;
        label(403, step_ == count ? finishedLabel(count) :
                   "Step " + std::to_string(step_ + 1) + " / " + std::to_string(count), kText);
        if (comparing()) return;
        const Visit& visit = first->visits[paneStep(*first)];
        label(423, visitLocation(visit) + " / " + std::to_string(visit.count) + (refIsLeaf(visit.ref) ? " tris" : " boxes"));
        label(442, std::to_string(first->nodes) + " nodes / " +
                       std::to_string(count - first->nodes) + " leaves visited");
        label(461, std::to_string(first->triangles) + " triangle tests total");
    }

    void drawPanel() const {
        fillRect({viewWidth(), 0, kPanelWidth, height_}, kPanel);
        fillRect({viewWidth(), 0, 1, height_}, kBorder);
        const Pane& first = *panes_.front();
        if (comparing()) {
            drawText(window_.heading, left(), 26, "BVH comparison", kText);
            label(52, std::to_string(panes_.size()) + " trees / linked camera");
        } else {
            const TreeHeader& header = first.scene.header();
            drawBuilderHeader(first, {viewWidth(), 0, kPanelWidth, kBuilderHeaderHeight});
            label(79, std::to_string(header.triCount) + " tris / " + std::to_string(header.nodeCount) + " nodes");
        }
        line(103);
        drawText(window_.heading, left(), 121, "Bounding boxes", kText);
        const std::string depth = "Depth " + std::to_string(depth_) + " / " + std::to_string(maxDepth_);
        drawText(window_.font, left() + (kPanelWidth - 36 - int(depth.size()) * window_.font.width) / 2,
                 151, depth, kText);
        std::size_t boxCount = 0, visibleCount = 0;
        for (const auto& pane : panes_) {
            if (const auto* boxes = hierarchy(*pane)) {
                boxCount += boxes->size();
                visibleCount += std::min(boxes->size(), kVisibleBoxLimit);
            }
        }
        const std::string visible = visibleCount < boxCount ? std::to_string(visibleCount) + " of " : "";
        label(225, visible + std::to_string(boxCount) + (comparing() ? " boxes across panes" : " boxes at this depth"));
        line(250);
        drawText(window_.heading, left(), 267, "Ray traversal", kText);
        drawTraceDetails();
        if (!savedRays_.empty()) {
            label(520, savedIndex_ ? "Saved ray " + std::to_string(*savedIndex_ + 1) + " / " +
                         std::to_string(savedRays_.size()) : std::to_string(savedRays_.size()) + " saved rays loaded");
        }
        for (const Button& button : buttons()) drawButton(button);

        legend(left(), height_ - 116, kActiveColor, "Active visit");
        legend(left() + 134, height_ - 116, kPassedColor, "Child passed");
        legend(left(), height_ - 95, kCulledColor, "Child rejected");
        legend(left() + 134, height_ - 95, kHierarchyColor, "Hierarchy");
        line(height_ - 73);
        label(height_ - 62, "Drag orbit / Shift+drag pan");
        label(height_ - 42, "Scroll zoom / F frame scene");
        label(height_ - 22, "Right-click cast / Space play");
    }

    void draw() const {
        const CameraPose view = camera_.pose();
        glClearColor(kBorder.r, kBorder.g, kBorder.b, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        for (std::size_t i = 0; i < panes_.size(); ++i) {
            const Pane& pane = *panes_[i];
            const RayTrace* trace = pane.trace ? &*pane.trace : nullptr;
            pane.viewport.draw(modelArea(i), height_, view, showHierarchy_ ? hierarchy(pane) : nullptr,
                               xray_, trace, trace ? paneStep(*trace) : 0);
        }
        beginOverlay(width_, height_);
        if (comparing()) {
            for (std::size_t i = 0; i < panes_.size(); ++i) {
                const Rect frame = tile(i);
                drawPaneHeader(*panes_[i], frame, modelArea(i).y - frame.y);
            }
        }
        drawAxes(view, window_.font, 49, height_ - 44);
        if (picking_ && !comparing()) {
            fillRect({16, 16, 282, 32}, kPanel);
            outlineRect({16, 16, 282, 32}, kBorder);
            drawText(window_.font, 28, 25, "Click in the viewport to cast", kText);
        }
        drawPanel();
        glXSwapBuffers(window_.display, window_.id);
    }

    void setPicking(bool picking) {
        picking_ = picking;
        window_.setPicking(picking);
    }

    void clearTrace() {
        for (auto& pane : panes_) pane->trace.reset();
        savedIndex_.reset();
        rayError_.clear();
        playing_ = false;
        step_ = 0;
        if (picking_) setPicking(false);
    }

    void traceRay(const Ray& ray) {
        // Publish all results together so every pane represents the same ray.
        std::vector<RayTrace> traces;
        traces.reserve(panes_.size());
        for (auto& pane : panes_) traces.push_back(pane->scene.trace(ray));
        for (std::size_t i = 0; i < panes_.size(); ++i) panes_[i]->trace.emplace(std::move(traces[i]));
    }

    void selectSaved(std::size_t index) {
        clearTrace();
        savedIndex_ = index;
        try {
            traceRay(savedRays_[index]);
        } catch (const std::runtime_error& error) {
            rayError_ = error.what();
        }
    }

    void pickRay(std::size_t pane, const Rect& area, int x, int y) {
        clearTrace();
        const double screenX = 2.0 * (x - area.x + 0.5) / area.width - 1.0;
        const double screenY = 1.0 - 2.0 * (y - area.y + 0.5) / area.height;
        try {
            const Ray ray = panes_[pane]->scene.cameraRay(camera_.pose(), screenX, screenY,
                                                         double(area.width) / area.height);
            traceRay(ray);
        } catch (const std::runtime_error& error) {
            rayError_ = error.what();
        }
    }

    void activate(Action action) {
        switch (action) {
            case Action::DepthDown: if (depth_ > 0) --depth_; break;
            case Action::DepthUp: if (depth_ < maxDepth_) ++depth_; break;
            case Action::Hierarchy: showHierarchy_ = !showHierarchy_; break;
            case Action::Xray: xray_ = !xray_; break;
            case Action::Pick: setPicking(!picking_); break;
            case Action::Clear: clearTrace(); break;
            case Action::Previous:
                playing_ = false;
                if (step_ > 0) --step_;
                break;
            case Action::Next:
                playing_ = false;
                if (step_ < maxVisits()) ++step_;
                break;
            case Action::Play:
                if (const auto count = maxVisits(); count > 0) {
                    playing_ = !playing_;
                    if (playing_ && step_ == count) step_ = 0;
                    nextStep_ = Clock::now() + kStepInterval;
                }
                break;
            case Action::SavedPrevious:
                if (savedIndex_ && *savedIndex_ > 0) selectSaved(*savedIndex_ - 1);
                else if (!savedIndex_ && !savedRays_.empty()) selectSaved(savedRays_.size() - 1);
                break;
            case Action::SavedNext:
                if (savedIndex_ && *savedIndex_ + 1 < savedRays_.size()) selectSaved(*savedIndex_ + 1);
                else if (!savedIndex_ && !savedRays_.empty()) selectSaved(0);
                break;
        }
        dirty_ = true;
    }

    void press(const XButtonEvent& button) {
        mouseX_ = button.x;
        mouseY_ = button.y;
        if (button.x >= viewWidth()) {
            if (button.button == Button1) {
                for (const Button& control : buttons()) {
                    if (control.enabled && control.rect.contains(button.x, button.y)) {
                        activate(control.action);
                        break;
                    }
                }
            }
        } else {
            for (std::size_t i = 0; i < panes_.size(); ++i) {
                const Rect area = modelArea(i);
                if (!area.contains(button.x, button.y)) continue;
                if (button.button == Button3 || (button.button == Button1 && picking_)) {
                    pickRay(i, area, button.x, button.y);
                } else if (button.button == Button4 || button.button == Button5) {
                    camera_.zoom(button.button == Button4 ? 1 : -1);
                } else if (button.button == Button1 || button.button == Button2) {
                    drag_ = button.button;
                    dragPan_ = drag_ == Button2 || (button.state & ShiftMask);
                }
                break;
            }
        }
        dirty_ = true;
    }

    void move(const XMotionEvent& motion) {
        const int viewHeight = modelArea(0).height;
        if (drag_ && viewHeight > 0) {
            const int dx = motion.x - mouseX_, dy = motion.y - mouseY_;
            if (dragPan_) camera_.pan(dx, dy, viewHeight);
            else camera_.rotate(dx, dy);
        }
        if (drag_ || mouseX_ >= viewWidth() || motion.x >= viewWidth()) dirty_ = true;
        mouseX_ = motion.x;
        mouseY_ = motion.y;
    }

    void key(KeySym key) {
        switch (key) {
            case XK_f: camera_.frame(aspect()); dirty_ = true; break;
            case XK_Up: activate(Action::DepthUp); break;
            case XK_Down: activate(Action::DepthDown); break;
            case XK_h: activate(Action::Hierarchy); break;
            case XK_x: activate(Action::Xray); break;
            case XK_r: activate(Action::Pick); break;
            case XK_Left: activate(Action::Previous); break;
            case XK_Right: activate(Action::Next); break;
            case XK_space: activate(Action::Play); break;
            case XK_Page_Up: activate(Action::SavedPrevious); break;
            case XK_Page_Down: activate(Action::SavedNext); break;
            case XK_Escape: activate(Action::Clear); break;
            case XK_q: running_ = false; break;
        }
    }

    void handle(XEvent& event) {
        switch (event.type) {
            case Expose: dirty_ = true; break;
            case ConfigureNotify:
                width_ = event.xconfigure.width;
                height_ = event.xconfigure.height;
                dirty_ = true;
                break;
            case KeyPress: key(XLookupKeysym(&event.xkey, 0)); break;
            case ButtonPress: press(event.xbutton); break;
            case ButtonRelease: if (event.xbutton.button == drag_) drag_ = 0; break;
            case MotionNotify: move(event.xmotion); break;
            case FocusOut: drag_ = 0; break;
            case LeaveNotify: if (!drag_) { mouseX_ = -1; dirty_ = true; } break;
            case ClientMessage: if (Atom(event.xclient.data.l[0]) == window_.close) running_ = false; break;
            case DestroyNotify: window_.id = 0; running_ = false; break;
        }
    }
};

void usage(FILE* stream, const char* program) {
    std::fprintf(stream, "Usage: %s <tree.bvh> [<tree.bvh> ...] [--rays <workload.rays>]\n"
                         "  Multiple trees share one camera, ray, and playback control.\n"
                         "  Drag to orbit, Shift+drag or middle-drag to pan, and scroll to zoom.\n"
                         "  Right-click to cast a ray. Use arrows to inspect its visits and Space to play.\n",
                 program);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        usage(stdout, argv[0]);
        return EXIT_SUCCESS;
    }
    if (argc == 1) {
        usage(stderr, argv[0]);
        return EXIT_FAILURE;
    }
    try {
        std::vector<std::string> treePaths;
        std::optional<std::string> rayPath;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            if (arg == "--rays") {
                if (rayPath || i + 1 == argc || std::string_view(argv[i + 1]).substr(0, 2) == "--") {
                    throw std::invalid_argument("--rays expects one ray file");
                }
                rayPath = argv[++i];
            } else if (!arg.empty() && arg.front() == '-') {
                throw std::invalid_argument("unknown option " + std::string(arg));
            } else {
                treePaths.emplace_back(arg);
            }
        }
        if (treePaths.empty()) throw std::invalid_argument("provide at least one .bvh file");

        std::vector<TreeInput> trees;
        trees.reserve(treePaths.size());
        std::string error;
        for (const std::string& path : treePaths) {
            TreeInput& input = trees.emplace_back(TreeInput{std::filesystem::path(path).filename().string(), {}});
            if (!readTree(path, input.tree, error)) throw std::runtime_error(path + ": " + error);
        }
        std::vector<Ray> rays;
        if (rayPath) {
            RayHeader header;
            if (!readRays(*rayPath, header, rays, error)) throw std::runtime_error(*rayPath + ": " + error);
        }
        const bool comparing = trees.size() > 1;
        DesktopWindow window;
        window.open(comparing ? "BVH Viewer - Compare" : "BVH Viewer - " + trees.front().name, comparing);
        ViewerApp app(window, trees, rays);
        app.run();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "bvhview: %s\n", error.what());
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
