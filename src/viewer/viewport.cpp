#define GL_GLEXT_PROTOTYPES
#include <GL/gl.h>

#include "viewport.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace bvhview {
namespace {

void color(Color c) { glColor4f(c.r, c.g, c.b, c.a); }
void vertex(Vec3 p) { glVertex3d(p.x, p.y, p.z); }

void setOverlayProjection(int width, int height) {
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_LIGHTING);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, width, height, 0, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

void drawBackground(int width, int height) {
    setOverlayProjection(width, height);
    glBegin(GL_QUADS);
    color({0.071f, 0.094f, 0.129f});
    glVertex2i(0, 0);
    glVertex2i(width, 0);
    color({0.119f, 0.153f, 0.196f});
    glVertex2i(width, height);
    glVertex2i(0, height);
    glEnd();
}

void setPerspective(const CameraPose& pose, int width, int height) {
    const double near = 0.007;
    const double halfH = kViewHalfHeight * near;
    const double halfW = halfH * width / height;
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glFrustum(-halfW, halfW, -halfH, halfH, near, 256.0);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    // Set directional lights in eye space, then load the world-to-eye matrix.
    const GLfloat key[] = {-0.46f, 0.65f, 0.82f, 0.0f};
    const GLfloat fill[] = {0.7f, -0.28f, 0.54f, 0.0f};
    const GLfloat keyColor[] = {0.91f, 0.97f, 1.0f, 1.0f};
    const GLfloat fillColor[] = {0.21f, 0.25f, 0.29f, 1.0f};
    const GLfloat ambient[] = {0.36f, 0.40f, 0.46f, 1.0f};
    glLightfv(GL_LIGHT0, GL_POSITION, key);
    glLightfv(GL_LIGHT0, GL_DIFFUSE, keyColor);
    glLightfv(GL_LIGHT1, GL_POSITION, fill);
    glLightfv(GL_LIGHT1, GL_DIFFUSE, fillColor);
    glLightModelfv(GL_LIGHT_MODEL_AMBIENT, ambient);
    glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, GL_TRUE);

    const Vec3 r = pose.right, u = pose.up, z = pose.forward * -1.0;
    const GLdouble view[] = {
        r.x, u.x, z.x, 0,
        r.y, u.y, z.y, 0,
        r.z, u.z, z.z, 0,
        -dot(r, pose.eye), -dot(u, pose.eye), -dot(z, pose.eye), 1,
    };
    glLoadMatrixd(view);
}

void drawMesh(GLuint buffer, GLsizei vertices) {
    const GLfloat clay[] = {0.54f, 0.68f, 0.72f, 1.0f};
    glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE, clay);
    glEnable(GL_LIGHTING);
    glEnable(GL_LIGHT0);
    glEnable(GL_LIGHT1);
    glBindBuffer(GL_ARRAY_BUFFER, buffer);
    glEnableClientState(GL_VERTEX_ARRAY);
    glEnableClientState(GL_NORMAL_ARRAY);
    glVertexPointer(3, GL_FLOAT, sizeof(MeshVertex), nullptr);
    glNormalPointer(GL_FLOAT, sizeof(MeshVertex), reinterpret_cast<const void*>(offsetof(MeshVertex, normal)));
    glDrawArrays(GL_TRIANGLES, 0, vertices);
    glDisableClientState(GL_NORMAL_ARRAY);
    glDisableClientState(GL_VERTEX_ARRAY);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glDisable(GL_LIGHTING);
}

void drawGrid(const Scene& scene) {
    const double floor = scene.local(geometry::vec(scene.header().sceneBox.lo)).y - 0.045;
    constexpr double half = 2.1;
    glLineWidth(1.0f);
    glBegin(GL_LINES);
    for (int i = -14; i <= 14; ++i) {
        const float alpha = 0.20f * (1.0f - std::abs(i) / 15.0f);
        color({0.38f, 0.50f, 0.63f, alpha});
        const double p = i * 0.15;
        vertex({p, floor, -half});
        vertex({p, floor, half});
        vertex({-half, floor, p});
        vertex({half, floor, p});
    }
    glEnd();
}

// Emit one axis-aligned box inside an active GL_LINES batch.
void boxEdges(const Scene& scene, const Box& box) {
    const Vec3 lo = scene.local(geometry::vec(box.lo));
    const Vec3 hi = scene.local(geometry::vec(box.hi));
    auto corner = [&](int i) {
        return Vec3{i & 1 ? hi.x : lo.x, i & 2 ? hi.y : lo.y, i & 4 ? hi.z : lo.z};
    };
    for (int axis = 1; axis <= 4; axis *= 2) {
        for (int start = 0; start < 8; ++start) {
            if (start & axis) continue;
            vertex(corner(start));
            vertex(corner(start | axis));
        }
    }
}

void drawHierarchy(const Scene& scene, const std::vector<const Box*>& boxes) {
    const std::size_t visible = std::min(boxes.size(), kVisibleBoxLimit);
    glLineWidth(1.0f);
    color(kHierarchyColor);
    glBegin(GL_LINES);
    for (std::size_t i = 0; i < visible; ++i) boxEdges(scene, *boxes[i]);
    glEnd();
}

void drawTraceBoxes(const Scene& scene, const RayTrace& trace, std::size_t step) {
    const Visit& active = trace.visits[step];
    const auto children = scene.childTests(trace, active);
    glLineWidth(1.0f);
    color({0.40f, 0.65f, 0.83f, 0.23f});
    glBegin(GL_LINES);
    const std::size_t historyStart = step - std::min<std::size_t>(step, 96);
    for (std::size_t i = historyStart; i < step; ++i) boxEdges(scene, *trace.visits[i].bounds);
    for (const ChildTest& child : children) {
        color(child.passed ? kPassedColor : kCulledColor);
        boxEdges(scene, *child.bounds);
    }
    glEnd();

    glLineWidth(2.0f);
    color(kActiveColor);
    glBegin(GL_LINES);
    boxEdges(scene, *active.bounds);
    glEnd();
}

void drawRay(const Scene& scene, const RayTrace& trace, std::size_t step) {
    const auto endpoints = scene.raySegment(trace);
    color({1.0f, 0.67f, 0.25f, 0.96f});
    glLineWidth(2.4f);
    glBegin(GL_LINES);
    vertex(endpoints[0]);
    vertex(endpoints[1]);
    glEnd();
    glPointSize(5.0f);
    glBegin(GL_POINTS);
    vertex(endpoints[0]);
    if (step < trace.visits.size()) vertex(scene.pointOnRay(trace.ray, trace.visits[step].entry));
    glEnd();
    if (trace.hit.triId != UINT32_MAX) {
        color({1.0f, 0.98f, 0.76f});
        glPointSize(8.0f);
        glBegin(GL_POINTS);
        vertex(endpoints[1]);
        glEnd();
    }
}

}  // namespace

void beginOverlay(int width, int height) {
    glViewport(0, 0, width, height);
    setOverlayProjection(width, height);
}

void fillRect(const Rect& rect, Color c) {
    color(c);
    glRecti(rect.x, rect.y, rect.x + rect.width, rect.y + rect.height);
}

void outlineRect(const Rect& rect, Color c) {
    glLineWidth(1.0f);
    color(c);
    glBegin(GL_LINE_LOOP);
    glVertex2i(rect.x, rect.y);
    glVertex2i(rect.x + rect.width, rect.y);
    glVertex2i(rect.x + rect.width, rect.y + rect.height);
    glVertex2i(rect.x, rect.y + rect.height);
    glEnd();
}

void drawText(const BitmapFont& font, int x, int y, std::string_view value, Color c) {
    if (!font.lists || value.empty()) return;
    color(c);
    glRasterPos2i(x, y + font.ascent);
    glListBase(font.lists);
    glCallLists(GLsizei(value.size()), GL_UNSIGNED_BYTE, value.data());
}

void drawAxes(const CameraPose& pose, const BitmapFont& font, int x, int y) {
    constexpr Vec3 axes[] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    constexpr Color colors[] = {{1.0f, 0.52f, 0.52f}, {0.50f, 0.88f, 0.61f}, {0.50f, 0.73f, 1.0f}};
    constexpr std::string_view names[] = {"X", "Y", "Z"};
    glLineWidth(2.0f);
    for (int i = 0; i < 3; ++i) {
        const double px = x + 26.0 * dot(axes[i], pose.right);
        const double py = y - 26.0 * dot(axes[i], pose.up);
        color(colors[i]);
        glBegin(GL_LINES);
        glVertex2i(x, y);
        glVertex2d(px, py);
        glEnd();
        drawText(font, int(px) + 3, int(py) - 15, names[i], colors[i]);
    }
}

Viewport::Viewport(const Scene& scene) : scene_(scene) {
    const auto vertices = scene.mesh();
    if (vertices.size() > std::size_t(std::numeric_limits<GLsizei>::max())) {
        throw std::runtime_error("tree has too many vertices for the viewport");
    }
    glGenBuffers(1, &meshBuffer_);
    glBindBuffer(GL_ARRAY_BUFFER, meshBuffer_);
    glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(vertices.size() * sizeof(MeshVertex)), vertices.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    if (glGetError() != GL_NO_ERROR) {
        glDeleteBuffers(1, &meshBuffer_);
        throw std::runtime_error("could not upload the mesh to OpenGL");
    }
    vertexCount_ = GLsizei(vertices.size());
}

Viewport::~Viewport() { glDeleteBuffers(1, &meshBuffer_); }

void Viewport::draw(const Rect& area, int windowHeight, const CameraPose& pose, const std::vector<const Box*>* hierarchy,
                    bool xray, const RayTrace* trace, std::size_t step) const {
    const int bottom = windowHeight - area.y - area.height;
    glViewport(area.x, bottom, area.width, area.height);
    glScissor(area.x, bottom, area.width, area.height);
    glEnable(GL_SCISSOR_TEST);
    glDepthMask(GL_TRUE);
    glClear(GL_DEPTH_BUFFER_BIT);
    drawBackground(area.width, area.height);
    setPerspective(pose, area.width, area.height);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_LINE_SMOOTH);
    drawMesh(meshBuffer_, vertexCount_);
    glDepthMask(GL_FALSE);
    drawGrid(scene_);
    if (xray) glDisable(GL_DEPTH_TEST);
    if (hierarchy) drawHierarchy(scene_, *hierarchy);
    if (trace) {
        if (step < trace->visits.size()) drawTraceBoxes(scene_, *trace, step);
        drawRay(scene_, *trace, step);
    }
    glDepthMask(GL_TRUE);
    glDisable(GL_LINE_SMOOTH);
    glDisable(GL_SCISSOR_TEST);
}

}  // namespace bvhview
