// Renderer3D.h
// -----------------------------------------------------------------------------
// Step 4b: DRAW the hand in 3D, from any angle, with our own tiny renderer.
//
// "Rendering" means turning 3D shapes into a flat picture. Games hand that job
// to the graphics card (OpenGL, Metal). We do it ourselves on the CPU, with
// OpenCV only holding the picture, so every step is code you can read:
//
//   1. BUILD the shapes: the hand becomes a few thousand small triangles
//      (a ball on every joint, a tube along every bone, a slab for the palm).
//      A pile of triangles like that is called a MESH.
//   2. MOVE every corner into the viewer's EYE coordinates: a turn and a shift
//      so that the eye sits at (0, 0, 0) and looks straight down +z.
//   3. PROJECT: far things look smaller. Same pinhole rule as the webcam:
//      screen x = cx + f * x / z.
//   4. FILL each triangle pixel by pixel. A DEPTH BUFFER (or "z-buffer")
//      remembers how near the nearest thing drawn at each pixel is, so a
//      finger behind the palm stays hidden whatever order we draw in.
//   5. SHADE: a pixel is brighter the more its surface faces the light.
//
// You look at the room from a VIEWER that circles ("orbits") a point in front
// of the webcam. Drag with the mouse to circle around; +/- to move closer.
// -----------------------------------------------------------------------------
#pragma once

#include "HandInRoom.h"  // HandInRoom, WebcamLens

#include <opencv2/core.hpp>

#include <array>
#include <optional>
#include <vector>

// One flat triangle in 3D (metres, room coordinates).
struct Triangle {
    std::array<cv::Vec3f, 3> corners;
    // The NORMAL at each corner: an arrow of length 1 pointing straight out
    // of the surface. Lighting needs it ("which way does this bit face?").
    // On a ball it points away from the ball's centre.
    std::array<cv::Vec3f, 3> normals;
    cv::Vec3b colour;  // Blue, Green, Red, each 0-255
};

// A mesh is just a list of triangles.
using Mesh = std::vector<Triangle>;

class Renderer3D {
public:
    // panelSize: how big the finished 3D picture is, in pixels.
    explicit Renderer3D(cv::Size panelSize);

    // Draw the room (floor, webcam) and the hand, if there is one.
    // `lens` is used to draw the webcam's view cone and to match its zoom.
    cv::Mat render(const std::optional<HandInRoom>& hand, const WebcamLens& lens);

    // Mouse and keyboard. x and y are measured from the panel's top-left
    // corner. `event` and `flags` come straight from OpenCV's mouse callback.
    void handleMouse(int event, int x, int y, int flags);
    bool handleKey(int key);  // true if the key was one of ours

    // Jump to a viewing angle (degrees) and distance (metres).
    void setView(float yawDegrees, float pitchDegrees, float distance);
    void resetView();          // back to the starting angle
    void lookThroughWebcam();  // stand where the webcam is: should match the picture
    void setSolidLook(bool solid);  // true = solid hand, false = balls and sticks

private:
    void setUpEye(const WebcamLens& lens);
    cv::Vec3f toEye(const cv::Vec3f& roomPoint) const;
    cv::Point2f toScreen(const cv::Vec3f& eyePoint) const;

    // The two drawing tools everything else is made of.
    //   lit:       shade with the light (false = one flat colour)
    //   depthTest: hide the parts behind things already drawn, and record
    //              this triangle's depth (false = just paint over)
    void fillTriangle(const Triangle& triangle, bool lit, bool depthTest);
    void drawLine(cv::Vec3f from, cv::Vec3f to, const cv::Vec3b& colour, bool depthTest);

    void drawBackground();
    void drawFloor();
    void drawShadow(const Mesh& handMesh);
    void drawWebcam(const WebcamLens& lens);
    void drawCaptions(cv::Mat& panel, const std::optional<HandInRoom>& hand) const;

    cv::Size panelSize_;
    cv::Mat colour_;  // the picture being drawn (bigger than the panel, see kSupersample)
    cv::Mat depth_;   // per pixel: 1 / distance of the nearest thing drawn (0 = nothing yet)

    // Where the viewer is: two angles around the orbit centre, and how far.
    //   yaw   = how far round to the side (0 = behind the webcam, looking out)
    //   pitch = how far up, looking down (0 = level)
    float yawDegrees_ = 0.0f;
    float pitchDegrees_ = 0.0f;
    float distance_ = 0.0f;

    bool autoSpin_ = false;   // A: keep circling slowly
    bool solidLook_ = true;   // M: solid hand, or balls and sticks
    bool dragging_ = false;   // is the left mouse button held down?
    cv::Point lastMouse_;

    // Worked out by setUpEye() at the start of every frame.
    cv::Vec3f eye_;            // where the viewer stands (room coordinates)
    cv::Matx33f roomToEye_;    // the turn from room directions to eye directions
    float focal_ = 0.0f;       // f for the 3D picture, in its pixels
    cv::Point2f screenCentre_;
};
