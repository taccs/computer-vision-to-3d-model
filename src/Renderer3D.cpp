// Renderer3D.cpp
// -----------------------------------------------------------------------------
// HOW the 3D view is drawn. Read it in this order:
//
//   - the settings at the top (sizes, colours, the light)
//   - BUILDING THE HAND: addSphere, addTube, addPalm -> buildHandMesh
//   - THE VIEWER: setUpEye, toEye, toScreen (the camera maths)
//   - THE TWO DRAWING TOOLS: fillTriangle (with the depth buffer) and drawLine
//   - render(): the order everything is drawn in, every frame
//   - the mouse and keys at the bottom
//
// Everything 3D is in metres, in ROOM coordinates: the webcam's point of view
// (x right, y DOWN, z out of the screen toward you), webcam at (0, 0, 0).
// -----------------------------------------------------------------------------
#include "Renderer3D.h"

#include <opencv2/highgui.hpp>  // the EVENT_... mouse names
#include <opencv2/imgproc.hpp>  // resize, putText, LineIterator

#include <algorithm>  // std::min, std::max
#include <cmath>      // std::sin, std::cos, std::pow, std::floor, std::ceil
#include <string>

namespace {

constexpr float kPi = 3.14159265f;
float radians(float degrees) { return degrees * kPi / 180.0f; }

// --- The room ----------------------------------------------------------------
// The point the viewer circles around: 25 cm straight out from the webcam,
// between the webcam and where your hand usually is, so both fit in view.
const cv::Vec3f kOrbitCentre(0.0f, 0.0f, 0.25f);

// A floor 30 cm below the webcam (y points DOWN, so +0.30 is below), 1 m wide,
// reaching 1.2 m out from the webcam, with a line every 10 cm.
constexpr float kFloorY = 0.30f;
constexpr int kFloorCellsAcross = 10;
constexpr int kFloorCellsOut = 12;
constexpr float kFloorCell = 0.10f;

// The webcam's view cone is drawn this far out (metres).
constexpr float kViewConeLength = 0.8f;

// --- The viewer ----------------------------------------------------------------
constexpr float kStartYaw = 55.0f;        // degrees round to the side
constexpr float kStartPitch = 22.0f;      // degrees up, looking down
constexpr float kStartDistance = 1.0f;    // metres from the orbit centre
// Pitch stays above -10 degrees so the viewer never goes under the floor
// (we draw the floor without depth, so from below it would look wrong).
constexpr float kMinPitch = -10.0f, kMaxPitch = 85.0f;
constexpr float kMinDistance = 0.15f, kMaxDistance = 1.6f;
constexpr float kDragDegreesPerPixel = 0.5f;
constexpr float kSpinDegreesPerFrame = 0.6f;

// Nothing closer to the eye than this (metres) is drawn. Dividing by a z near
// 0 sends points off to infinity, and z < 0 is behind you.
constexpr float kNearPlane = 0.01f;

// Draw everything twice as big, then shrink it: the shrinking averages each
// 2x2 block of pixels, which smooths the jagged edges ("supersampling").
// Try 1 (faster, jaggier) or 3 (slower, smoother).
constexpr int kSupersample = 2;

// --- Light -----------------------------------------------------------------------
// The direction TOWARD the light, in EYE coordinates (it moves with the viewer,
// like a lamp on your head, so the hand is lit from every angle): a little to
// the left (-x), above (-y), and behind you (-z).
const cv::Vec3f kTowardLight = cv::normalize(cv::Vec3f(-0.4f, -0.7f, -0.6f));
constexpr float kAmbient = 0.28f;    // light that reaches even the shady side
constexpr float kShininess = 40.0f;  // bigger = smaller, sharper highlight
constexpr float kHighlight = 0.30f;  // how bright the highlight is

// --- Colours (Blue, Green, Red) ------------------------------------------------
const cv::Vec3b kSkyTop(40, 31, 25);
const cv::Vec3b kSkyBottom(20, 16, 14);
const cv::Vec3b kFloorColour(52, 46, 41);
const cv::Vec3b kGridColour(84, 76, 68);
const cv::Vec3b kShadowColour(32, 28, 25);
const cv::Vec3b kWebcamColour(235, 235, 235);
const cv::Vec3b kViewConeColour(115, 104, 92);
const cv::Vec3b kClay(150, 182, 226);  // the solid hand: a warm clay colour
const cv::Scalar kTextColour(235, 235, 235);
const cv::Scalar kHintColour(170, 160, 150);

// --- Hand sizes (metres) -------------------------------------------------------
// Solid look: how thick the hand is at each joint (the radius of its ball).
// Fingers get thinner toward the tips.
const float kSolidJointRadius[kNumHandJoints] = {
    0.0120f,                                // 0  wrist
    0.0120f, 0.0105f, 0.0095f, 0.0085f,     // 1-4   thumb
    0.0120f, 0.0092f, 0.0082f, 0.0074f,     // 5-8   index
    0.0120f, 0.0095f, 0.0085f, 0.0076f,     // 9-12  middle
    0.0120f, 0.0090f, 0.0080f, 0.0072f,     // 13-16 ring
    0.0120f, 0.0080f, 0.0072f, 0.0066f,     // 17-20 pinky
};
// The palm is a slab this thick on each side of its middle (2.4 cm in all).
constexpr float kPalmHalfThickness = 0.012f;
// How much the palm's normals lean outward at its edge (0 = a flat plate).
constexpr float kPalmPuffiness = 0.6f;
// The palm's outline, going round: wrist, thumb base, then the 4 knuckles.
constexpr std::array<int, 6> kPalmOutline = {0, 1, 5, 9, 13, 17};

// Skeleton look: small balls and thin sticks.
constexpr float kBallRadius = 0.006f;
constexpr float kStickRadius = 0.0025f;

// How round the balls and tubes are: more = smoother, but more triangles.
constexpr int kRoundSteps = 14;   // steps around
constexpr int kBallRings = 8;     // steps from top to bottom of a ball

cv::Vec3b toVec3b(const cv::Scalar& colour) {
    return cv::Vec3b(static_cast<uchar>(colour[0]), static_cast<uchar>(colour[1]),
                     static_cast<uchar>(colour[2]));
}

bool isPalmJoint(int joint) {
    return std::find(kPalmOutline.begin(), kPalmOutline.end(), joint) != kPalmOutline.end();
}

// ================================================================================
// BUILDING THE HAND
// ================================================================================

void addTriangle(Mesh& mesh, const cv::Vec3f& a, const cv::Vec3f& b, const cv::Vec3f& c,
                 const cv::Vec3f& normalA, const cv::Vec3f& normalB,
                 const cv::Vec3f& normalC, const cv::Vec3b& colour) {
    Triangle triangle;
    triangle.corners = {a, b, c};
    triangle.normals = {normalA, normalB, normalC};
    triangle.colour = colour;
    mesh.push_back(triangle);
}

// A ball, like a globe: rings of latitude from the top to the bottom, steps of
// longitude around. Each little patch between two rings and two steps is a
// four-cornered piece, split into two triangles.
void addSphere(Mesh& mesh, const cv::Vec3f& centre, float radius, const cv::Vec3b& colour) {
    // A point on a ball of radius 1 around (0, 0, 0). On a ball, that point
    // IS also the normal: it points straight out from the centre.
    auto onBall = [](int ring, int step) {
        const float down = kPi * ring / kBallRings;          // 0 = top, pi = bottom
        const float around = 2.0f * kPi * step / kRoundSteps;
        return cv::Vec3f(std::sin(down) * std::cos(around), std::cos(down),
                         std::sin(down) * std::sin(around));
    };
    for (int ring = 0; ring < kBallRings; ++ring) {
        for (int step = 0; step < kRoundSteps; ++step) {
            const cv::Vec3f a = onBall(ring, step);
            const cv::Vec3f b = onBall(ring + 1, step);
            const cv::Vec3f c = onBall(ring + 1, step + 1);
            const cv::Vec3f d = onBall(ring, step + 1);
            // Scale up to the real radius and move to the real centre.
            addTriangle(mesh, centre + radius * a, centre + radius * b, centre + radius * c,
                        a, b, c, colour);
            addTriangle(mesh, centre + radius * a, centre + radius * c, centre + radius * d,
                        a, c, d, colour);
        }
    }
}

// A tube from `start` to `end` that can get thinner along the way (a cone with
// its tip cut off). The balls on the joints close its open ends.
void addTube(Mesh& mesh, const cv::Vec3f& start, const cv::Vec3f& end, float startRadius,
             float endRadius, const cv::Vec3b& colour) {
    const cv::Vec3f bone = end - start;
    const float length = static_cast<float>(cv::norm(bone));
    if (length < 1e-6f) {
        return;  // two joints on top of each other: nothing to draw
    }
    const cv::Vec3f along = bone / length;  // length-1 arrow along the bone

    // Two more length-1 arrows, at right angles to the bone and to each other.
    // Going round the tube = mixing them with cos and sin.
    // The CROSS product of two arrows gives an arrow at right angles to both.
    // `helper` is any arrow that isn't parallel to the bone.
    const cv::Vec3f helper = (std::abs(along[0]) < 0.9f) ? cv::Vec3f(1, 0, 0) : cv::Vec3f(0, 1, 0);
    const cv::Vec3f side1 = cv::normalize(along.cross(helper));
    const cv::Vec3f side2 = along.cross(side1);

    // A tube that gets thinner has a slightly sloped surface, so its normals
    // lean a little toward the thin end.
    const float slope = (startRadius - endRadius) / length;

    for (int step = 0; step < kRoundSteps; ++step) {
        const float angle1 = 2.0f * kPi * step / kRoundSteps;
        const float angle2 = 2.0f * kPi * (step + 1) / kRoundSteps;
        const cv::Vec3f out1 = std::cos(angle1) * side1 + std::sin(angle1) * side2;
        const cv::Vec3f out2 = std::cos(angle2) * side1 + std::sin(angle2) * side2;
        const cv::Vec3f normal1 = cv::normalize(out1 + slope * along);
        const cv::Vec3f normal2 = cv::normalize(out2 + slope * along);

        const cv::Vec3f a = start + startRadius * out1;
        const cv::Vec3f b = end + endRadius * out1;
        const cv::Vec3f c = end + endRadius * out2;
        const cv::Vec3f d = start + startRadius * out2;
        addTriangle(mesh, a, b, c, normal1, normal1, normal2, colour);
        addTriangle(mesh, a, c, d, normal1, normal2, normal2, colour);
    }
}

// The palm: a slab. A flat top and a flat bottom, each a fan of triangles from
// the palm's middle out to its outline, and a tube round the edge so the rim
// is rounded instead of sharp.
void addPalm(Mesh& mesh, const HandInRoom& hand, const cv::Vec3b& colour) {
    std::array<cv::Vec3f, kPalmOutline.size()> outline;
    cv::Vec3f middle(0, 0, 0);
    for (size_t k = 0; k < kPalmOutline.size(); ++k) {
        outline[k] = hand.joints[kPalmOutline[k]];
        middle += outline[k];
    }
    middle /= static_cast<float>(kPalmOutline.size());

    // Which way the palm faces: at right angles to two lines across it
    // (wrist -> index knuckle and wrist -> pinky knuckle).
    const cv::Vec3f& wrist = hand.joints[0];
    const cv::Vec3f facing =
        cv::normalize((hand.joints[5] - wrist).cross(hand.joints[17] - wrist));
    const cv::Vec3f lift = kPalmHalfThickness * facing;

    // A TRICK: the slab's faces are flat, but normals are only used for
    // lighting, so we can bend them. In the middle they point straight out;
    // at the outline they lean outward a little. The light then falls off
    // toward the edges and the flat slab looks puffy, like a real palm.
    auto pillowNormal = [&](const cv::Vec3f& corner, const cv::Vec3f& up) {
        const cv::Vec3f outward = cv::normalize(corner - middle);
        return cv::Vec3f(cv::normalize(up + kPalmPuffiness * outward));
    };

    for (size_t k = 0; k < outline.size(); ++k) {
        const cv::Vec3f& a = outline[k];
        const cv::Vec3f& b = outline[(k + 1) % outline.size()];  // % wraps round to the start
        addTriangle(mesh, middle + lift, a + lift, b + lift, facing,
                    pillowNormal(a, facing), pillowNormal(b, facing), colour);
        addTriangle(mesh, middle - lift, a - lift, b - lift, -facing,
                    pillowNormal(a, -facing), pillowNormal(b, -facing), colour);
        addTube(mesh, a, b, kPalmHalfThickness, kPalmHalfThickness, colour);
    }
}

Mesh buildHandMesh(const HandInRoom& hand, bool solidLook) {
    Mesh mesh;
    mesh.reserve(8000);  // room for about this many triangles, so the list grows less often
    const auto& joint = hand.joints;

    if (solidLook) {
        for (int i = 0; i < kNumHandJoints; ++i) {
            addSphere(mesh, joint[i], kSolidJointRadius[i], kClay);
        }
        for (const auto& bone : kHandBones) {
            const int from = bone.first;
            const int to = bone.second;
            // Bones with both ends on the palm's outline are inside or along
            // the palm slab, which covers them already.
            if (isPalmJoint(from) && isPalmJoint(to)) {
                continue;
            }
            addTube(mesh, joint[from], joint[to], kSolidJointRadius[from],
                    kSolidJointRadius[to], kClay);
        }
        addPalm(mesh, hand, kClay);
    } else {
        // Like the 2D skeleton: each bone in the colour of its outer joint.
        for (const auto& bone : kHandBones) {
            const int from = bone.first;
            const int to = bone.second;
            addTube(mesh, joint[from], joint[to], kStickRadius, kStickRadius,
                    toVec3b(jointColour(to)));
        }
        for (int i = 0; i < kNumHandJoints; ++i) {
            addSphere(mesh, joint[i], kBallRadius, toVec3b(jointColour(i)));
        }
    }
    return mesh;
}

// ================================================================================
// SHADING: how bright one pixel of a surface is
// ================================================================================
//   normal:   which way the surface faces there (eye coordinates)
//   viewRay:  the direction from the eye through this pixel
cv::Vec3b shade(const cv::Vec3b& baseColour, cv::Vec3f normal, cv::Vec3f viewRay) {
    const float normalLength = static_cast<float>(cv::norm(normal));
    if (normalLength < 1e-6f) {
        return baseColour * kAmbient;
    }
    normal /= normalLength;  // blending three normals shortens them: stretch back to length 1
    viewRay = cv::normalize(viewRay);

    // If the surface faces away from us (the back of the palm slab seen
    // through... or a thin edge), flip it so it is lit like the side we see.
    if (normal.dot(viewRay) > 0) {
        normal = -normal;
    }

    // DIFFUSE ("Lambert") light: the DOT product of two length-1 arrows is 1
    // when they point the same way, 0 at right angles, negative when opposite.
    // So "how much the surface faces the light" is just a dot product.
    const float diffuse = std::max(0.0f, normal.dot(kTowardLight));

    // HIGHLIGHT ("Blinn-Phong"): the shiny spot where the light would bounce
    // straight into your eye. `halfway` is the arrow halfway between "toward
    // the light" and "toward the eye"; the closer the normal is to it, the
    // brighter. Raising to a big power makes the spot small.
    const cv::Vec3f halfway = cv::normalize(kTowardLight - viewRay);
    const float highlight =
        std::pow(std::max(0.0f, normal.dot(halfway)), kShininess) * kHighlight;

    const float brightness = kAmbient + (1.0f - kAmbient) * diffuse;
    cv::Vec3b out;
    for (int channel = 0; channel < 3; ++channel) {
        // saturate_cast clamps to 0..255 instead of wrapping around.
        out[channel] = cv::saturate_cast<uchar>(baseColour[channel] * brightness + 255.0f * highlight);
    }
    return out;
}

// The "edge function": positive if point (px, py) is on the left of the line
// from a to b, negative on the right, 0 on it. (It is also twice the area of
// the triangle a, b, p.) Three of these tell us if a pixel is inside a triangle.
float edge(const cv::Point2f& a, const cv::Point2f& b, float px, float py) {
    return (b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x);
}

}  // namespace

// ================================================================================
// THE VIEWER
// ================================================================================

Renderer3D::Renderer3D(cv::Size panelSize) : panelSize_(panelSize) {
    resetView();
}

void Renderer3D::setView(float yawDegrees, float pitchDegrees, float distance) {
    yawDegrees_ = yawDegrees;
    pitchDegrees_ = std::max(kMinPitch, std::min(pitchDegrees, kMaxPitch));
    distance_ = std::max(kMinDistance, std::min(distance, kMaxDistance));
}

void Renderer3D::setSolidLook(bool solid) {
    solidLook_ = solid;
}

void Renderer3D::resetView() {
    setView(kStartYaw, kStartPitch, kStartDistance);
}

void Renderer3D::lookThroughWebcam() {
    // The orbit centre is straight out from the webcam, so standing at
    // angle 0, 0 at exactly that distance puts the eye ON the webcam.
    autoSpin_ = false;
    setView(0.0f, 0.0f, kOrbitCentre[2]);
}

void Renderer3D::setUpEye(const WebcamLens& lens) {
    const float yaw = radians(yawDegrees_);
    const float pitch = radians(pitchDegrees_);

    // The direction the viewer looks in. At yaw = pitch = 0 it is +z: the
    // same way the webcam looks. Yaw swings it round to the right, pitch
    // tips it down (+y is down).
    const cv::Vec3f forward(std::sin(yaw) * std::cos(pitch), std::sin(pitch),
                            std::cos(yaw) * std::cos(pitch));

    // Stand `distance_` back from the orbit centre, looking at it.
    eye_ = kOrbitCentre - distance_ * forward;

    // The eye's own right and down arrows. Right is at right angles to
    // "room down" and "forward" (a cross product); the eye's down is at right
    // angles to forward and right.
    const cv::Vec3f roomDown(0, 1, 0);
    const cv::Vec3f right = cv::normalize(roomDown.cross(forward));
    const cv::Vec3f down = forward.cross(right);

    // A ROTATION MATRIX: its rows are the eye's right, down and forward
    // arrows. Multiplying a room direction by it gives the same direction in
    // eye coordinates: x = how much it points right, y = down, z = forward.
    roomToEye_ = cv::Matx33f(right[0], right[1], right[2],
                             down[0], down[1], down[2],
                             forward[0], forward[1], forward[2]);

    // Zoom: copy the webcam's, scaled to our picture's height. Then the
    // "C" view (eye on the webcam) shows the hand the same size as the photo.
    const int bigHeight = panelSize_.height * kSupersample;
    const int bigWidth = panelSize_.width * kSupersample;
    focal_ = lens.focalPixels * static_cast<float>(bigHeight) / lens.frameSize.height;
    screenCentre_ = cv::Point2f(bigWidth / 2.0f, bigHeight / 2.0f);
}

// Step 2 of rendering: room coordinates -> eye coordinates.
// First shift so the eye is at (0, 0, 0), then turn.
cv::Vec3f Renderer3D::toEye(const cv::Vec3f& roomPoint) const {
    return roomToEye_ * (roomPoint - eye_);
}

// Step 3: eye coordinates -> a pixel on our (big) picture. The pinhole rule.
cv::Point2f Renderer3D::toScreen(const cv::Vec3f& eyePoint) const {
    return cv::Point2f(screenCentre_.x + focal_ * eyePoint[0] / eyePoint[2],
                       screenCentre_.y + focal_ * eyePoint[1] / eyePoint[2]);
}

// ================================================================================
// THE TWO DRAWING TOOLS
// ================================================================================

void Renderer3D::fillTriangle(const Triangle& triangle, bool lit, bool depthTest) {
    // Steps 2 and 3 for the three corners.
    cv::Point2f screen[3];  // where each corner lands on the picture
    float inverseDepth[3];  // 1 / z of each corner (why 1/z: see below)
    cv::Vec3f normal[3];    // each corner's normal, turned into eye coordinates
    for (int k = 0; k < 3; ++k) {
        const cv::Vec3f eye = toEye(triangle.corners[k]);
        if (eye[2] < kNearPlane) {
            return;  // a corner is behind us (or touching our nose): skip it all
        }
        screen[k] = toScreen(eye);
        inverseDepth[k] = 1.0f / eye[2];
        normal[k] = roomToEye_ * triangle.normals[k];  // normals only turn, never shift
    }

    // Twice the triangle's area on screen. Its sign says which way round the
    // corners go (clockwise or not). Zero = the triangle is seen edge-on.
    const float area = edge(screen[0], screen[1], screen[2].x, screen[2].y);
    if (std::abs(area) < 1e-6f) {
        return;
    }

    // Only look at pixels inside the triangle's bounding box, and only those
    // on the picture.
    const float left = std::min({screen[0].x, screen[1].x, screen[2].x});
    const float right = std::max({screen[0].x, screen[1].x, screen[2].x});
    const float top = std::min({screen[0].y, screen[1].y, screen[2].y});
    const float bottom = std::max({screen[0].y, screen[1].y, screen[2].y});
    const int xStart = std::max(0, static_cast<int>(std::floor(left)));
    const int xEnd = std::min(colour_.cols - 1, static_cast<int>(std::ceil(right)));
    const int yStart = std::max(0, static_cast<int>(std::floor(top)));
    const int yEnd = std::min(colour_.rows - 1, static_cast<int>(std::ceil(bottom)));

    for (int y = yStart; y <= yEnd; ++y) {
        // Pointers to the start of this row: much faster than .at<>() per pixel.
        cv::Vec3b* colourRow = colour_.ptr<cv::Vec3b>(y);
        float* depthRow = depth_.ptr<float>(y);
        const float py = y + 0.5f;  // the middle of the pixel
        for (int x = xStart; x <= xEnd; ++x) {
            const float px = x + 0.5f;

            // BARYCENTRIC WEIGHTS: how much each corner "owns" this pixel.
            // All three between 0 and 1 (and adding up to 1) = inside.
            // Dividing by `area` makes it work whichever way round the
            // corners go.
            const float w0 = edge(screen[1], screen[2], px, py) / area;
            const float w1 = edge(screen[2], screen[0], px, py) / area;
            const float w2 = edge(screen[0], screen[1], px, py) / area;
            if (w0 < 0 || w1 < 0 || w2 < 0) {
                continue;  // outside
            }

            if (depthTest) {
                // THE DEPTH BUFFER. On the screen, 1/z changes evenly across
                // a triangle (z itself doesn't, because of perspective), so
                // we blend 1/z with the weights. Bigger 1/z = nearer.
                const float nearness =
                    w0 * inverseDepth[0] + w1 * inverseDepth[1] + w2 * inverseDepth[2];
                if (nearness <= depthRow[x]) {
                    continue;  // something nearer is already drawn here: hidden
                }
                depthRow[x] = nearness;
            }

            if (lit) {
                // Blend the corners' normals for a smooth, round look
                // ("Phong shading"), and find the ray from the eye through
                // this pixel (the pinhole rule backwards, at z = 1).
                const cv::Vec3f blendedNormal = w0 * normal[0] + w1 * normal[1] + w2 * normal[2];
                const cv::Vec3f viewRay((px - screenCentre_.x) / focal_,
                                        (py - screenCentre_.y) / focal_, 1.0f);
                colourRow[x] = shade(triangle.colour, blendedNormal, viewRay);
            } else {
                colourRow[x] = triangle.colour;
            }
        }
    }
}

void Renderer3D::drawLine(cv::Vec3f from, cv::Vec3f to, const cv::Vec3b& colour,
                          bool depthTest) {
    cv::Vec3f a = toEye(from);
    cv::Vec3f b = toEye(to);

    // CLIPPING: if part of the line is behind the eye, cut that part off
    // (keep only z >= kNearPlane). `t` is how far along the line the cut is.
    if (a[2] < kNearPlane && b[2] < kNearPlane) {
        return;  // all of it is behind us
    }
    if (a[2] < kNearPlane) {
        const float t = (kNearPlane - a[2]) / (b[2] - a[2]);
        a = a + t * (b - a);
    } else if (b[2] < kNearPlane) {
        const float t = (kNearPlane - b[2]) / (a[2] - b[2]);
        b = b + t * (a - b);
    }

    const cv::Point2f start = toScreen(a);
    const cv::Point2f end = toScreen(b);
    const cv::Point2f lineVector = end - start;
    const float lengthSquared = lineVector.dot(lineVector);

    // cv::LineIterator walks the pixels of a straight line one by one (and
    // skips the parts off the picture). We colour each one ourselves, so we
    // can check the depth buffer first.
    cv::LineIterator pixels(colour_.size(), cv::Point(cvRound(start.x), cvRound(start.y)),
                            cv::Point(cvRound(end.x), cvRound(end.y)));
    for (int i = 0; i < pixels.count; ++i, ++pixels) {
        const cv::Point p = pixels.pos();

        // How far along the line this pixel is (0 = start, 1 = end); blend
        // 1/z like in fillTriangle.
        float t = 0.0f;
        if (lengthSquared > 0) {
            const float fraction = (cv::Point2f(p) - start).dot(lineVector) / lengthSquared;
            t = std::max(0.0f, std::min(fraction, 1.0f));
        }
        const float nearness = (1.0f - t) / a[2] + t / b[2];

        // Paint a kSupersample x kSupersample block, so the line is still
        // one pixel thick after shrinking.
        for (int dy = 0; dy < kSupersample; ++dy) {
            for (int dx = 0; dx < kSupersample; ++dx) {
                const int x = p.x + dx, y = p.y + dy;
                if (x >= colour_.cols || y >= colour_.rows) {
                    continue;
                }
                if (depthTest && nearness <= depth_.at<float>(y, x)) {
                    continue;  // behind the hand
                }
                colour_.at<cv::Vec3b>(y, x) = colour;
            }
        }
    }
}

// ================================================================================
// THE ROOM
// ================================================================================

void Renderer3D::drawBackground() {
    // A dark gradient, lighter at the top: blend two colours row by row.
    for (int y = 0; y < colour_.rows; ++y) {
        const float t = static_cast<float>(y) / (colour_.rows - 1);  // 0 at the top, 1 at the bottom
        const cv::Vec3f blend = (1.0f - t) * cv::Vec3f(kSkyTop) + t * cv::Vec3f(kSkyBottom);
        colour_.row(y).setTo(cv::Scalar(blend[0], blend[1], blend[2]));
    }
}

void Renderer3D::drawFloor() {
    const float halfWidth = kFloorCellsAcross * kFloorCell / 2.0f;
    const float far = kFloorCellsOut * kFloorCell;
    const cv::Vec3f up(0, -1, 0);

    // The floor is many small squares, not one big one: a triangle with a
    // corner behind the eye is skipped entirely, and with small pieces only
    // the bits right under your feet go missing.
    for (int i = 0; i < kFloorCellsAcross; ++i) {
        for (int j = 0; j < kFloorCellsOut; ++j) {
            const float x0 = -halfWidth + i * kFloorCell, x1 = x0 + kFloorCell;
            const float z0 = j * kFloorCell, z1 = z0 + kFloorCell;
            Triangle half1{{cv::Vec3f(x0, kFloorY, z0), cv::Vec3f(x1, kFloorY, z0),
                            cv::Vec3f(x1, kFloorY, z1)},
                           {up, up, up},
                           kFloorColour};
            Triangle half2{{cv::Vec3f(x0, kFloorY, z0), cv::Vec3f(x1, kFloorY, z1),
                            cv::Vec3f(x0, kFloorY, z1)},
                           {up, up, up},
                           kFloorColour};
            fillTriangle(half1, /*lit=*/false, /*depthTest=*/false);
            fillTriangle(half2, false, false);
        }
    }

    // Grid lines every 10 cm.
    for (int i = 0; i <= kFloorCellsAcross; ++i) {
        const float x = -halfWidth + i * kFloorCell;
        drawLine(cv::Vec3f(x, kFloorY, 0), cv::Vec3f(x, kFloorY, far), kGridColour, false);
    }
    for (int j = 0; j <= kFloorCellsOut; ++j) {
        const float z = j * kFloorCell;
        drawLine(cv::Vec3f(-halfWidth, kFloorY, z), cv::Vec3f(halfWidth, kFloorY, z),
                 kGridColour, false);
    }
}

// A shadow the cheap way: squash a copy of the hand flat onto the floor (set
// every y to the floor's y) and paint it dark. It is the shadow of a light
// straight overhead. It shows where the hand is over the floor when you move
// it closer, farther, left or right.
void Renderer3D::drawShadow(const Mesh& handMesh) {
    for (Triangle flat : handMesh) {  // a COPY of each triangle (no &), so we can change it
        for (cv::Vec3f& corner : flat.corners) {
            corner[1] = kFloorY;
        }
        flat.colour = kShadowColour;
        fillTriangle(flat, /*lit=*/false, /*depthTest=*/false);
    }
}

void Renderer3D::drawWebcam(const WebcamLens& lens) {
    if (cv::norm(eye_) < 0.02) {
        return;  // we're standing on the webcam ("C" view): don't draw it in our face
    }
    // At distance z, the picture's edges are z * halfWide to the side and
    // z * halfHigh up or down (the pinhole rule, turned around).
    const float halfWide = lens.frameSize.width / 2.0f / lens.focalPixels;
    const float halfHigh = lens.frameSize.height / 2.0f / lens.focalPixels;
    const cv::Vec3f lensPoint(0, 0, 0);

    auto corners = [&](float z) {
        return std::array<cv::Vec3f, 4>{
            cv::Vec3f(-halfWide * z, -halfHigh * z, z), cv::Vec3f(halfWide * z, -halfHigh * z, z),
            cv::Vec3f(halfWide * z, halfHigh * z, z), cv::Vec3f(-halfWide * z, halfHigh * z, z)};
    };

    // The VIEW CONE: everything inside these four lines is what the webcam
    // can see. Move your hand outside it and the hand is lost.
    for (const cv::Vec3f& corner : corners(kViewConeLength)) {
        drawLine(lensPoint, corner, kViewConeColour, true);
    }

    // The webcam itself: a small pyramid, 5 cm deep, pointing the way it looks.
    const auto body = corners(0.05f);
    for (size_t k = 0; k < body.size(); ++k) {
        drawLine(lensPoint, body[k], kWebcamColour, true);
        drawLine(body[k], body[(k + 1) % body.size()], kWebcamColour, true);
    }
}

void Renderer3D::drawCaptions(cv::Mat& panel, const HandInRoom* hand) const {
    // Text with a dark copy 1 pixel down-right behind it (a "drop shadow"),
    // so it reads on any background. (Not a thicker dark copy: in OpenCV 5,
    // thicker text is BOLD text, which is wider and pokes out at the end.)
    auto write = [&](const std::string& text, cv::Point where, double size,
                     const cv::Scalar& colour) {
        cv::putText(panel, text, where + cv::Point(1, 1), cv::FONT_HERSHEY_SIMPLEX, size,
                    cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
        cv::putText(panel, text, where, cv::FONT_HERSHEY_SIMPLEX, size, colour, 1, cv::LINE_AA);
    };

    write("3D view", cv::Point(10, 24), 0.6, kTextColour);
    if (hand) {
        const double centimetres = cv::norm(hand->offset) * 100.0;
        write(cv::format("%s hand, %.0f cm from the webcam",
                         hand->isRightHand ? "right" : "left", centimetres),
              cv::Point(10, 46), 0.45, kTextColour);
    } else {
        write("no hand", cv::Point(10, 46), 0.45, kTextColour);
    }

    // Label the webcam, if it's in front of us.
    const cv::Vec3f webcam = toEye(cv::Vec3f(0, 0, 0));
    if (webcam[2] > kNearPlane && cv::norm(eye_) >= 0.02) {
        const cv::Point2f at = toScreen(webcam) / kSupersample;
        write("webcam", cv::Point(cvRound(at.x) + 8, cvRound(at.y) - 8), 0.4, kHintColour);
    }

    const int h = panel.rows;
    write("drag: turn   +/-: zoom   R: reset", cv::Point(10, h - 30), 0.42, kHintColour);
    write(std::string("C: webcam's view   A: spin   M: ") + (solidLook_ ? "skeleton" : "solid"),
          cv::Point(10, h - 10), 0.42, kHintColour);
}

// ================================================================================
// EVERY FRAME
// ================================================================================

cv::Mat Renderer3D::render(const HandInRoom* hand, const WebcamLens& lens) {
    if (autoSpin_ && !dragging_) {
        yawDegrees_ += kSpinDegreesPerFrame;
    }
    setUpEye(lens);

    // A fresh picture and an empty depth buffer (0 = "nothing drawn yet",
    // which is as far away as it gets).
    const cv::Size big(panelSize_.width * kSupersample, panelSize_.height * kSupersample);
    colour_.create(big, CV_8UC3);
    depth_.create(big, CV_32F);
    depth_.setTo(0.0f);

    // The ORDER matters. Flat things on the floor first, with no depth test:
    // the hand is always above the floor, so it can simply paint over them.
    drawBackground();
    drawFloor();
    Mesh handMesh;
    if (hand) {
        handMesh = buildHandMesh(*hand, solidLook_);
        drawShadow(handMesh);
    }

    // Then the hand itself: lit, with the depth buffer sorting out which
    // part is in front.
    for (const Triangle& triangle : handMesh) {
        fillTriangle(triangle, /*lit=*/true, /*depthTest=*/true);
    }

    // Then lines that can pass in front of OR behind the hand: depth-tested.
    drawWebcam(lens);
    if (hand) {
        // A thin line from the middle of the hand straight down to the floor.
        const cv::Vec3f below(hand->offset[0], kFloorY, hand->offset[2]);
        drawLine(hand->offset, below, kGridColour, true);
    }

    // Shrink to the real size (INTER_AREA averages blocks of pixels: the
    // smoothing step of supersampling) and write the captions.
    cv::Mat panel;
    cv::resize(colour_, panel, panelSize_, 0, 0, cv::INTER_AREA);
    drawCaptions(panel, hand);
    return panel;
}

// ================================================================================
// MOUSE AND KEYS
// ================================================================================

void Renderer3D::handleMouse(int event, int x, int y, int flags) {
    const bool onPanel = x >= 0 && y >= 0 && x < panelSize_.width && y < panelSize_.height;
    switch (event) {
        case cv::EVENT_LBUTTONDOWN:
            if (onPanel) {
                dragging_ = true;
                autoSpin_ = false;  // grabbing the view stops the spin
                lastMouse_ = cv::Point(x, y);
            }
            break;
        case cv::EVENT_MOUSEMOVE:
            if (dragging_) {
                // Drag right = circle round to the right; drag down = rise up
                // and look down. It feels like turning the room with your hand.
                setView(yawDegrees_ + (x - lastMouse_.x) * kDragDegreesPerPixel,
                        pitchDegrees_ + (y - lastMouse_.y) * kDragDegreesPerPixel, distance_);
                lastMouse_ = cv::Point(x, y);
            }
            break;
        case cv::EVENT_LBUTTONUP:
            dragging_ = false;
            break;
        case cv::EVENT_MOUSEWHEEL:
            // Scroll to zoom, where the Mac passes scrolling on to OpenCV.
            if (onPanel) {
                const float factor = (cv::getMouseWheelDelta(flags) > 0) ? 0.9f : 1.1f;
                setView(yawDegrees_, pitchDegrees_, distance_ * factor);
            }
            break;
        default:
            break;
    }
}

bool Renderer3D::handleKey(int key) {
    switch (key) {
        case '+':
        case '=':  // same key as + without Shift
            setView(yawDegrees_, pitchDegrees_, distance_ * 0.9f);
            return true;
        case '-':
        case '_':
            setView(yawDegrees_, pitchDegrees_, distance_ * 1.1f);
            return true;
        case 'r':
        case 'R':
            autoSpin_ = false;
            resetView();
            return true;
        case 'a':
        case 'A':
            autoSpin_ = !autoSpin_;
            return true;
        case 'c':
        case 'C':
            lookThroughWebcam();
            return true;
        case 'm':
        case 'M':
            solidLook_ = !solidLook_;
            return true;
        default:
            return false;
    }
}
