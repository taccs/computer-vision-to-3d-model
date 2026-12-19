// HandInRoom.h
// -----------------------------------------------------------------------------
// Step 4a: WHERE is the hand in the room?
//
// The joint model gives us two things for every joint (see HandLandmarker.h):
//   - `image`: where the joint is on the PICTURE, in pixels
//   - `world`: where it is in 3D, in metres, but measured from the middle of
//              the hand. That is the hand's SHAPE, not its PLACE: a hand 30 cm
//              away and the same hand 60 cm away give the same `world` numbers.
//
// To put the hand in the room we need one more 3D number: the OFFSET from the
// webcam to the middle of the hand. The idea: slide the 3D hand around until
// the webcam would see its 21 joints exactly where they are on the picture.
// Far away = small on the picture, close = big. The offset that lines the
// joints up best is the answer (a "least squares" fit, see HandInRoom.cpp).
//
// The room's directions are the WEBCAM's point of view (the same as `world`):
//
//      webcam ●────────► x   right, as you see yourself in the mirrored picture
//             │ ╲
//             │  ╲
//             ▼   ▼ z        straight out of the screen, toward you
//             y   (down)
//
// All in metres. (0, 0, 0) is the webcam itself.
// -----------------------------------------------------------------------------
#pragma once

#include "HandLandmarker.h"  // HandLandmarks, kNumHandJoints

#include <opencv2/core.hpp>

#include <array>
#include <optional>

// Our guess of the webcam's view angle, left edge to right edge, in degrees.
// We can't ask the Mac for the real number, so this is a guess. If the 3D view
// says your hand is 40 cm away when it's really 50, make this number smaller;
// if it says 60, make it bigger.
constexpr float kWebcamFovDegrees = 70.0f;

// What we need to know about the webcam's lens to turn 3D into pixels.
// A "pinhole camera": a 3D point (X, Y, Z) lands on the picture at
//     x = cx + f * X / Z
//     y = cy + f * Y / Z
// Dividing by Z (the distance) is why far things look small.
struct WebcamLens {
    float focalPixels = 0.0f;  // f: how zoomed-in the lens is, in pixels
    cv::Point2f centre;        // (cx, cy): the middle of the picture
    cv::Size frameSize;        // the picture's width and height, in pixels

    // Where a 3D point (metres, webcam's point of view) lands on the picture.
    cv::Point2f project(const cv::Vec3f& point) const {
        return cv::Point2f(centre.x + focalPixels * point[0] / point[2],
                           centre.y + focalPixels * point[1] / point[2]);
    }
};

// Work out f from the picture size and the view angle.
WebcamLens guessWebcamLens(cv::Size frameSize, float viewAngleDegrees = kWebcamFovDegrees);

// The hand, placed in the room.
// cv::Vec3f is a list of 3 floats that knows vector maths: +, -, * a number,
// .dot(), .cross(). Handier than cv::Point3f for 3D work.
struct HandInRoom {
    std::array<cv::Vec3f, kNumHandJoints> joints;  // every joint, metres from the webcam
    cv::Vec3f offset;            // webcam -> middle of the hand, metres
    float fitErrorPixels = 0.0f; // how far, on average, the placed joints miss
                                 // the picture's joints (small = good fit)
    bool isRightHand = false;
};

// Place the hand. Returns std::nullopt if the fit makes no sense (for
// example it puts the hand behind the webcam).
std::optional<HandInRoom> placeHandInRoom(const HandLandmarks& hand, const WebcamLens& lens);
