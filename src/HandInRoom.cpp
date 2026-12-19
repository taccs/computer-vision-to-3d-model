// HandInRoom.cpp
// -----------------------------------------------------------------------------
// HOW we find where the hand is. One equation, used 42 times.
//
// For each joint we know:
//   (wx, wy, wz)  its 3D position measured from the middle of the hand (metres)
//   (u, v)        where it is on the picture (pixels)
// and we want the offset (tx, ty, tz) from the webcam to the middle of the
// hand. With the pinhole camera from HandInRoom.h, the joint really sits at
// (wx + tx, wy + ty, wz + tz), so the webcam should see it at:
//
//     u = cx + f * (wx + tx) / (wz + tz)
//     v = cy + f * (wy + ty) / (wz + tz)
//
// Multiply both sides by (wz + tz) and move things around, and each line
// becomes a plain "a*tx + b*ty + c*tz = d" equation (no more dividing):
//
//     f*tx  +  0*ty  - (u - cx)*tz  =  (u - cx)*wz - f*wx
//     0*tx  +  f*ty  - (v - cy)*tz  =  (v - cy)*wz - f*wy
//
// 21 joints x 2 lines = 42 equations, but only 3 unknowns. They can't ALL be
// exactly true (the model's numbers are a little off), so we ask for the
// (tx, ty, tz) that makes the total error as small as possible. That is called
// "least squares", and cv::solve does it for us.
// -----------------------------------------------------------------------------
#include "HandInRoom.h"

#include <cmath>  // std::tan

namespace {

// A fit closer than this (metres) is nonsense: nobody holds a hand 5 cm from
// the lens, and a bad fit can even come out behind the webcam (negative z).
constexpr float kClosestPossible = 0.05f;

constexpr float kPi = 3.14159265f;

}  // namespace

WebcamLens guessWebcamLens(cv::Size frameSize, float viewAngleDegrees) {
    WebcamLens lens;
    lens.frameSize = frameSize;
    lens.centre = cv::Point2f(frameSize.width / 2.0f, frameSize.height / 2.0f);

    // Picture this from above: the webcam at the tip of a triangle whose far
    // side is the picture's width. Half the view angle, half the width:
    //     tan(angle / 2) = (width / 2) / f     so     f = (width / 2) / tan(angle / 2)
    const float halfAngle = viewAngleDegrees / 2.0f * kPi / 180.0f;
    lens.focalPixels = (frameSize.width / 2.0f) / std::tan(halfAngle);
    return lens;
}

std::optional<HandInRoom> placeHandInRoom(const HandLandmarks& hand, const WebcamLens& lens) {
    const double f = lens.focalPixels;

    // The 42 equations as a table: A holds the numbers in front of
    // tx, ty, tz (one row per equation), b holds the right-hand sides.
    // Written as matrices:  A * t = b.   (CV_64F = doubles, for precision.)
    cv::Mat A(2 * kNumHandJoints, 3, CV_64F, cv::Scalar(0));
    cv::Mat b(2 * kNumHandJoints, 1, CV_64F);

    for (int i = 0; i < kNumHandJoints; ++i) {
        const double du = hand.image[i].x - lens.centre.x;  // u - cx
        const double dv = hand.image[i].y - lens.centre.y;  // v - cy
        const cv::Point3f& w = hand.world[i];
        const int row = 2 * i;

        // The "u" equation:  f*tx - (u - cx)*tz = (u - cx)*wz - f*wx
        A.at<double>(row, 0) = f;
        A.at<double>(row, 2) = -du;
        b.at<double>(row) = du * w.z - f * w.x;

        // The "v" equation:  f*ty - (v - cy)*tz = (v - cy)*wz - f*wy
        A.at<double>(row + 1, 1) = f;
        A.at<double>(row + 1, 2) = -dv;
        b.at<double>(row + 1) = dv * w.z - f * w.y;
    }

    // Least squares. DECOMP_SVD is the most careful method; it copes with
    // "more equations than unknowns" just fine.
    cv::Mat t;
    if (!cv::solve(A, b, t, cv::DECOMP_SVD)) {
        return std::nullopt;
    }

    HandInRoom placed;
    placed.isRightHand = hand.isRightHand();
    placed.offset = cv::Vec3f(static_cast<float>(t.at<double>(0)),
                              static_cast<float>(t.at<double>(1)),
                              static_cast<float>(t.at<double>(2)));
    if (placed.offset[2] < kClosestPossible) {
        return std::nullopt;
    }

    // Move every joint by the offset, and check the fit: project each placed
    // joint back onto the picture and measure how far it lands from where
    // the model saw it.
    float totalMiss = 0.0f;
    for (int i = 0; i < kNumHandJoints; ++i) {
        // cv::Vec3f(point) turns a cv::Point3f into a cv::Vec3f.
        placed.joints[i] = cv::Vec3f(hand.world[i]) + placed.offset;
        if (placed.joints[i][2] < kClosestPossible) {
            return std::nullopt;
        }
        const cv::Point2f seen(hand.image[i].x, hand.image[i].y);
        totalMiss += static_cast<float>(cv::norm(lens.project(placed.joints[i]) - seen));
    }
    placed.fitErrorPixels = totalMiss / kNumHandJoints;
    return placed;
}
