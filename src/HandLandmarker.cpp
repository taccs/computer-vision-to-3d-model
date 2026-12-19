// HandLandmarker.cpp
// -----------------------------------------------------------------------------
// HOW the 21 joints are found. For every frame that has a palm:
//
//   1. work out a square around the hand, TURNED so the fingers point up
//      (cropTransform). The model was trained on upright hands only.
//   2. cut that square out of the frame and resize it to 224x224, in one go
//      (cv::warpAffine)
//   3. RGB, 0.0-1.0 floats, run the network
//   4. map the 21 joints from the 224x224 crop back onto the frame
//      (the opposite of step 2: cv::invertAffineTransform)
//
// The key tool is an AFFINE TRANSFORM: a 2x3 matrix of numbers that can
// move, turn and resize points (or a whole picture) in one step:
//
//     new_x = a*x + b*y + c
//     new_y = d*x + e*y + f          matrix = [ a b c ]
//                                             [ d e f ]
// -----------------------------------------------------------------------------
#include "HandLandmarker.h"

#include <opencv2/core/version.hpp>
#include <opencv2/imgproc.hpp>  // warpAffine, cvtColor, and affine transforms in OpenCV 4
#if CV_VERSION_MAJOR >= 5
#include <opencv2/geometry.hpp>  // getRotationMatrix2D, invertAffineTransform
#endif

#include <algorithm>  // std::min, std::max
#include <cmath>      // std::atan2, std::sqrt
#include <stdexcept>

const std::array<std::pair<int, int>, 21> kHandBones = {{
    {0, 1}, {1, 2}, {2, 3}, {3, 4},          // thumb
    {0, 5}, {5, 6}, {6, 7}, {7, 8},          // index finger
    {9, 10}, {10, 11}, {11, 12},             // middle finger
    {13, 14}, {14, 15}, {15, 16},            // ring finger
    {0, 17}, {17, 18}, {18, 19}, {19, 20},   // pinky
    {5, 9}, {9, 13}, {13, 17},               // across the knuckles
}};

namespace {
// One colour per finger, (Blue, Green, Red) like everywhere in OpenCV:
// thumb, index, middle, ring, pinky. Used by the 2D skeleton (main.cpp) and
// the 3D view's skeleton look (Renderer3D.cpp), so both match.
const cv::Scalar kFingerColours[5] = {
    cv::Scalar(60, 140, 255),   // thumb  - orange
    cv::Scalar(60, 230, 230),   // index  - yellow
    cv::Scalar(90, 220, 90),    // middle - green
    cv::Scalar(240, 180, 60),   // ring   - blue
    cv::Scalar(220, 90, 220),   // pinky  - purple
};

}  // namespace

// Joint 0 is the wrist (white). Joints 1-4 are the thumb, 5-8 the index
// finger, and so on: (joint - 1) / 4 gives 0..4 = which finger.
cv::Scalar jointColour(int joint) {
    return (joint == 0) ? cv::Scalar(255, 255, 255) : kFingerColours[(joint - 1) / 4];
}

HandLandmarker::HandLandmarker(const std::string& modelPath, float scoreThreshold)
    : scoreThreshold_(scoreThreshold) {
    net_ = cv::dnn::readNet(modelPath);
    if (net_.empty()) {
        throw std::runtime_error("Could not load the model at " + modelPath);
    }
}

// --- Step 1: where to cut, as a frame -> crop transform -----------------------
cv::Mat HandLandmarker::cropTransform(const PalmDetection& palm) const {
    // Which way is the hand pointing? From the wrist (palm point 0) to the
    // base of the middle finger (palm point 2).
    const cv::Point2f wrist = palm.keypoints[0];
    const cv::Point2f middleFingerBase = palm.keypoints[2];

    // The angle that turns that direction to "straight up".
    // atan2 gives the direction's angle; the minus sign on y is because
    // picture y grows DOWNWARDS while maths y grows upwards.
    const double angleDegrees =
        90.0 - std::atan2(-(middleFingerBase.y - wrist.y),
                          middleFingerBase.x - wrist.x) * 180.0 / CV_PI;

    // A transform that turns the frame by that angle around the palm centre.
    // (2x3 matrix of doubles, CV_64F.)
    const cv::Point2f palmCentre = (palm.palmBox.tl() + palm.palmBox.br()) * 0.5f;
    const cv::Mat turn = cv::getRotationMatrix2D(palmCentre, angleDegrees, 1.0);

    // Turn the 7 palm points too, and find the box around them. In this
    // turned view the fingers point up, so "up" is simply -y.
    std::vector<cv::Point2f> turnedPoints;
    cv::transform(palm.keypoints, turnedPoints, turn);
    float minX = turnedPoints[0].x, maxX = minX;
    float minY = turnedPoints[0].y, maxY = minY;
    for (const cv::Point2f& p : turnedPoints) {
        minX = std::min(minX, p.x);
        maxX = std::max(maxX, p.x);
        minY = std::min(minY, p.y);
        maxY = std::max(maxY, p.y);
    }
    const float width = maxX - minX;
    const float height = maxY - minY;

    // Slide the square up toward the fingers and make it big enough to hold
    // the whole hand, fingers spread.
    const cv::Point2f squareCentre((minX + maxX) / 2,
                                   (minY + maxY) / 2 - kCropShiftTowardFingers * height);
    const float side = kCropScale * std::max(width, height);

    // Final transform = "turn" followed by "move the square's corner to
    // (0, 0) and shrink the square to 224x224":
    //     crop = scale * (turned - squareCorner)
    const double scale = kInputSize / side;
    cv::Mat frameToCrop = turn * scale;  // multiplies all 6 numbers
    frameToCrop.at<double>(0, 2) -= scale * (squareCentre.x - side / 2);
    frameToCrop.at<double>(1, 2) -= scale * (squareCentre.y - side / 2);
    return frameToCrop;
}

// --- Steps 2-4 -------------------------------------------------------------------
bool HandLandmarker::estimate(const cv::Mat& frameBgr, const PalmDetection& palm,
                              HandLandmarks& hand) {
    // Step 2: cut out the turned square, 224x224. Anything outside the frame
    // comes out black.
    const cv::Mat frameToCrop = cropTransform(palm);
    cv::warpAffine(frameBgr, lastCrop_, frameToCrop, cv::Size(kInputSize, kInputSize),
                   cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

    // Step 3: same preparation as the palm detector: RGB, floats 0..1,
    // shaped [1, 224, 224, 3].
    cv::Mat rgb;
    cv::cvtColor(lastCrop_, rgb, cv::COLOR_BGR2RGB);
    cv::Mat rgbFloat;
    rgb.convertTo(rgbFloat, CV_32FC3, 1.0 / 255.0);
    const int shape[] = {1, kInputSize, kInputSize, 3};
    net_.setInput(cv::Mat(4, shape, CV_32F, rgbFloat.data).clone());

    std::vector<cv::Mat> outputs;
    net_.forward(outputs, outputNames_);
    const float* imageJoints = outputs[0].ptr<float>();
    const float score = outputs[1].ptr<float>()[0];
    const float rightHandness = outputs[2].ptr<float>()[0];
    const float* worldJoints = outputs[3].ptr<float>();

    if (score < scoreThreshold_) {
        return false;  // "no hand here"
    }

    // Step 4: the opposite transform takes crop pixels back to frame pixels.
    cv::Mat cropToFrame;
    cv::invertAffineTransform(frameToCrop, cropToFrame);
    const double a = cropToFrame.at<double>(0, 0), b = cropToFrame.at<double>(0, 1);
    const double c = cropToFrame.at<double>(0, 2);
    const double d = cropToFrame.at<double>(1, 0), e = cropToFrame.at<double>(1, 1);
    const double f = cropToFrame.at<double>(1, 2);

    // How many frame pixels one crop pixel is worth (the transform's zoom).
    // Used to scale z, which is also measured in crop pixels.
    const double cropPixelSize = std::sqrt(a * a + b * b);

    hand.score = score;
    hand.rightHandness = rightHandness;
    for (int i = 0; i < kNumHandJoints; ++i) {
        // Picture joints: x, y through the full transform; z just rescaled.
        const float x = imageJoints[3 * i];
        const float y = imageJoints[3 * i + 1];
        const float z = imageJoints[3 * i + 2];
        hand.image[i] = cv::Point3f(static_cast<float>(a * x + b * y + c),
                                    static_cast<float>(d * x + e * y + f),
                                    static_cast<float>(z * cropPixelSize));

        // World joints (metres) were measured in the TURNED view. Turn them
        // back, without any zoom or shift (we divide the zoom out of a,b,d,e).
        const float wx = worldJoints[3 * i];
        const float wy = worldJoints[3 * i + 1];
        const float wz = worldJoints[3 * i + 2];
        hand.world[i] = cv::Point3f(static_cast<float>((a * wx + b * wy) / cropPixelSize),
                                    static_cast<float>((d * wx + e * wy) / cropPixelSize),
                                    wz);
    }
    return true;
}
