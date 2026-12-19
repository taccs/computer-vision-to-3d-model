// HandLandmarker.h
// -----------------------------------------------------------------------------
// Step 2 of the project: find the 21 JOINTS of the hand, in 3D.
//
// It needs a palm first (from PalmDetector). It cuts a square picture of the
// hand out of the frame, turned so the fingers point straight up, and feeds
// that to a second neural network (Google MediaPipe's hand landmark model,
// converted to ONNX by the OpenCV Zoo project).
//
// The 21 joints, numbered the way the model numbers them:
//
//            8   12  16  20        fingertips
//            |   |   |   |
//            7   11  15  19
//        4   |   |   |   |
//        |   6   10  14  18
//        3   |   |   |   |
//         \  5---9---13--17        finger bases (knuckles)
//          2  \           /
//           \  \         /
//            1  \       /
//             \__\_____/
//                 0                wrist
//
//   0 wrist | 1-4 thumb | 5-8 index | 9-12 middle | 13-16 ring | 17-20 pinky
//   (within each finger the numbers go from the base out to the tip)
// -----------------------------------------------------------------------------
#pragma once

#include "PalmDetector.h"  // we need PalmDetection as input

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

#include <array>     // std::array: a list with a fixed length
#include <string>
#include <utility>   // std::pair
#include <vector>

// How many joints the model finds.
constexpr int kNumHandJoints = 21;

// The "bones": which pairs of joints to connect with a line to draw the hand.
extern const std::array<std::pair<int, int>, 21> kHandBones;

// Joint 0 is white. The other joints are coloured by finger.
cv::Scalar jointColour(int joint);

// Everything the model tells us about one hand.
struct HandLandmarks {
    // Each joint on the PICTURE:
    //   x, y = position in frame pixels (just like the palm box)
    //   z    = depth compared with the wrist, in the same pixel units.
    //          Negative z = closer to the camera than the wrist.
    // cv::Point3f is a point with x, y and z.
    std::array<cv::Point3f, kNumHandJoints> image;

    // Each joint in the REAL WORLD, in metres, measured from roughly the
    // middle of the hand. A real 3D shape: this is what will drive the
    // virtual hand later. (x right, y down, z away from the camera)
    std::array<cv::Point3f, kNumHandJoints> world;

    // How sure the model is that this really is a hand (0..1).
    float score = 0.0f;

    // 0..1: near 1 = right hand, near 0 = left hand. The model assumes a
    // mirrored, selfie-style picture, which is what the webcam mode shows.
    float rightHandness = 0.0f;
    bool isRightHand() const { return rightHandness > 0.5f; }
};

class HandLandmarker {
public:
    // scoreThreshold: below this "is it a hand?" score we report nothing.
    explicit HandLandmarker(const std::string& modelPath, float scoreThreshold = 0.8f);

    // Fill hand with 21 joints and return true when the model finds a hand.
    bool estimate(const cv::Mat& frameBgr, const PalmDetection& palm, HandLandmarks& hand);

    // The 224x224 picture the model was given last time, so you can see
    // exactly what it looked at (main.cpp shows it in the corner).
    const cv::Mat& lastCrop() const { return lastCrop_; }

private:
    cv::Mat cropTransform(const PalmDetection& palm) const;

    cv::dnn::Net net_;
    float scoreThreshold_;
    cv::Mat lastCrop_;

    // The model's four outputs, by name (we printed them to find these).
    const std::vector<std::string> outputNames_ = {
        "Identity",    // 1 x 63: 21 joints x (x, y, z) in crop pixels
        "Identity_1",  // 1 x 1 : is-it-a-hand score
        "Identity_2",  // 1 x 1 : right-handedness
        "Identity_3",  // 1 x 63: 21 joints x (x, y, z) in metres
    };

    static constexpr int kInputSize = 224;  // the model takes 224x224 pictures

    // How the square crop is placed around the palm, in multiples of the
    // palm's size. Copied from the OpenCV Zoo demo. Try changing them!
    static constexpr float kCropShiftTowardFingers = 0.4f;
    static constexpr float kCropScale = 3.0f;
};
