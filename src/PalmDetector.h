// PalmDetector.h
// -----------------------------------------------------------------------------
// A ".h" (header) file is the *menu*: it says WHAT a piece of code offers
// (its types and function names) without the details. The matching ".cpp"
// file is the *kitchen*: HOW each function actually works.
// Other files `#include "PalmDetector.h"` to use it.
// -----------------------------------------------------------------------------
#pragma once  // "only paste this file in once", even if included twice

#include <opencv2/core.hpp>  // cv::Mat, cv::Point2f, cv::Rect2f ...
#include <opencv2/dnn.hpp>   // cv::dnn::Net (the neural network)

#include <string>
#include <vector>

// One palm the network found.
// A `struct` is just a bundle of named values travelling together.
struct PalmDetection {
    // Box around the PALM only (not the fingers), in frame pixels.
    // Rect2f = rectangle with float coordinates: x, y (top-left), width, height.
    cv::Rect2f palmBox;

    // 7 landmark points on the palm, in frame pixels:
    //   0 = wrist, 1 = index-finger base, 2 = middle-finger base,
    //   3 = ring-finger base, 4 = pinky base, 5 and 6 = along the thumb.
    std::vector<cv::Point2f> keypoints;

    // How sure the network is, from 0.0 (no idea) to 1.0 (certain).
    float score = 0.0f;
};

// Wraps Google MediaPipe's palm detection network (as converted to ONNX by
// the OpenCV Zoo project) behind one easy function: detect().
//
// Why a PALM detector and not a HAND detector? A palm is roughly a rigid
// square, while a whole hand changes shape wildly as fingers move. Palms are
// much easier for a small network to find. We grow the palm box into a hand
// box afterwards (see main.cpp).
class PalmDetector {
public:
    // Constructor: runs once when you create a PalmDetector. Loads the model.
    //   scoreThreshold - ignore detections less confident than this
    //   nmsThreshold   - how much two boxes may overlap before we treat them
    //                    as the same palm (see "non-maximum suppression")
    explicit PalmDetector(const std::string& modelPath,
                          float scoreThreshold = 0.5f,
                          float nmsThreshold = 0.3f);

    // Find palms in a colour image (OpenCV's usual BGR order).
    // Returns them best-first, so palms[0] is the most confident one.
    //
    // `const cv::Mat&` means: "give me the image by reference (no copy, so
    // it's fast) and I promise not to change it (const)".
    std::vector<PalmDetection> detect(const cv::Mat& frameBgr);

private:
    // How we shrank and padded the frame to fit the network's 192x192 input.
    // We need these numbers to map the network's answers back onto the frame.
    struct Letterbox {
        float scale = 1.0f;  // frame pixels -> network pixels
        int padLeft = 0;     // black bars added on the left (network pixels)
        int padTop = 0;      // black bars added on the top  (network pixels)
    };

    cv::Mat makeInputBlob(const cv::Mat& frameBgr, Letterbox& letterbox) const;
    void generateAnchors();

    // Members end in `_` by convention, so you can tell them apart from
    // local variables at a glance.
    cv::dnn::Net net_;
    std::vector<cv::Point2f> anchors_;
    float scoreThreshold_;
    float nmsThreshold_;

    // The network always takes a 192x192 picture.
    static constexpr int kInputSize = 192;
    // Each anchor's prediction has 18 numbers: 4 for the box + 7 points x 2.
    static constexpr int kValuesPerAnchor = 18;
    static constexpr int kNumKeypoints = 7;
};
