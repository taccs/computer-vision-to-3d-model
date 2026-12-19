// PalmDetector.cpp
// -----------------------------------------------------------------------------
// HOW the palm detector works. The pipeline for every frame is:
//
//   frame (e.g. 1280x720, BGR, bytes 0-255)
//     -> 1. letterbox to 192x192, RGB, floats 0.0-1.0   (makeInputBlob)
//     -> 2. run the neural network                       (net_.forward)
//     -> 3. decode 2016 "anchor" guesses into boxes      (detect)
//     -> 4. keep confident ones, merge duplicates (NMS)  (detect)
//     -> list of PalmDetection in frame pixels
// -----------------------------------------------------------------------------
#include "PalmDetector.h"

#include <opencv2/imgproc.hpp>  // resize, copyMakeBorder, cvtColor

#include <algorithm>  // std::max
#include <cmath>      // std::exp, std::round
#include <stdexcept>  // std::runtime_error

// `PalmDetector::PalmDetector` = "the constructor that belongs to PalmDetector".
// The part after the `:` (the "initialiser list") sets members before the
// body runs.
PalmDetector::PalmDetector(const std::string& modelPath,
                           float scoreThreshold,
                           float nmsThreshold)
    : scoreThreshold_(scoreThreshold), nmsThreshold_(nmsThreshold) {
    // readNet looks at the file extension (.onnx) and loads the network.
    net_ = cv::dnn::readNet(modelPath);
    if (net_.empty()) {
        // `throw` stops everything and reports an error up to whoever called
        // us. main() catches it and prints a friendly message.
        throw std::runtime_error("Could not load the model at " + modelPath);
    }
    generateAnchors();
}

// --- Step 1: get the frame into the shape the network expects --------------
cv::Mat PalmDetector::makeInputBlob(const cv::Mat& frameBgr,
                                    Letterbox& letterbox) const {
    // Shrink the frame so its LONGER side is 192, keeping its proportions
    // (squashing a 16:9 picture into a square would distort the hand).
    letterbox.scale =
        static_cast<float>(kInputSize) / std::max(frameBgr.cols, frameBgr.rows);
    const int newWidth = static_cast<int>(std::round(frameBgr.cols * letterbox.scale));
    const int newHeight = static_cast<int>(std::round(frameBgr.rows * letterbox.scale));

    cv::Mat resized;
    cv::resize(frameBgr, resized, cv::Size(newWidth, newHeight));

    // Fill the leftover space with black bars, half on each side, so the
    // picture sits in the middle of the 192x192 square ("letterboxing").
    letterbox.padLeft = (kInputSize - newWidth) / 2;
    letterbox.padTop = (kInputSize - newHeight) / 2;
    const int padRight = kInputSize - newWidth - letterbox.padLeft;
    const int padBottom = kInputSize - newHeight - letterbox.padTop;

    cv::Mat square;
    cv::copyMakeBorder(resized, square, letterbox.padTop, padBottom,
                       letterbox.padLeft, padRight, cv::BORDER_CONSTANT,
                       cv::Scalar(0, 0, 0));

    // OpenCV stores colour as Blue-Green-Red; the network was trained on
    // Red-Green-Blue. It also wants each value as a float from 0.0 to 1.0
    // instead of a byte from 0 to 255.
    cv::Mat rgb;
    cv::cvtColor(square, rgb, cv::COLOR_BGR2RGB);
    cv::Mat rgbFloat;
    rgb.convertTo(rgbFloat, CV_32FC3, 1.0 / 255.0);

    // The network wants a 4-D "blob" shaped [1, 192, 192, 3]:
    //   1 picture, 192 rows, 192 columns, 3 colour values per pixel.
    // That is exactly how rgbFloat already sits in memory, so we just
    // re-label it as 4-D and take a copy (.clone()) that owns its memory.
    const int shape[] = {1, kInputSize, kInputSize, 3};
    return cv::Mat(4, shape, CV_32F, rgbFloat.data).clone();
}

// --- Anchors -----------------------------------------------------------------
// The network doesn't output "the palm is here". Instead it lays a fixed grid
// of 2016 starting points ("anchors") over the picture, and for EACH anchor
// says: "how likely is a palm near me, and how far from me is its centre?".
// The anchor positions themselves aren't stored in the model file; we must
// rebuild the same grid the network was trained with:
//   - a 24x24 grid (one cell every 8 pixels) with 2 anchors per cell = 1152
//   - a 12x12 grid (one cell every 16 pixels) with 6 anchors per cell = 864
//                                                               total = 2016
// Each anchor is stored as the centre of its cell, as a fraction 0..1.
void PalmDetector::generateAnchors() {
    struct Layer {
        int gridSize;
        int anchorsPerCell;
    };
    const Layer layers[] = {{24, 2}, {12, 6}};

    anchors_.clear();
    for (const Layer& layer : layers) {
        for (int y = 0; y < layer.gridSize; ++y) {
            for (int x = 0; x < layer.gridSize; ++x) {
                const cv::Point2f centre((x + 0.5f) / layer.gridSize,
                                         (y + 0.5f) / layer.gridSize);
                for (int a = 0; a < layer.anchorsPerCell; ++a) {
                    anchors_.push_back(centre);
                }
            }
        }
    }
}

// --- Steps 2-4: run the network and decode its answer -------------------------
std::vector<PalmDetection> PalmDetector::detect(const cv::Mat& frameBgr) {
    Letterbox letterbox;
    net_.setInput(makeInputBlob(frameBgr, letterbox));

    // The network has two outputs:
    //   "regressors": 2016 x 18 numbers (box + 7 points for each anchor)
    //   "scores":     2016 x 1  numbers (palm-or-not for each anchor)
    std::vector<cv::Mat> outputs;
    net_.forward(outputs, net_.getUnconnectedOutLayersNames());

    // Tell the two outputs apart by their size, rather than trusting order.
    const float* regressors = nullptr;  // a pointer = "address of the data"
    const float* rawScores = nullptr;
    for (const cv::Mat& out : outputs) {
        if (out.total() == anchors_.size() * kValuesPerAnchor) {
            regressors = out.ptr<float>();
        } else if (out.total() == anchors_.size()) {
            rawScores = out.ptr<float>();
        }
    }
    if (regressors == nullptr || rawScores == nullptr) {
        throw std::runtime_error("The model's outputs were not the expected shape.");
    }

    // Converts a point from "fraction of the 192x192 square" into frame
    // pixels: undo the black bars, then undo the shrink.
    // This is a *lambda*: a small function defined inline. [&] lets it read
    // the local variable `letterbox`.
    auto toFramePixels = [&](float fx, float fy) {
        return cv::Point2f((fx * kInputSize - letterbox.padLeft) / letterbox.scale,
                           (fy * kInputSize - letterbox.padTop) / letterbox.scale);
    };

    std::vector<cv::Rect2d> boxes;
    std::vector<float> scores;
    std::vector<std::vector<cv::Point2f>> keypointSets;

    for (size_t i = 0; i < anchors_.size(); ++i) {
        // The network gives a raw number from -inf to +inf. The "sigmoid"
        // squashes it into a 0..1 confidence.
        const float score = 1.0f / (1.0f + std::exp(-rawScores[i]));
        if (score < scoreThreshold_) {
            continue;  // skip the (vast majority of) anchors with no palm
        }

        // This anchor's 18 numbers start at regressors + i * 18.
        const float* r = regressors + i * kValuesPerAnchor;
        const cv::Point2f& anchor = anchors_[i];

        // Numbers 0-3: box centre offset (dx, dy) and size (w, h),
        // measured in network pixels. Divide by 192 to get fractions.
        const float cx = anchor.x + r[0] / kInputSize;
        const float cy = anchor.y + r[1] / kInputSize;
        const float w = r[2] / kInputSize;
        const float h = r[3] / kInputSize;

        const cv::Point2f topLeft = toFramePixels(cx - w / 2, cy - h / 2);
        const cv::Point2f bottomRight = toFramePixels(cx + w / 2, cy + h / 2);
        boxes.emplace_back(topLeft.x, topLeft.y,
                           bottomRight.x - topLeft.x, bottomRight.y - topLeft.y);
        scores.push_back(score);

        // Numbers 4-17: the 7 palm points, each an (x, y) offset from the anchor.
        std::vector<cv::Point2f> keypoints;
        for (int k = 0; k < kNumKeypoints; ++k) {
            keypoints.push_back(toFramePixels(anchor.x + r[4 + 2 * k] / kInputSize,
                                              anchor.y + r[5 + 2 * k] / kInputSize));
        }
        keypointSets.push_back(keypoints);
    }

    // Several neighbouring anchors usually all spot the same palm, giving a
    // pile of nearly identical boxes. Non-maximum suppression (NMS) keeps the
    // most confident box and throws away any others that overlap it a lot.
    // `keep` comes back sorted best-first.
    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, scoreThreshold_, nmsThreshold_, keep);

    std::vector<PalmDetection> palms;
    for (int index : keep) {
        PalmDetection palm;
        palm.palmBox = cv::Rect2f(boxes[index]);
        palm.keypoints = keypointSets[index];
        palm.score = scores[index];
        palms.push_back(palm);
    }
    return palms;
}
