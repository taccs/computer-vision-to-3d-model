// main.cpp
// -----------------------------------------------------------------------------
// The program starts here, in main(). It:
//   1. loads the two neural networks (palm detector + hand landmarker),
//   2. opens the webcam,
//   3. forever: grab a frame -> find the palm -> find the 21 joints ->
//      draw the hand skeleton and a box around it -> place the hand in the
//      room -> draw the 3D view -> show both side by side, until Q.
//
// Usage:
//   ./build/hand_box                 webcam (camera 0)
//   ./build/hand_box --camera 1      a different camera
//   ./build/hand_box --image a.jpg   run once on a photo, save a_result.jpg
//                                    and a_3d_views.jpg (4 angles)
//
// Keys in the window:
//   Q or Esc  quit
//   S         save a snapshot to snapshots/
//   D         show/hide details: the palm box, its 7 points, and (top right)
//             the 224x224 picture the joint model actually looked at
// In the 3D view (right half):
//   drag      turn the view          +/-  zoom
//   R         back to the start view C    look through the webcam
//   A         spin slowly            M    solid hand / balls and sticks
// -----------------------------------------------------------------------------
#include "HandInRoom.h"
#include "HandLandmarker.h"
#include "PalmDetector.h"
#include "Renderer3D.h"

#include <opencv2/highgui.hpp>    // windows, keyboard
#include <opencv2/imgcodecs.hpp>  // imread / imwrite
#include <opencv2/imgproc.hpp>    // drawing
#include <opencv2/videoio.hpp>    // webcam

#include <algorithm>   // std::clamp, std::min, std::max
#include <chrono>      // timestamps for snapshot names
#include <filesystem>  // creating folders, building file names
#include <iostream>    // std::cout (print to the terminal)
#include <optional>
#include <string>
#include <vector>

// `namespace fs = ...` is a nickname so we can type fs:: instead of std::filesystem::
namespace fs = std::filesystem;

// Things only this file uses go in an "anonymous namespace": it keeps their
// names private to main.cpp.
namespace {

const char* kWindowName = "hand-mesh";

// The window: the camera picture on the left, shrunk to kViewHeight pixels
// tall, and the 3D view on the right, kPanelWidth x kViewHeight. Together
// about 1440 x 540, which fits a MacBook screen. (The finger colours and
// jointColour() now live in HandLandmarker.h, shared with the 3D view.)
constexpr int kViewHeight = 540;
constexpr int kPanelWidth = 480;

// Colours are (Blue, Green, Red) in OpenCV.
const cv::Scalar kGreen(80, 220, 80);
const cv::Scalar kYellow(0, 215, 255);
const cv::Scalar kWhite(255, 255, 255);

// The smallest upright box around all 21 joints, plus a little margin so it
// doesn't cut through the fingertips.
cv::Rect handBoxFromJoints(const HandLandmarks& hand, const cv::Size& frameSize) {
    // Start with the wrist, then stretch to include every other joint.
    // (z is ignored: a box on the picture is 2D.)
    float minX = hand.image[0].x, maxX = minX;
    float minY = hand.image[0].y, maxY = minY;
    for (const cv::Point3f& joint : hand.image) {
        minX = std::min(minX, joint.x);
        maxX = std::max(maxX, joint.x);
        minY = std::min(minY, joint.y);
        maxY = std::max(maxY, joint.y);
    }
    const cv::Rect tight(cv::Point(static_cast<int>(minX), static_cast<int>(minY)),
                         cv::Point(static_cast<int>(maxX), static_cast<int>(maxY)));
    const int margin = std::max(tight.width, tight.height) / 10;
    const cv::Rect padded(tight.x - margin, tight.y - margin,
                          tight.width + 2 * margin, tight.height + 2 * margin);
    // `&` with the frame rectangle clips it so it never leaves the picture.
    return padded & cv::Rect(cv::Point(0, 0), frameSize);
}

// --- Drawing -------------------------------------------------------------------
void drawLabel(cv::Mat& image, const std::string& text, cv::Point origin,
               const cv::Scalar& colour) {
    // A filled background rectangle makes text readable on any picture.
    int baseline = 0;
    const cv::Size size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.6, 2, &baseline);
    origin.y = std::max(origin.y, size.height + 6);
    cv::rectangle(image, origin + cv::Point(0, baseline),
                  origin + cv::Point(size.width + 8, -size.height - 6), colour,
                  cv::FILLED);
    cv::putText(image, text, origin + cv::Point(4, -3), cv::FONT_HERSHEY_SIMPLEX,
                0.6, cv::Scalar(0, 0, 0), 2, cv::LINE_AA);
}

void drawPalmDetails(cv::Mat& image, const PalmDetection& palm) {
    cv::rectangle(image, cv::Rect(palm.palmBox), kYellow, 1);
    for (size_t i = 0; i < palm.keypoints.size(); ++i) {
        cv::circle(image, palm.keypoints[i], 4, kYellow, cv::FILLED);
        cv::putText(image, std::to_string(i), palm.keypoints[i] + cv::Point2f(6, -6),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, kYellow, 1, cv::LINE_AA);
    }
}

void drawSkeleton(cv::Mat& image, const HandLandmarks& hand) {
    // A lambda that drops z to get a 2D point for drawing.
    auto at = [&](int joint) {
        return cv::Point2f(hand.image[joint].x, hand.image[joint].y);
    };

    // Bones first, so the joint dots sit on top of them.
    // `const auto& [from, to]` unpacks each pair into two names.
    for (const auto& [from, to] : kHandBones) {
        cv::line(image, at(from), at(to), jointColour(to), 3, cv::LINE_AA);
    }

    // Joints. Size shows DEPTH: z < 0 means closer to the camera than the
    // wrist, so draw it bigger. std::clamp keeps the radius between 3 and 12.
    for (int i = 0; i < kNumHandJoints; ++i) {
        const float z = hand.image[i].z;
        const int radius = static_cast<int>(std::clamp(6.0f - z / 12.0f, 3.0f, 12.0f));
        cv::circle(image, at(i), radius, jointColour(i), cv::FILLED, cv::LINE_AA);
        cv::circle(image, at(i), radius, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    }
}

// Paste the joint model's 224x224 input into the top-right corner.
void drawCropPreview(cv::Mat& image, const cv::Mat& crop) {
    if (crop.empty() || image.cols < crop.cols + 20 || image.rows < crop.rows + 20) {
        return;
    }
    const cv::Rect where(image.cols - crop.cols - 10, 10, crop.cols, crop.rows);
    crop.copyTo(image(where));  // image(where) = "the part of image inside where"
    cv::rectangle(image, where, kWhite, 1);
    drawLabel(image, "model's view", where.tl() + cv::Point(0, where.height + 22), kWhite);
}

// The whole per-frame job: palm -> joints -> drawing.
// Returns the hand's joints, or std::nullopt if there was no hand.
std::optional<HandLandmarks> processFrame(PalmDetector& palmDetector,
                                          HandLandmarker& landmarker, cv::Mat& frame,
                                          bool showDetails) {
    const std::vector<PalmDetection> palms = palmDetector.detect(frame);
    if (palms.empty()) {
        return std::nullopt;
    }
    // We only want ONE hand: use the most confident palm.
    const PalmDetection& palm = palms[0];

    // `estimate` returns an std::optional: either a HandLandmarks, or
    // nothing. `if (hand)` asks "did we get one?", and `*hand` / `hand->`
    // reach the value inside.
    const std::optional<HandLandmarks> hand = landmarker.estimate(frame, palm);

    if (showDetails) {
        drawPalmDetails(frame, palm);
        drawCropPreview(frame, landmarker.lastCrop());
    }
    if (!hand) {
        return std::nullopt;  // a palm-ish thing, but the joint model said "not a hand"
    }

    drawSkeleton(frame, *hand);
    const cv::Rect box = handBoxFromJoints(*hand, frame.size());
    cv::rectangle(frame, box, kGreen, 2);
    drawLabel(frame,
              cv::format("%s hand %.0f%%", hand->isRightHand() ? "right" : "left",
                         hand->score * 100),
              box.tl(), kGreen);
    return hand;
}

// Put the camera picture (shrunk to kViewHeight tall) and the 3D panel side
// by side in one picture. cv::hconcat glues pictures of the same height.
cv::Mat sideBySide(const cv::Mat& frame, const cv::Mat& panel) {
    const double scale = static_cast<double>(kViewHeight) / frame.rows;
    cv::Mat smallFrame;
    cv::resize(frame, smallFrame, cv::Size(cvRound(frame.cols * scale), kViewHeight), 0, 0,
               cv::INTER_AREA);
    cv::Mat canvas;
    cv::hconcat(smallFrame, panel, canvas);
    return canvas;
}

// Where the hand is in the room, if there is a hand.
std::optional<HandInRoom> placeIfFound(const std::optional<HandLandmarks>& hand,
                                       const WebcamLens& lens) {
    if (!hand) {
        return std::nullopt;
    }
    return placeHandInRoom(*hand, lens);
}

// --- Photo mode ----------------------------------------------------------------
int runOnImage(PalmDetector& palmDetector, HandLandmarker& landmarker,
               const std::string& imagePath) {
    cv::Mat image = cv::imread(imagePath);
    if (image.empty()) {
        std::cerr << "Could not read image: " << imagePath << "\n";
        return 1;
    }

    // Find (and draw) the hand, then print what the models found, so we can
    // check them without a camera.
    const std::optional<HandLandmarks> hand =
        processFrame(palmDetector, landmarker, image, /*showDetails=*/true);
    if (hand) {
        std::cout << "Hand score " << hand->score << ", right-handness "
                  << hand->rightHandness << "\n";
        const int show[] = {0, 4, 8, 12, 16, 20};  // wrist + fingertips
        const char* names[] = {"wrist", "thumb tip", "index tip",
                               "middle tip", "ring tip", "pinky tip"};
        for (int k = 0; k < 6; ++k) {
            const cv::Point3f& p = hand->image[show[k]];
            const cv::Point3f& w = hand->world[show[k]];
            std::cout << cv::format("  %-10s picture (%6.1f, %6.1f, z %6.1f)"
                                    "   world (%6.3f, %6.3f, %6.3f) m\n",
                                    names[k], p.x, p.y, p.z, w.x, w.y, w.z);
        }
    } else {
        std::cout << "No hand found.\n";
    }

    // Place the hand in the room.
    const WebcamLens lens = guessWebcamLens(image.size());
    const std::optional<HandInRoom> placed = placeIfFound(hand, lens);
    if (placed) {
        const cv::Vec3f& t = placed->offset;
        std::cout << cv::format("Hand in the room: %+.1f cm right, %+.1f cm down, %.1f cm out "
                                "(%.0f cm away); joints fit to %.1f px\n",
                                t[0] * 100, t[1] * 100, t[2] * 100, cv::norm(t) * 100,
                                placed->fitErrorPixels);
    }

    // The 3D view, timed with OpenCV's stopwatch.
    Renderer3D renderer(cv::Size(kPanelWidth, kViewHeight));
    cv::TickMeter timer;
    timer.start();
    const cv::Mat panel = renderer.render(placed, lens);
    timer.stop();
    std::cout << cv::format("3D view drawn in %.1f ms\n", timer.getTimeMilli());

    const fs::path in(imagePath);
    const fs::path out = in.parent_path() / (in.stem().string() + "_result.jpg");
    cv::imwrite(out.string(), sideBySide(image, panel));
    std::cout << "Saved " << out << "\n";

    // The same hand from 4 angles, and in the skeleton look, side by side:
    // proof it really is 3D.
    std::vector<cv::Mat> pictures;
    auto snap = [&](const char* name) {
        cv::Mat picture = renderer.render(placed, lens);
        drawLabel(picture, name, cv::Point(10, 80), kWhite);
        pictures.push_back(picture);
    };
    renderer.lookThroughWebcam();
    snap("webcam's view");
    renderer.resetView();
    snap("start view");
    renderer.setView(90, 10, 0.9f);
    snap("from the side");
    renderer.setView(0, 80, 0.9f);
    snap("from above");
    renderer.resetView();
    renderer.setSolidLook(false);
    snap("skeleton look");
    cv::Mat strip;
    cv::hconcat(pictures, strip);
    const fs::path viewsOut = in.parent_path() / (in.stem().string() + "_3d_views.jpg");
    cv::imwrite(viewsOut.string(), strip);
    std::cout << "Saved " << viewsOut << "\n";
    return 0;
}

// --- Webcam mode ---------------------------------------------------------------
int runOnWebcam(PalmDetector& palmDetector, HandLandmarker& landmarker, int cameraIndex) {
    // CAP_AVFOUNDATION = use macOS's own camera system.
    cv::VideoCapture camera(cameraIndex, cv::CAP_AVFOUNDATION);
    if (!camera.isOpened()) {
        std::cerr << "Could not open camera " << cameraIndex << ".\n"
                  << "If macOS asked for camera access, allow it and run again.\n"
                  << "Otherwise: System Settings > Privacy & Security > Camera,\n"
                  << "and switch on the app you ran this from (Terminal / Claude).\n";
        return 1;
    }
    camera.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    camera.set(cv::CAP_PROP_FRAME_HEIGHT, 720);

    cv::namedWindow(kWindowName, cv::WINDOW_AUTOSIZE);
    std::cout << "Camera open. Keys: Q quit, S snapshot, D details.\n"
              << "3D view: drag to turn, +/- zoom, R reset, C webcam's view, A spin, M look.\n";

    Renderer3D renderer(cv::Size(kPanelWidth, kViewHeight));

    // THE MOUSE. OpenCV calls a function of ours on every mouse event, and
    // hands back a pointer we give it (`void*` = "a pointer to anything").
    // We give it this little struct, so the function can reach the renderer
    // and knows where the 3D panel starts in the window.
    struct MouseContext {
        Renderer3D* renderer;
        int panelLeft;  // x where the 3D panel starts (the camera picture's width)
    };
    MouseContext mouse{&renderer, 0};
    // A lambda with an empty [] (it captures nothing) can be used where OpenCV
    // wants a plain function.
    cv::setMouseCallback(
        kWindowName,
        [](int event, int x, int y, int flags, void* userdata) {
            auto* context = static_cast<MouseContext*>(userdata);
            context->renderer->handleMouse(event, x - context->panelLeft, y, flags);
        },
        &mouse);

    bool showDetails = false;
    double fps = 0.0;
    cv::TickMeter timer;  // OpenCV's stopwatch
    cv::Mat frame;
    int emptyFramesInARow = 0;

    while (true) {
        timer.reset();
        timer.start();

        camera >> frame;  // grab the next picture from the webcam
        if (frame.empty()) {
            // The first few frames can be empty while the camera warms up.
            if (++emptyFramesInARow > 100) {
                std::cerr << "The camera stopped sending pictures.\n";
                break;
            }
            cv::waitKey(10);
            continue;
        }
        emptyFramesInARow = 0;

        // Mirror the picture so it moves like a mirror (raise your right
        // hand, the one on the right goes up). Feels much more natural, and
        // it's what the joint model's left/right guess expects.
        cv::flip(frame, frame, 1);

        const std::optional<HandLandmarks> hand =
            processFrame(palmDetector, landmarker, frame, showDetails);
        if (!hand) {
            drawLabel(frame, "no hand", cv::Point(10, 60), kWhite);
        }

        // Step 4: put the hand in the room, draw it in 3D, glue the two views
        // together.
        const WebcamLens lens = guessWebcamLens(frame.size());
        const cv::Mat panel = renderer.render(placeIfFound(hand, lens), lens);

        timer.stop();
        // Smooth the FPS number so it doesn't flicker: 90% old, 10% new.
        const double instantFps = 1.0 / timer.getTimeSec();
        fps = (fps == 0.0) ? instantFps : 0.9 * fps + 0.1 * instantFps;
        drawLabel(frame, cv::format("%.0f fps", fps), cv::Point(10, 25), kWhite);

        const cv::Mat canvas = sideBySide(frame, panel);
        mouse.panelLeft = canvas.cols - panel.cols;
        cv::imshow(kWindowName, canvas);

        // waitKey(1): wait up to 1 ms for a key AND let the window redraw.
        // Without it, the window never appears.
        const int key = cv::waitKey(1) & 0xFF;
        if (key == 'q' || key == 'Q' || key == 27 /* Esc */) {
            break;
        }
        if (key == 'd' || key == 'D') {
            showDetails = !showDetails;
        }
        renderer.handleKey(key);  // R, C, A, M, +, - (ignores the others)
        if (key == 's' || key == 'S') {
            fs::create_directories("snapshots");
            const auto stamp = std::chrono::system_clock::now().time_since_epoch().count();
            const std::string path = "snapshots/snap_" + std::to_string(stamp) + ".jpg";
            cv::imwrite(path, canvas);
            std::cout << "Saved " << fs::absolute(path) << "\n";
        }
        // Closing the window with its red button also quits.
        if (cv::getWindowProperty(kWindowName, cv::WND_PROP_VISIBLE) < 1) {
            break;
        }
    }

    cv::destroyAllWindows();
    return 0;
}

}  // namespace

// argc = how many words were typed on the command line, argv = those words.
int main(int argc, char** argv) {
    const std::string modelDir = HAND_MESH_MODEL_DIR;
    std::string palmModelPath = modelDir + "/palm_detection_mediapipe_2023feb.onnx";
    std::string handModelPath = modelDir + "/handpose_estimation_mediapipe_2023feb.onnx";
    std::string imagePath;
    int cameraIndex = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool hasValue = (i + 1 < argc);
        if (arg == "--image" && hasValue) {
            imagePath = argv[++i];
        } else if (arg == "--camera" && hasValue) {
            cameraIndex = std::stoi(argv[++i]);
        } else {
            std::cerr << "Usage: hand_box [--camera N] [--image photo.jpg]\n";
            return 1;
        }
    }

    // try/catch: if anything inside `try` throws an error, jump to `catch`
    // and print it, instead of crashing with a confusing message.
    try {
        PalmDetector palmDetector(palmModelPath);
        HandLandmarker landmarker(handModelPath);
        if (!imagePath.empty()) {
            return runOnImage(palmDetector, landmarker, imagePath);
        }
        return runOnWebcam(palmDetector, landmarker, cameraIndex);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
    }
}
