# hand-mesh

Goal: a webcam program in C++ that tracks your hand and, eventually, drives a
**virtual 3D hand**. Done so far: step 1 (a box around one hand), step 2
(the hand's 21 joints, in 3D, drawn as a coloured skeleton) and step 4 (a 3D
view of the hand, placed in the room, drawn by our own little renderer).
Step 3 (tracking + smoothing) is yours to write.

## Build and run

From the repository root, with CMake 3.20 or later and OpenCV 4.14 (including
the DNN, HighGUI, and Video I/O modules), build in C++11 mode:

```bash
cmake -S . -B build          # once (or after CMakeLists.txt changes): writes build/
cmake --build build          # every time you change code: compile
./build/hand_box             # run with the Mac's camera
```

If CMake cannot locate OpenCV 4, pass
`-DOpenCV_DIR=/path/to/lib/cmake/opencv4` at configure time. Check for
`hand_box: OpenCV 4.14.0, C++11` in the configure output. CMake also supports
OpenCV 5 for local development and uses C++17 when it finds only that version.
Use a separate build directory when switching OpenCV installations.

Keys in the window: **Q** quit, **S** snapshot (saved in `snapshots/`),
**D** show/hide details: the yellow palm box and its 7 points, and in the top
right corner the 224×224 picture the joint model actually looked at.

In the 3D view (the right half of the window):

| Do | What happens |
|---|---|
| drag with the mouse | circle around the room |
| **+** / **−** | move closer / farther (scrolling may work too) |
| **R** | back to the starting view |
| **C** | stand where the webcam is: the 3D hand should cover the photo hand |
| **A** | spin slowly round and round (dragging stops it) |
| **M** | switch between the solid hand and balls and sticks |

Run on a photo instead of the camera: `./build/hand_box --image some.jpg`
(prints the joints and where the hand is in the room, and writes
`some_result.jpg` plus `some_3d_views.jpg`, the hand from 4 angles and in the
skeleton look, next to the photo).

The first time, macOS asks whether the app you ran it from may use the camera.
Say yes, then run it again.

## What you see

- A **skeleton**: white wrist, then one colour per finger (thumb orange, index
  yellow, middle green, ring blue, pinky purple).
- **Dot size = depth.** Joints closer to the camera than your wrist are drawn
  bigger. Point a finger at the camera and watch its tip grow.
- A **green box** that fits around all 21 joints, labelled with left/right
  hand and how sure the model is.
- On the right, the **3D view**: a solid clay hand in a dark room with a
  floor grid, the webcam (the white pyramid) and its view cone (the long
  grey lines: your hand is only seen inside them). The hand sits where your
  real hand is: move it closer, farther, left or right and the 3D hand moves
  too. Its shadow on the floor and the thin line down to the floor help you
  see where it is. The caption says how far it is from the webcam.

## Files, in reading order

| File | What it is |
|---|---|
| `CMakeLists.txt` | Build recipe: which files make the program, and which parts of OpenCV it needs. |
| `src/PalmDetector.h` | The *menu*: a `PalmDetection` result and a `PalmDetector` class with one main function, `detect()`. Read this before the .cpp. |
| `src/PalmDetector.cpp` | The *kitchen*: how a frame becomes a list of palms (letterbox → network → decode anchors → NMS). |
| `src/HandLandmarker.h` | A `HandLandmarks` result (21 joints on the picture + 21 in metres) and the `HandLandmarker` class. Has a drawing of how the joints are numbered. |
| `src/HandLandmarker.cpp` | How a palm becomes 21 joints: turned square crop → network → map the joints back. |
| `src/HandInRoom.h` | *Where* the hand is in the room: a `WebcamLens` (the pinhole camera) and a `HandInRoom` result (21 joints in metres from the webcam). |
| `src/HandInRoom.cpp` | How: 42 small equations, solved with least squares. Short, and all maths. |
| `src/Renderer3D.h` | Our own 3D renderer: a `Triangle`, a `Mesh` (a list of triangles) and the `Renderer3D` class. Lists the 5 steps of rendering. |
| `src/Renderer3D.cpp` | How: building the hand out of balls, tubes and a palm slab, the viewer's maths, filling triangles with a depth buffer, lighting, mouse and keys. The biggest file; read it in the order its top comment gives. |
| `src/main.cpp` | `main()`, the webcam loop, the 2D drawing, and gluing the camera picture and 3D view side by side. |
| `models/*.onnx` | The two trained networks: Google MediaPipe's palm detector and hand landmark model, converted to ONNX by the [OpenCV Zoo](https://github.com/opencv/opencv_zoo) (Apache 2.0). |

The model distributions and their Apache 2.0 licenses are available from
[OpenCV Zoo (palm detector)](https://github.com/opencv/opencv_zoo/tree/main/models/palm_detection_mediapipe)
and [OpenCV Zoo (hand landmarks)](https://github.com/opencv/opencv_zoo/tree/main/models/handpose_estimation_mediapipe).
Copies of both model licenses are in `models/`.

## What happens each frame

```
webcam frame (1280x720)
  │  main.cpp: mirror it
  ▼
PalmDetector::detect                         "where is a palm, which way does it point?"
  1. letterbox: shrink to fit 192x192, black bars, BGR→RGB, 0-255 → 0.0-1.0
  2. network:   2016 anchors × (palm score, box, 7 palm points)
  3. decode:    keep anchors scoring ≥ 0.5, convert to frame pixels
  4. NMS:       merge near-duplicate boxes, best first
  ▼
HandLandmarker::estimate                     "where is every joint?"
  1. turn:      angle from wrist → middle-finger base, so the fingers point up
  2. crop:      a square 3× the palm, nudged toward the fingers → 224x224
                (one cv::warpAffine does the turn, cut and resize together)
  3. network:   21 joints × (x, y, z) + hand score + left/right + 21 joints in metres
  4. map back:  the inverse transform puts the joints on the frame
  ▼
main.cpp: draw bones + joints, box around the joints, label
  ▼
placeHandInRoom                              "where is the hand in the room?"
  The 21 world joints are the hand's SHAPE (metres, from the hand's middle).
  Find the offset (tx, ty, tz) that makes them land on the 21 picture joints
  through a pinhole camera: 42 equations, 3 unknowns, least squares.
  ▼
Renderer3D::render                           "draw it from anywhere"
  1. build:    balls on joints, tubes on bones, a palm slab -> ~6000 triangles
  2. to eye:   shift + turn every corner so the viewer is at (0,0,0)
  3. project:  screen x = cx + f * x / z   (far = small)
  4. fill:     every pixel inside each triangle; the depth buffer hides
               whatever is behind something already drawn
  5. shade:    brighter where the surface faces the light, plus a highlight
  drawn twice as big, then shrunk (smooth edges)
  ▼
main.cpp: camera picture | 3D view, side by side
```

Why two networks? Finding a hand *anywhere* in a big picture and finding its
joints *precisely* are different jobs. The first network is quick and rough
over the whole frame; the second gets a close-up, upright view and can be
precise.

## C++ ideas you'll meet, and where

- **Header vs source** (`.h` / `.cpp`): the declaration and the definition. `PalmDetector.h` / `.cpp`.
- **`#include`**: paste another file's declarations in. Top of every file.
- **`struct` and `class`**: bundles of data (and functions). `PalmDetection`, `PalmDetector`.
- **Constructor**: the function that runs when an object is created. `PalmDetector::PalmDetector`.
- **`const` and `&` (reference)**: "use the original, don't copy it, don't change it". `detect(const cv::Mat& frameBgr)`.
- **`std::vector<T>`**: a growable list. Used for palms, boxes, scores.
- **`std::array<T, N>`**: a list with a fixed length N. The 21 joints in `HandLandmarks`.
- **Output reference**: `HandLandmarker::estimate` fills a `HandLandmarks` object passed by reference and returns whether it found a hand.
- **`cv::Mat`**: OpenCV's image (really any grid of numbers). Everywhere.
- **Pointers (`const float*`)**: the address of some numbers in memory. Reading the networks' outputs.
- **Lambda (`[&](...) { ... }`)**: a small inline function. `toFramePixels` in `detect()`, `at` in `drawSkeleton`.
- **`std::pair`**: two values grouped together. Each bone in `drawSkeleton` uses the pair's `first` and `second` joints.
- **`try` / `catch` / `throw`**: error handling. `main()` and the constructors.
- **`cv::Vec3f` and `cv::Matx33f`**: a 3D vector and a 3×3 matrix that do maths: `a + b`, `2.0f * a`, `a.dot(b)`, `a.cross(b)`, `matrix * a`. All over `Renderer3D.cpp`.
- **`using Mesh = std::vector<Triangle>;`**: a nickname for a type. `Renderer3D.h`.
- **Copy vs reference in a loop**: `for (Triangle flat : mesh)` gets a *copy* you may change; `for (const Triangle& t : mesh)` reads the original. `drawShadow` vs `render`.
- **`switch` / `case`**: pick one of many branches by value. `handleKey`, `handleMouse`.
- **Callbacks and `void*`**: OpenCV calls *our* function on every mouse event and hands back a pointer we gave it. A lambda with empty `[]` can be that function. `runOnWebcam`.
- **`constexpr`**: a constant known while compiling. The settings at the top of `Renderer3D.cpp`.

Maths ideas:

- The **affine transform**, a 2×3 matrix that moves, turns and resizes points
  in one step. See the top of `HandLandmarker.cpp`.
- The **pinhole camera**: `x = cx + f * X / Z`. Dividing by the distance is
  what makes far things small. `HandInRoom.h`.
- **Least squares**: more equations than unknowns, so find the answer that is
  least wrong overall. `HandInRoom.cpp`.
- **Dot and cross products**: the dot product says how much two arrows point
  the same way (lighting); the cross product makes an arrow at right angles to
  two others (the tube's sides, the palm's facing, the viewer's "right").
- A **rotation matrix** whose rows are the viewer's right / down / forward
  arrows. `setUpEye` in `Renderer3D.cpp`.
- The **depth buffer** (z-buffer) and **barycentric weights**: how a pixel
  knows whether it's inside a triangle, and what's in front. `fillTriangle`.

## Things to try (good first edits)

1. In `HandLandmarker.h`, change `kCropScale` (3.0) to 2.0 or 4.0, rebuild,
   press **D** and watch the "model's view". Too small cuts off fingertips;
   too big makes the hand tiny and the joints sloppy.
2. Change the depth effect: in `drawSkeleton` (`main.cpp`), the `/ 12.0f`
   controls how much dot size reacts to depth.
3. Change `scoreThreshold` (the `0.8f` default in `HandLandmarker.h`). Lower
   keeps the skeleton in worse light but sometimes draws a "hand" that isn't.
4. The joints jitter a little frame to frame. Smooth them: keep last frame's
   joints and blend, e.g. `new = 0.7 * old + 0.3 * detected`. (The 3D view
   makes the jitter, especially in distance, very easy to see.)
5. Measure your webcam. Hold your hand 50 cm from the camera (use a ruler)
   and read the distance in the 3D view. If it says less, lower
   `kWebcamFovDegrees` in `HandInRoom.h`; if more, raise it.
6. In `Renderer3D.cpp`: set `kSupersample` to 1 (jagged edges) or 3;
   `kPalmPuffiness` to 0 (flat plate palm); make the fingers fatter in
   `kSolidJointRadius`; move the light with `kTowardLight`; change the solid
   colour `kClay` (Blue, Green, Red).

## Roadmap to the virtual hand

1. ✅ Box around one hand (palm detector).
2. ✅ **21 hand landmarks**: a turned crop from the palm, run through the OpenCV
   Zoo *handpose* model. Every joint in (x, y, z), plus real-world metres.
3. **Tracking**: reuse last frame's joints to place this frame's crop, and
   only rerun the palm detector when the hand is lost (faster and steadier).
   Add smoothing.
4. ✅ **3D view**: the hand placed in the room (least squares through a
   pinhole camera) and drawn by our own CPU renderer (triangles, depth
   buffer, lighting) that you can spin with the mouse. Done before step 3.
5. **Mesh**: attach a hand mesh to that skeleton (skinning), so the mesh moves
   with your fingers.
