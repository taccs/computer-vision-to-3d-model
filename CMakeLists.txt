# CMake is a "build system generator": it reads this file and writes the real
# build instructions (Makefiles) that turn our .cpp files into a program.
cmake_minimum_required(VERSION 3.20)
project(hand_mesh LANGUAGES CXX)

# Use C++11 with OpenCV 4. OpenCV 5 headers require C++17.
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Write build/compile_commands.json: a list of exactly how each file is
# compiled. VS Code reads it so it knows where OpenCV's headers are.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# "Release" turns on compiler optimisations. The neural network runs much
# faster this way. (Use -DCMAKE_BUILD_TYPE=Debug when you want to debug.)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Find the OpenCV that Homebrew installed. We only ask for the parts we use:
#   core      - cv::Mat (images) and basic math
#   imgproc   - resize, colour conversion, drawing boxes
#   imgcodecs - reading/writing .jpg files
#   videoio   - the webcam
#   highgui   - the on-screen window and keyboard input
#   dnn       - running the trained neural network
set(hand_mesh_opencv_components core imgproc imgcodecs videoio highgui dnn)
find_package(OpenCV 4 QUIET COMPONENTS ${hand_mesh_opencv_components})
if(NOT OpenCV_FOUND)
  # Geometry is in imgproc in OpenCV 4 and a separate module in OpenCV 5.
  find_package(OpenCV 5 REQUIRED COMPONENTS ${hand_mesh_opencv_components} geometry)
  set(CMAKE_CXX_STANDARD 17)
endif()
message(STATUS "hand_box: OpenCV ${OpenCV_VERSION}, C++${CMAKE_CXX_STANDARD}")

# Our program is called `hand_box` and is built from these source files.
add_executable(hand_box
  src/main.cpp
  src/PalmDetector.cpp
  src/HandLandmarker.cpp
  src/HandInRoom.cpp
  src/Renderer3D.cpp
)

target_include_directories(hand_box PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(hand_box PRIVATE ${OpenCV_LIBS})

# Bake the absolute path of the models/ folder into the program, so it finds
# the model no matter which folder you run it from.
target_compile_definitions(hand_box PRIVATE
  HAND_MESH_MODEL_DIR="${CMAKE_SOURCE_DIR}/models"
)

# Show warnings: the compiler is a good teacher.
target_compile_options(hand_box PRIVATE -Wall -Wextra)
