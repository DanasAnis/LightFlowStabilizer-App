cmake_minimum_required(VERSION 3.16)
project(LightFlowStabilizerApp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(ENABLE_NATIVE_OPT "Enable -march=native SIMD tuning for local builds" ON)

find_package(Threads REQUIRED)
find_package(OpenGL REQUIRED)

# OpenCV: core computer-vision modules only
find_package(OpenCV REQUIRED COMPONENTS core imgproc video calib3d)

# Vulkan Compute GPU acceleration (dynamically loaded via libvulkan at runtime)
find_path(VULKAN_INCLUDE_DIR vulkan/vulkan.h)
set(WARP_SPV_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/src/warp_frame_spv.h")

# SDL2 & FFmpeg discovery: supports both pkg-config (Linux/macOS) and explicit roots (Windows CI)
set(SDL2_INCLUDE_DIRS_FINAL "")
set(SDL2_LIBS_FINAL "")
set(FFMPEG_INCLUDE_DIRS_FINAL "")
set(FFMPEG_LIBS_FINAL "")

if(WIN32)
    # SDL2 via SDL2_DIR / SDL2_ROOT or find_package(SDL2)
    if(DEFINED SDL2_ROOT AND EXISTS "${SDL2_ROOT}/include")
        set(SDL2_INCLUDE_DIRS_FINAL "${SDL2_ROOT}/include")
        find_library(SDL2_LIB_FILE NAMES SDL2 PATHS "${SDL2_ROOT}/lib/x64" "${SDL2_ROOT}/lib" REQUIRED NO_DEFAULT_PATH)
        set(SDL2_LIBS_FINAL "${SDL2_LIB_FILE}")
    else()
        find_package(SDL2 REQUIRED)
        if(TARGET SDL2::SDL2)
            set(SDL2_LIBS_FINAL SDL2::SDL2)
        else()
            set(SDL2_INCLUDE_DIRS_FINAL ${SDL2_INCLUDE_DIRS})
            set(SDL2_LIBS_FINAL ${SDL2_LIBRARIES})
        endif()
    endif()

    # FFmpeg via FFMPEG_ROOT
    if(DEFINED FFMPEG_ROOT AND EXISTS "${FFMPEG_ROOT}/include")
        set(FFMPEG_INCLUDE_DIRS_FINAL "${FFMPEG_ROOT}/include")
        foreach(ffcomp avformat avcodec avutil swscale)
            find_library(FF_${ffcomp}_LIB NAMES ${ffcomp} PATHS "${FFMPEG_ROOT}/lib" REQUIRED NO_DEFAULT_PATH)
            list(APPEND FFMPEG_LIBS_FINAL "${FF_${ffcomp}_LIB}")
        endforeach()
    else()
        find_package(PkgConfig REQUIRED)
        pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavformat libavcodec libavutil libswscale)
        set(FFMPEG_LIBS_FINAL PkgConfig::FFMPEG)
    endif()
else()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(SDL2 REQUIRED IMPORTED_TARGET sdl2)
    pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavformat libavcodec libavutil libswscale)
    set(SDL2_LIBS_FINAL PkgConfig::SDL2)
    set(FFMPEG_LIBS_FINAL PkgConfig::FFMPEG)
endif()

set(IMGUI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui")
set(IMGUI_SOURCES
    "${IMGUI_DIR}/imgui.cpp"
    "${IMGUI_DIR}/imgui_draw.cpp"
    "${IMGUI_DIR}/imgui_tables.cpp"
    "${IMGUI_DIR}/imgui_widgets.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_sdl2.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp"
)

set(LIGHTFLOW_CORE_SOURCES
    src/MotionTracker.cpp
    src/PathSolver.cpp
    src/FrameWarper.cpp
    src/GpuWarperCuda.cpp
    src/GpuWarperGL.cpp
    src/GpuWarperVulkan.cpp
)

add_executable(LightFlowStabilizer
    ${LIGHTFLOW_CORE_SOURCES}
    ${IMGUI_SOURCES}
    app/VideoIO.cpp
    app/LightFlowApp.cpp
)

target_include_directories(LightFlowStabilizer PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/app"
    "${IMGUI_DIR}"
    "${IMGUI_DIR}/backends"
    ${OpenCV_INCLUDE_DIRS}
    ${SDL2_INCLUDE_DIRS_FINAL}
    ${FFMPEG_INCLUDE_DIRS_FINAL}
)

target_link_libraries(LightFlowStabilizer PRIVATE
    ${OpenCV_LIBS}
    ${SDL2_LIBS_FINAL}
    ${FFMPEG_LIBS_FINAL}
    OpenGL::GL
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

if(WIN32)
    target_link_libraries(LightFlowStabilizer PRIVATE comdlg32 shell32 ole32 user32 gdi32)
    if(MSVC)
        # Keep GUI app clean (no flashing console on double-click) while still using standard main()
        set_target_properties(LightFlowStabilizer PROPERTIES WIN32_EXECUTABLE TRUE)
        target_link_options(LightFlowStabilizer PRIVATE /ENTRY:mainCRTStartup)
    endif()
elseif(APPLE)
    find_library(COCOA_FRAMEWORK Cocoa REQUIRED)
    find_library(COREFOUNDATION_FRAMEWORK CoreFoundation REQUIRED)
    target_link_libraries(LightFlowStabilizer PRIVATE "${COCOA_FRAMEWORK}" "${COREFOUNDATION_FRAMEWORK}")
endif()

if(VULKAN_INCLUDE_DIR AND EXISTS "${WARP_SPV_HEADER}")
    message(STATUS "LightFlowStabilizer App: Vulkan Compute GPU support ENABLED")
    target_compile_definitions(LightFlowStabilizer PRIVATE LFSTAB_HAS_VULKAN=1)
    target_include_directories(LightFlowStabilizer PRIVATE "${VULKAN_INCLUDE_DIR}")
else()
    message(STATUS "LightFlowStabilizer App: Building with CUDA / OpenGL / Fast Multi-Core CPU")
endif()

if(MSVC)
    target_compile_options(LightFlowStabilizer PRIVATE /O2 /W3 /EHsc /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(LightFlowStabilizer PRIVATE
        -O3
        -Wall
        -Wextra
        -Wno-unused-parameter
    )
    if(ENABLE_NATIVE_OPT AND NOT CMAKE_CROSSCOMPILING)
        target_compile_options(LightFlowStabilizer PRIVATE -march=native)
    endif()
endif()
