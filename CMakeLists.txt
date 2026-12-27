cmake_minimum_required(VERSION 3.11)
project(necta)
option(NECTAR_CAPTURE "Build the Alkeria camera UI" ON)
option(NECTAR_CUDA "Build the CUDA postprocessing module" OFF)

if(NECTAR_CUDA)
    cmake_minimum_required(VERSION 3.18)
    enable_language(CUDA)
    add_subdirectory(src/postprocess)
endif()
if(NOT NECTAR_CAPTURE)
    return()
endif()

set(OpenGL_GL_PREFERENCE GLVND)

find_package(OpenGL REQUIRED)
find_package(SDL2 REQUIRED)
find_package(JPEG REQUIRED)
set(NECTA_INCLUDE_DIRS
	${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third-party
    ${OPENGL_INCLUDE_DIR}
    ${SDL2_INCLUDE_DIRS}
    ${JPEG_INCLUDE_DIR}
    /usr/include/libalkusb3/
)
set(NECTA_LIBRARIES
    ${OPENGL_LIBRARIES}
    ${SDL2_LIBRARIES}
    ${JPEG_LIBRARIES}
    /usr/lib/libalkusb3.so.1.13.0
)

################################################################

set(CMAKE_CXX_FLAGS         "${CMAKE_CXX_FLAGS} -std=c++17")
set(CMAKE_CXX_FLAGS_DEBUG   "${CMAKE_CXX_FLAGS_DEBUG} -Og -g -Wall")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -march=native")

################################################################

include_directories(${NECTA_INCLUDE_DIRS})
link_directories(${NECTA_LIBRARY_DIRS})

include_directories(imgui)
set(IMGUI_SOURCES
    imgui/imgui.cpp
    imgui/imgui_draw.cpp
    imgui/imgui_impl_opengl3.cpp
    imgui/imgui_impl_sdl2.cpp
    imgui/imgui_tables.cpp
    imgui/imgui_widgets.cpp
)

add_executable(necta
    ${IMGUI_SOURCES}
    src/main.cpp
    src/calibration.cpp
    src/review.cpp
    src/stack_image.cpp
    src/stack_viewer.cpp
    src/postprocess_job.cpp
    src/utils.cpp
)
if(NECTAR_CUDA)
    set(default_postprocess "${CMAKE_BINARY_DIR}/nectar-postprocess")
else()
    set(default_postprocess "${PROJECT_SOURCE_DIR}/build/cuda/nectar-postprocess")
endif()
set(NECTAR_POSTPROCESS "${default_postprocess}" CACHE FILEPATH "CUDA launcher for capture review")
target_compile_definitions(necta PRIVATE NECTAR_POSTPROCESS="${NECTAR_POSTPROCESS}")

find_library(DW_LIB dw)
target_link_libraries(necta ${NECTA_LIBRARIES})

if(DW_LIB)
    target_compile_definitions(necta PRIVATE BACKWARD_HAS_DW=1)
    target_link_libraries(necta ${DW_LIB})
endif()
