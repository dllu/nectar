find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_hint OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
find_package(pybind11 CONFIG REQUIRED HINTS "${pybind11_hint}")

add_library(nectar_renderer STATIC render.cu display.cu registration.cu)
set_target_properties(nectar_renderer PROPERTIES
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
# Keep the same order of operations as the reference on the long sensor grid.
target_compile_options(nectar_renderer PRIVATE --fmad=false)

pybind11_add_module(_nectar_cuda NO_EXTRAS bindings.cpp)
target_compile_features(_nectar_cuda PRIVATE cxx_std_17)
target_link_libraries(_nectar_cuda PRIVATE nectar_renderer)
set_target_properties(_nectar_cuda PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
configure_file(launcher.sh.in "${CMAKE_BINARY_DIR}/nectar-postprocess" @ONLY)
