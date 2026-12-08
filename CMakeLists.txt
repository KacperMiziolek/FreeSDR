cmake_minimum_required(VERSION 3.20)
project(sdr_processor VERSION 1.0.0 LANGUAGES CXX C)

# C++20 standard configuration
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Strict compiler warnings
add_library(sdr_warnings INTERFACE)
target_compile_options(sdr_warnings INTERFACE
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    -Wsign-conversion
    -Wshadow
    -Wnon-virtual-dtor
    -Wcast-align
    -Wunused
    -Woverloaded-virtual
)

# Sanitizer options
option(ENABLE_ASAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(ENABLE_TSAN "Enable ThreadSanitizer" OFF)

if(ENABLE_ASAN AND ENABLE_TSAN)
    message(FATAL_ERROR "ASan and TSan cannot be enabled simultaneously.")
endif()

if(ENABLE_ASAN)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

if(ENABLE_TSAN)
    add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
    add_link_options(-fsanitize=thread)
endif()

# macOS Homebrew LLVM libc++ RPATH helper
if(APPLE AND CMAKE_CXX_COMPILER MATCHES "^/opt/homebrew/opt/llvm/")
    link_directories(/opt/homebrew/opt/llvm/lib/c++ /opt/homebrew/opt/llvm/lib)
    list(APPEND CMAKE_BUILD_RPATH /opt/homebrew/opt/llvm/lib/c++ /opt/homebrew/opt/llvm/lib)
endif()

# Threads and C++20 std::jthread / std::stop_token check
find_package(Threads REQUIRED)

include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_LIBRARIES Threads::Threads)
check_cxx_source_compiles("
    #include <stop_token>
    #include <thread>
    int main() {
        std::jthread worker([](std::stop_token st) { (void)st.stop_requested(); });
        return 0;
    }
" SDR_HAVE_NATIVE_JTHREAD)

if(NOT SDR_HAVE_NATIVE_JTHREAD)
    set(CMAKE_REQUIRED_FLAGS "-fexperimental-library")
    check_cxx_source_compiles("
        #include <stop_token>
        #include <thread>
        int main() {
            std::jthread worker([](std::stop_token st) { (void)st.stop_requested(); });
            return 0;
        }
    " SDR_HAVE_EXPERIMENTAL_JTHREAD)
    unset(CMAKE_REQUIRED_FLAGS)

    if(SDR_HAVE_EXPERIMENTAL_JTHREAD)
        message(STATUS "C++20 std::jthread enabled via -fexperimental-library")
        add_compile_options(-fexperimental-library)
        add_link_options(-fexperimental-library)
    else()
        message(FATAL_ERROR
            "Active C++ compiler (${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}) does not support C++20 std::jthread / <stop_token>."
        )
    endif()
endif()
unset(CMAKE_REQUIRED_LIBRARIES)

# Build options
option(BUILD_BENCHMARK "Build headless FFT benchmark executables" ON)
option(ENABLE_RTLSDR "Enable physical RTL-SDR hardware driver" OFF)

# Optional FFTW3 single-precision discovery
find_library(FFTW3F_LIBRARY
    NAMES libfftw3f.so.3 fftw3f libfftw3f
    PATHS
        /opt/homebrew/opt/fftw/lib
        /opt/homebrew/lib
        /usr/local/opt/fftw/lib
        /usr/lib64 /lib64 /usr/lib /usr/local/lib64 /usr/local/lib
)

set(_sdr_default_enable_fftw OFF)
if(FFTW3F_LIBRARY)
    set(_sdr_default_enable_fftw ON)
endif()
option(ENABLE_FFTW "Enable optional FFTW3 single-precision backend" ${_sdr_default_enable_fftw})

if(ENABLE_FFTW)
    if(NOT FFTW3F_LIBRARY)
        message(FATAL_ERROR
            "ENABLE_FFTW is ON, but FFTW3 single-precision library (libfftw3f) was not found. "
            "Install libfftw3f or reconfigure with -DENABLE_FFTW=OFF."
        )
    endif()

    find_path(FFTW3F_INCLUDE_DIR
        NAMES fftw3.h
        PATHS
            /opt/homebrew/opt/fftw/include
            /opt/homebrew/include
            /usr/local/opt/fftw/include
            /usr/include /usr/local/include
    )

    if(NOT FFTW3F_INCLUDE_DIR)
        set(FFTW3F_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/fftw3")
        message(STATUS "FFTW3: Using fallback header from ${FFTW3F_INCLUDE_DIR}")
    else()
        message(STATUS "FFTW3: Found system header at ${FFTW3F_INCLUDE_DIR}")
    endif()

    add_library(FFTW3::fftw3f UNKNOWN IMPORTED)
    set_target_properties(FFTW3::fftw3f PROPERTIES
        IMPORTED_LOCATION "${FFTW3F_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${FFTW3F_INCLUDE_DIR}"
    )
    message(STATUS "FFTW3: Configured imported target FFTW3::fftw3f -> ${FFTW3F_LIBRARY}")
else()
    message(STATUS "FFTW3: Disabled (ENABLE_FFTW=OFF). Building with custom C++20 FFT engines only.")
endif()

# Optional RTL-SDR hardware driver discovery
if(ENABLE_RTLSDR)
    find_path(RTLSDR_INCLUDE_DIR
        NAMES rtl-sdr.h
        PATHS
            /opt/homebrew/opt/librtlsdr/include
            /opt/homebrew/include
            /usr/local/opt/librtlsdr/include
            /usr/include /usr/local/include
    )
    if(NOT RTLSDR_INCLUDE_DIR)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rtlsdr/rtl-sdr.h")
            set(RTLSDR_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rtlsdr")
            message(STATUS "RTL-SDR: Using fallback header from ${RTLSDR_INCLUDE_DIR}")
        else()
            message(FATAL_ERROR
                "ENABLE_RTLSDR is ON, but rtl-sdr.h was not found in system include paths or third_party/rtlsdr."
            )
        endif()
    else()
        message(STATUS "RTL-SDR: Found system header at ${RTLSDR_INCLUDE_DIR}")
    endif()

    find_library(RTLSDR_LIBRARY
        NAMES rtlsdr librtlsdr.so.2 librtlsdr
        PATHS
            /opt/homebrew/opt/librtlsdr/lib
            /opt/homebrew/lib
            /usr/local/opt/librtlsdr/lib
            /usr/lib64 /lib64 /usr/lib /usr/local/lib64 /usr/local/lib
    )
    if(NOT RTLSDR_LIBRARY)
        message(FATAL_ERROR
            "ENABLE_RTLSDR is ON, but librtlsdr was not found. "
            "Install librtlsdr or reconfigure with -DENABLE_RTLSDR=OFF."
        )
    endif()

    add_library(RTLSDR::rtlsdr UNKNOWN IMPORTED)
    set_target_properties(RTLSDR::rtlsdr PROPERTIES
        IMPORTED_LOCATION "${RTLSDR_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${RTLSDR_INCLUDE_DIR}"
    )
    message(STATUS "RTL-SDR: Configured imported target RTLSDR::rtlsdr -> ${RTLSDR_LIBRARY}")
else()
    message(STATUS "RTL-SDR: Disabled (ENABLE_RTLSDR=OFF). Using stub fallback.")
endif()

# Core memory and queue library
add_library(sdr_core STATIC
    src/core/buffer_pool.cpp
)
target_include_directories(sdr_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(sdr_core PUBLIC
    Threads::Threads
    sdr_warnings
)

# Data source and binary file recorder library
add_library(sdr_source STATIC
    src/source/synthetic_source.cpp
    src/source/file_source.cpp
    src/source/file_recorder.cpp
    src/source/rtl_sdr_source.cpp
)
target_include_directories(sdr_source PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(sdr_source PUBLIC
    sdr_core
    Threads::Threads
    sdr_warnings
)
if(ENABLE_RTLSDR)
    target_compile_definitions(sdr_source PUBLIC ENABLE_RTLSDR=1)
    target_link_libraries(sdr_source PUBLIC RTLSDR::rtlsdr)
else()
    target_compile_definitions(sdr_source PUBLIC ENABLE_RTLSDR=0)
endif()

# Scalar and auto-vectorized custom FFT kernel targets
set(SDR_CUSTOM_FFT_KERNEL_SOURCES
    src/dsp/basic_fft.cpp
    src/dsp/planned_scalar_fft.cpp
)

add_library(sdr_fft_kernels_auto STATIC ${SDR_CUSTOM_FFT_KERNEL_SOURCES})
target_include_directories(sdr_fft_kernels_auto PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(sdr_fft_kernels_auto PUBLIC
    sdr_warnings
)

add_library(sdr_fft_kernels_scalar STATIC ${SDR_CUSTOM_FFT_KERNEL_SOURCES})
target_include_directories(sdr_fft_kernels_scalar PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(sdr_fft_kernels_scalar PUBLIC
    sdr_warnings
)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(sdr_fft_kernels_scalar PRIVATE
        -fno-tree-loop-vectorize
        -fno-tree-slp-vectorize
    )
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(sdr_fft_kernels_scalar PRIVATE
        -fno-vectorize
        -fno-slp-vectorize
    )
endif()

# AVX2+FMA FFT kernel with per-target ISA isolation
add_library(sdr_fft_kernels_avx2 STATIC
    src/dsp/avx2_fft_kernel.cpp
)
target_include_directories(sdr_fft_kernels_avx2 PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(sdr_fft_kernels_avx2 PRIVATE
    sdr_warnings
)
set(_sdr_target_is_x86 FALSE)
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    if(CMAKE_OSX_ARCHITECTURES MATCHES "x86_64")
        set(_sdr_target_is_x86 TRUE)
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
    set(_sdr_target_is_x86 TRUE)
endif()

if(_sdr_target_is_x86 AND (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang"))
    # Restrict -mavx2 -mfma to this kernel TU so baseline x86-64 targets never emit AVX2 instructions.
    target_compile_options(sdr_fft_kernels_avx2 PRIVATE
        -mavx2
        -mfma
    )
endif()

add_library(sdr_fft_avx2_dispatch STATIC
    src/dsp/avx2_fft.cpp
)
target_include_directories(sdr_fft_avx2_dispatch PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(sdr_fft_avx2_dispatch
    PUBLIC
        sdr_warnings
    PRIVATE
        sdr_fft_kernels_avx2
)

# Optional FFTW3 backend
if(ENABLE_FFTW)
    add_library(sdr_fftw_backend STATIC
        src/dsp/fftw_engine.cpp
    )
    target_include_directories(sdr_fftw_backend PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    )
    target_link_libraries(sdr_fftw_backend PUBLIC
        FFTW3::fftw3f
        sdr_warnings
    )
endif()

# DSP pipeline and FFT engine factory
add_library(sdr_dsp STATIC
    src/dsp/dsp_pipeline.cpp
    src/dsp/fft_engine_factory.cpp
)
target_include_directories(sdr_dsp PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(sdr_dsp PUBLIC
    sdr_core
    sdr_fft_kernels_auto
    sdr_fft_avx2_dispatch
    Threads::Threads
    sdr_warnings
)
if(ENABLE_FFTW)
    target_link_libraries(sdr_dsp PUBLIC sdr_fftw_backend)
endif()
target_compile_definitions(sdr_dsp PUBLIC
    SDR_ENABLE_FFTW=$<BOOL:${ENABLE_FFTW}>
)

# GUI dependencies: OpenGL, GLFW, Dear ImGui, and ImPlot
find_package(OpenGL REQUIRED)
find_package(glfw3 3.3 CONFIG QUIET)
if(NOT glfw3_FOUND)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(GLFW REQUIRED glfw3)
    add_library(glfw INTERFACE IMPORTED)
    target_link_libraries(glfw INTERFACE ${GLFW_LIBRARIES})
    target_include_directories(glfw INTERFACE ${GLFW_INCLUDE_DIRS})
endif()

add_library(sdr_imgui STATIC
    third_party/imgui/imgui.cpp
    third_party/imgui/imgui_draw.cpp
    third_party/imgui/imgui_tables.cpp
    third_party/imgui/imgui_widgets.cpp
    third_party/imgui/backends/imgui_impl_glfw.cpp
    third_party/imgui/backends/imgui_impl_opengl3.cpp
)
target_include_directories(sdr_imgui PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui/backends
)
target_link_libraries(sdr_imgui PUBLIC
    glfw
    OpenGL::GL
)
if(APPLE)
    target_compile_definitions(sdr_imgui PUBLIC GL_SILENCE_DEPRECATION)
endif()

add_library(sdr_implot STATIC
    third_party/implot/implot.cpp
    third_party/implot/implot_items.cpp
)
target_include_directories(sdr_implot PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/implot
)
target_link_libraries(sdr_implot PUBLIC
    sdr_imgui
)

# Desktop GUI and application orchestration library
add_library(sdr_gui STATIC
    src/gui/gl_waterfall.cpp
    src/gui/psd_plot.cpp
    src/gui/control_panels.cpp
    src/gui/desktop_window.cpp
    src/gui/app.cpp
)
target_include_directories(sdr_gui PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(sdr_gui PUBLIC
    sdr_core
    sdr_source
    sdr_dsp
    sdr_implot
    sdr_imgui
    glfw
    OpenGL::GL
    Threads::Threads
    sdr_warnings
)

# Main desktop viewer executable
add_executable(sdr_viewer
    src/main.cpp
)
target_link_libraries(sdr_viewer PRIVATE
    sdr_gui
    sdr_warnings
)

# Standalone headless FFT benchmarks
if(BUILD_BENCHMARK AND ENABLE_FFTW)
    add_executable(sdr_fftw_benchmark
        src/benchmark/main_benchmark.cpp
    )
    target_include_directories(sdr_fftw_benchmark PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(sdr_fftw_benchmark PRIVATE
        sdr_dsp
        sdr_core
        FFTW3::fftw3f
        Threads::Threads
        sdr_warnings
    )
endif()

if(BUILD_BENCHMARK)
    add_executable(sdr_fft_benchmark_scalar
        src/benchmark/fft_benchmark.cpp
    )
    target_include_directories(sdr_fft_benchmark_scalar PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(sdr_fft_benchmark_scalar PRIVATE
        sdr_fft_kernels_scalar
        sdr_fft_avx2_dispatch
        Threads::Threads
        sdr_warnings
    )
    if(ENABLE_FFTW)
        target_link_libraries(sdr_fft_benchmark_scalar PRIVATE sdr_fftw_backend)
    endif()
    target_compile_definitions(sdr_fft_benchmark_scalar PRIVATE
        SDR_ENABLE_FFTW=$<BOOL:${ENABLE_FFTW}>
    )

    add_executable(sdr_fft_benchmark_auto
        src/benchmark/fft_benchmark.cpp
    )
    target_include_directories(sdr_fft_benchmark_auto PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(sdr_fft_benchmark_auto PRIVATE
        sdr_fft_kernels_auto
        sdr_fft_avx2_dispatch
        Threads::Threads
        sdr_warnings
    )
    if(ENABLE_FFTW)
        target_link_libraries(sdr_fft_benchmark_auto PRIVATE sdr_fftw_backend)
    endif()
    target_compile_definitions(sdr_fft_benchmark_auto PRIVATE
        SDR_ENABLE_FFTW=$<BOOL:${ENABLE_FFTW}>
    )
endif()
