cmake_minimum_required(VERSION 3.21)
project(MNIST_Classifier VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(BUILD_GUI "Build the Qt Widgets application" ON)

if(NOT WIN32 OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "This project configuration targets 64-bit Windows.")
endif()

set(TENSORFLOW_ROOT "" CACHE PATH "Path to the TensorFlow C API directory (include/ and lib/)")
if(NOT TENSORFLOW_ROOT AND DEFINED ENV{TENSORFLOW_ROOT})
    set(TENSORFLOW_ROOT "$ENV{TENSORFLOW_ROOT}")
endif()
if(NOT EXISTS "${TENSORFLOW_ROOT}/include/tensorflow/c/c_api.h")
    message(FATAL_ERROR "Set TENSORFLOW_ROOT to the TensorFlow C API folder containing include/ and lib/.")
endif()

set(TF_DLL "${TENSORFLOW_ROOT}/lib/tensorflow.dll")
if(NOT EXISTS "${TF_DLL}")
    message(FATAL_ERROR "tensorflow.dll was not found: ${TF_DLL}")
endif()

if(MSVC)
    set(TF_IMPORT_LIB "${TENSORFLOW_ROOT}/lib/tensorflow.lib")
elseif(MINGW)
    set(TF_IMPORT_LIB "${TENSORFLOW_ROOT}/lib/libtensorflow.a")
    # The working original project already has this MinGW import library.
    # If a freshly downloaded TensorFlow C API has only tensorflow.lib,
    # generate the required x64 MinGW import library from the C API exports.
    if(NOT EXISTS "${TF_IMPORT_LIB}")
        get_filename_component(MINGW_BIN "${CMAKE_CXX_COMPILER}" DIRECTORY)
        find_program(MNIST_DLLTOOL NAMES dlltool x86_64-w64-mingw32-dlltool
                     HINTS "${MINGW_BIN}")
        if(NOT MNIST_DLLTOOL)
            message(FATAL_ERROR "MinGW libtensorflow.a not found and dlltool is unavailable.")
        endif()
        set(TF_IMPORT_LIB "${CMAKE_CURRENT_BINARY_DIR}/libtensorflow.a")
        execute_process(
            COMMAND "${MNIST_DLLTOOL}" -m i386:x86-64
                    -d "${CMAKE_CURRENT_SOURCE_DIR}/third_party/tensorflow_c.def"
                    -D tensorflow.dll -l "${TF_IMPORT_LIB}"
            RESULT_VARIABLE DLLTOOL_RESULT
        )
        if(NOT DLLTOOL_RESULT STREQUAL "0")
            message(FATAL_ERROR "Failed to generate the MinGW TensorFlow import library: ${DLLTOOL_RESULT}")
        endif()
    endif()
else()
    message(FATAL_ERROR "Use a compatible MSVC or MinGW-w64 C++ toolchain.")
endif()

if(NOT EXISTS "${TF_IMPORT_LIB}")
    message(FATAL_ERROR "TensorFlow import library was not found: ${TF_IMPORT_LIB}")
endif()

add_library(TensorFlow::C SHARED IMPORTED GLOBAL)
set_target_properties(TensorFlow::C PROPERTIES
    IMPORTED_LOCATION "${TF_DLL}"
    IMPORTED_IMPLIB "${TF_IMPORT_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${TENSORFLOW_ROOT}/include"
)

set(MNIST_MODEL "${CMAKE_CURRENT_SOURCE_DIR}/model/frozen_model.pb")
if(NOT EXISTS "${MNIST_MODEL}")
    message(FATAL_ERROR "Missing trained model: ${MNIST_MODEL}")
endif()

# Each client gets its own copy of the runtime files next to the executable.
function(mnist_copy_runtime target)
    add_custom_command(TARGET ${target} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:mnist_classifier>" "$<TARGET_FILE_DIR:${target}>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:TensorFlow::C>" "$<TARGET_FILE_DIR:${target}>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${MNIST_MODEL}" "$<TARGET_FILE_DIR:${target}>"
        VERBATIM
    )
endfunction()

add_subdirectory(classifier)
add_subdirectory(console)
if(BUILD_GUI)
    add_subdirectory(gui)
endif()
