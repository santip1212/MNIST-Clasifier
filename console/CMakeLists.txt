add_executable(preprocessor main.cpp)
target_link_libraries(preprocessor PRIVATE mnist_classifier)

if(MSVC)
    target_compile_options(preprocessor PRIVATE /utf-8)
endif()

mnist_copy_runtime(preprocessor)
if(EXISTS "${PROJECT_SOURCE_DIR}/examples/test3.jpg")
    add_custom_command(TARGET preprocessor POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${PROJECT_SOURCE_DIR}/examples/test3.jpg"
                "$<TARGET_FILE_DIR:preprocessor>"
        VERBATIM
    )
endif()
