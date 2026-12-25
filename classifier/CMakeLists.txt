add_library(mnist_classifier SHARED mnist_classifier.cpp)
target_compile_definitions(mnist_classifier PRIVATE MNIST_CLASSIFIER_EXPORTS _CRT_SECURE_NO_WARNINGS)
target_compile_features(mnist_classifier PUBLIC cxx_std_17)
target_include_directories(mnist_classifier
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
    PRIVATE "${PROJECT_SOURCE_DIR}/third_party"
)
target_link_libraries(mnist_classifier PRIVATE TensorFlow::C)

if(MSVC)
    target_compile_options(mnist_classifier PRIVATE /utf-8)
endif()
