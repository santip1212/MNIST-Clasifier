#pragma once

#include <string>

#ifdef _WIN32
    #ifdef MNIST_CLASSIFIER_EXPORTS
        #define MNIST_API __declspec(dllexport)
    #else
        #define MNIST_API __declspec(dllimport)
    #endif
#else
    #define MNIST_API
#endif
MNIST_API void* mnist_load(const std::string& model_path);
MNIST_API int mnist_predict(void* handle, const std::string& image_path, bool invert_colors = true);
MNIST_API void mnist_free(void* handle);