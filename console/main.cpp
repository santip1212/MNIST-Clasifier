#include "mnist_classifier.h"
#include <iostream>
#include <cstdlib>

#ifdef _WIN32
#include <windows.h>
#endif

int main(int argc, char* argv[]) {
#ifdef _WIN32
    _putenv_s("TF_CPP_MIN_LOG_LEVEL", "3"); 
    SetConsoleOutputCP(65001);               
#endif

    std::string image_path = (argc > 1) ? argv[1] : "test3.jpg";
    std::string model_path = (argc > 2) ? argv[2] : "frozen_model.pb";

    void* model = mnist_load(model_path);
    if (!model) {
        std::cerr << "Не удалось загрузить модель\n";
        return 1;
    }

    int digit = mnist_predict(model, image_path, true);
    
    if (digit != -1) {
        std::cout << digit << std::endl;
    }

    mnist_free(model);

    return 0;
}