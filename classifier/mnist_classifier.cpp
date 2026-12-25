#include "mnist_classifier.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize2.h"

#include "tensorflow/c/c_api.h"

#include <vector>
#include <fstream>
#include <cstring>
#include <iostream>
#include <stdexcept>

struct MnistModel {
    TF_Graph* graph = nullptr;
    TF_Session* session = nullptr;
    TF_Status* status = nullptr;
    
    ~MnistModel() {
        if (session) TF_DeleteSession(session, status);
        if (graph) TF_DeleteGraph(graph);
        if (status) TF_DeleteStatus(status);
    }
};

static void check_status(TF_Status* status) {
    if (TF_GetCode(status) != TF_OK) {
        std::cerr << "Ошибка TensorFlow: " << TF_Message(status) << std::endl;
        throw std::runtime_error(TF_Message(status));
    }
}

static void free_tensor_data(void* data, size_t len, void* arg) {
    free(data);
}

static std::vector<char> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Не удалось открыть файл: " + path);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static std::vector<float> preprocess_image_internal(const std::string& filepath, bool invert_colors) {
    int w, h, channels;
    unsigned char* img_data = stbi_load(filepath.c_str(), &w, &h, &channels, 1);
    if (!img_data) throw std::runtime_error("Не удалось загрузить изображение: " + filepath);

    std::vector<unsigned char> resized_data(28 * 28);
    stbir_resize_uint8_linear(img_data, w, h, 0, resized_data.data(), 28, 28, 0, STBIR_1CHANNEL);
    stbi_image_free(img_data);

    std::vector<float> normalized_data(28 * 28);
    for (int i = 0; i < 28 * 28; ++i) {
        float val = resized_data[i] / 255.0f;
        normalized_data[i] = invert_colors ? (1.0f - val) : val;
    }
    return normalized_data;
}

void* mnist_load(const std::string& model_path) {
    try {
        auto* model = new MnistModel();
        model->status = TF_NewStatus();
        model->graph = TF_NewGraph();

        std::vector<char> pb = read_file(model_path);
        TF_Buffer* buf = TF_NewBufferFromString(pb.data(), pb.size());
        TF_ImportGraphDefOptions* opts = TF_NewImportGraphDefOptions();
        
        TF_GraphImportGraphDef(model->graph, buf, opts, model->status);
        check_status(model->status);
        
        TF_DeleteBuffer(buf);
        TF_DeleteImportGraphDefOptions(opts);

        TF_SessionOptions* sess_opts = TF_NewSessionOptions();
        model->session = TF_NewSession(model->graph, sess_opts, model->status);
        check_status(model->status);
        TF_DeleteSessionOptions(sess_opts);

        return model;
    } catch (const std::exception& e) {
        std::cerr << "Ошибка загрузки модели: " << e.what() << std::endl;
        return nullptr;
    }
}

int mnist_predict(void* handle, const std::string& image_path, bool invert_colors) {
    if (!handle) return -1;
    
    auto* model = static_cast<MnistModel*>(handle);
    
    try {
        std::vector<float> pixels = preprocess_image_internal(image_path, invert_colors);

        int64_t dims[] = {1, 784};
        size_t data_size = 784 * sizeof(float);
        float* input_ptr = (float*)malloc(data_size);
        memcpy(input_ptr, pixels.data(), data_size);
        TF_Tensor* input_tensor = TF_NewTensor(TF_FLOAT, dims, 2, input_ptr, data_size, free_tensor_data, nullptr);

        TF_Output input_op  = {TF_GraphOperationByName(model->graph, "x"), 0};
        TF_Output output_op = {TF_GraphOperationByName(model->graph, "Identity"), 0};

        if (input_op.oper == nullptr || output_op.oper == nullptr) {
            std::cerr << "Ошибка: узлы графа не найдены\n";
            TF_DeleteTensor(input_tensor);
            return -1;
        }

        TF_Tensor* output_tensor = nullptr;
        TF_SessionRun(model->session, nullptr,
                      &input_op, &input_tensor, 1,
                      &output_op, &output_tensor, 1,
                      nullptr, 0, nullptr, model->status);
        check_status(model->status);

        float* out = (float*)TF_TensorData(output_tensor);
        int best = 0;
        for (int i = 1; i < 10; ++i) {
            if (out[i] > out[best]) best = i;
        }

        TF_DeleteTensor(input_tensor);
        TF_DeleteTensor(output_tensor);
        
        return best;
    } catch (const std::exception& e) {
        std::cerr << "Ошибка предсказания: " << e.what() << std::endl;
        return -1;
    }
}

void mnist_free(void* handle) {
    if (handle) {
        delete static_cast<MnistModel*>(handle);
    }
}