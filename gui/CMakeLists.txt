find_package(Qt6 6.3 REQUIRED COMPONENTS Widgets)
qt_standard_project_setup()
qt_add_executable(MnistGuiApp main.cpp mainwindow.cpp mainwindow.h)
set_target_properties(MnistGuiApp PROPERTIES WIN32_EXECUTABLE TRUE)

# Link the classifier target built in this same project rather than paths
# to DLLs from a different build tree.
target_link_libraries(MnistGuiApp PRIVATE mnist_classifier TensorFlow::C Qt6::Widgets)
if(MSVC)
    target_compile_options(MnistGuiApp PRIVATE /utf-8)
endif()
mnist_copy_runtime(MnistGuiApp)
