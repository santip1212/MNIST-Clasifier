import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

print("Загрузка сохраненной модели")
loaded = tf.saved_model.load('./mnist_saved_model')
infer = loaded.signatures['serving_default']

# Оборачиваем в concrete function
full_model = tf.function(lambda x: infer(x))
full_model = full_model.get_concrete_function(
    tf.TensorSpec(infer.inputs[0].shape, infer.inputs[0].dtype))

print("Замораживание переменных в константы")
frozen_func = convert_variables_to_constants_v2(full_model)

print("\n имена узлов ")
print("ВХОД: ", [t.name for t in frozen_func.inputs])
print("ВЫХОД:", [t.name for t in frozen_func.outputs])
print("============================\n")

tf.io.write_graph(
    graph_or_graph_def=frozen_func.graph,
    logdir='.',
    name='frozen_model.pb',
    as_text=False
)