import tensorflow as tf
import os
import shutil

def main():
    print("Загрузка датасета ")
    (train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()

    # диапазон [0.0, 1.0]
    train_images = train_images.astype('float32') / 255.0
    test_images = test_images.astype('float32') / 255.0

    train_images = train_images.reshape(-1, 784)
    test_images = test_images.reshape(-1, 784)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(784,)),       # Вход: 784 пикселя (1D массив)
        tf.keras.layers.Dense(128, activation='relu'), # Скрытый слой
        tf.keras.layers.Dropout(0.2),              # Для борьбы с переобучением
        tf.keras.layers.Dense(10, activation='softmax') # Выход: 10 классов (цифры 0-9)
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    
    print("Начало обучения")
    model.fit(train_images, train_labels, 
              epochs=5, 
              validation_data=(test_images, test_labels))
    test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
    print(f"\nТочность на тестовых данных: {test_acc * 100:.2f}%")

    model_dir = './mnist_saved_model'  # сохранение модели

    if os.path.exists(model_dir): # удаление папкок, чтобы избежать конфлитов при сохранении
        shutil.rmtree(model_dir)

    tf.saved_model.save(model, model_dir)
    print(f"\n Папка сохранения модели: {model_dir}")

if __name__ == "__main__":
    main()