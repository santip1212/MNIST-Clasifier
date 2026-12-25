#include "mainwindow.h"
#include "mnist_classifier.h"

#include <QFileDialog>
#include <QMessageBox>
#include <QFont>

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent)
{
    setWindowTitle("MNIST Classifier");
    resize(400, 350);

    // Метка для цифры: изначально ПУСТАЯ (без знака "?")
    lblResult = new QLabel("", this);
    QFont font = lblResult->font();
    font.setPointSize(72);
    font.setBold(true);
    lblResult->setFont(font);
    lblResult->setAlignment(Qt::AlignCenter);

    // Кнопка
    btnSelectImage = new QPushButton("Выбрать изображение...", this);

    // Layout: метка занимает верх (растягивается), кнопка прижата к низу
    QVBoxLayout *layout = new QVBoxLayout;
    layout->addWidget(lblResult, 1);      // stretch=1 -> метка тянется вверх
    layout->addWidget(btnSelectImage);    // кнопка внизу

    QWidget *central = new QWidget(this);
    central->setLayout(layout);
    setCentralWidget(central);

    // Загрузка модели
    m_modelHandle = mnist_load("frozen_model.pb");
    if (!m_modelHandle) {
        QMessageBox::critical(this, "Ошибка",
                              "Не удалось загрузить модель frozen_model.pb!");
    }

    connect(btnSelectImage, &QPushButton::clicked,
            this, &MainWindow::onBtnSelectImageClicked);
}

MainWindow::~MainWindow()
{
    if (m_modelHandle) {
        mnist_free(m_modelHandle);
    }
}

void MainWindow::onBtnSelectImageClicked()
{
    if (!m_modelHandle) {
        QMessageBox::warning(this, "Предупреждение", "Модель не загружена!");
        return;
    }

    QString filePath = QFileDialog::getOpenFileName(
        this,
        "Выберите изображение цифры",
        "",
        "Images (*.png *.jpg *.jpeg *.bmp)"
        );

    if (filePath.isEmpty()) return;

    int digit = mnist_predict(m_modelHandle, filePath.toStdString(), true);

    // Результат показываем ПРЯМО В ОКНЕ, в метке
    if (digit >= 0 && digit <= 9) {
        lblResult->setText(QString::number(digit));
    } else {
        lblResult->setText("Err");
    }
}