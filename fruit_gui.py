import os
import sys

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QFont, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QProgressBar, QPushButton, QVBoxLayout, QWidget,
)

from GoogelNet import GoogelNet, inception

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'best_wt_pth', 'best_wt.pth')

# 与训练时 ImageFolder 的排序一致
CLASSES = ['apple', 'banana', 'grape', 'orange', 'pear']
CLASSES_CN = {
    'apple': '苹果',
    'banana': '香蕉',
    'grape': '葡萄',
    'orange': '橙子',
    'pear': '梨',
}

# 与 train.py 中 train_transformers 保持一致
TRANSFORM = transforms.Compose([
    transforms.Resize(size=(224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.8283, 0.7404, 0.5923], std=[0.2253, 0.2714, 0.3724]),
])


class FruitPredictor:
    """加载训练好的 GoogleNet 权重并推理。"""

    def __init__(self, model_path=MODEL_PATH):
        if not os.path.isfile(model_path):
            raise FileNotFoundError('未找到模型权重: {}'.format(model_path))
        self.model_path = model_path
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.model = GoogelNet(inception).to(self.device)
        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    @torch.no_grad()
    def predict(self, image):
        x = TRANSFORM(image.convert('RGB')).unsqueeze(0).to(self.device)
        probs = F.softmax(self.model(x), dim=1)[0].cpu().tolist()
        return probs


class MainWindow(QMainWindow):
    def __init__(self, predictor):
        super().__init__()
        self.predictor = predictor
        self.current_image = None
        self.setWindowTitle('水果识别系统 - GoogleNet')
        self.resize(940, 680)
        self.setFont(QFont('Microsoft YaHei', 10))
        self._build_ui()
        self.setStyleSheet(self._style())

    def _build_ui(self):
        root = QWidget()
        layout = QHBoxLayout(root)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(20)

        # 左侧：图片预览区
        self.image_label = QLabel('请选择一张水果图片')
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setObjectName('imageLabel')
        self.image_label.setMinimumSize(QSize(460, 420))
        layout.addWidget(self.image_label, 1)

        # 右侧：控制与结果
        right = QVBoxLayout()
        right.setSpacing(12)

        title = QLabel('水果识别')
        title.setObjectName('title')
        title.setAlignment(Qt.AlignCenter)
        right.addWidget(title)

        # 权重文件路径
        weight_row = QHBoxLayout()
        weight_row.setSpacing(8)
        self.weight_edit = QLineEdit(self.predictor.model_path)
        self.weight_edit.setObjectName('weightEdit')
        self.weight_edit.setToolTip('可手动修改路径后按回车加载，或点击“浏览”选择权重文件')
        self.weight_edit.returnPressed.connect(self.load_weight)
        self.btn_weight = QPushButton('浏览')
        self.btn_weight.setObjectName('browse')
        self.btn_weight.clicked.connect(self.select_weight_file)
        weight_row.addWidget(self.weight_edit, 1)
        weight_row.addWidget(self.btn_weight)
        right.addWidget(QLabel('权重文件：'))
        right.addLayout(weight_row)
        self.weight_status = QLabel('已加载：{}'.format(os.path.basename(self.predictor.model_path)))
        self.weight_status.setObjectName('weightStatus')
        right.addWidget(self.weight_status)

        self.btn_select = QPushButton('选择图片')
        self.btn_select.clicked.connect(self.select_image)
        right.addWidget(self.btn_select)

        self.btn_predict = QPushButton('开始识别')
        self.btn_predict.setObjectName('primary')
        self.btn_predict.clicked.connect(self.do_predict)
        self.btn_predict.setEnabled(False)
        right.addWidget(self.btn_predict)

        self.result_label = QLabel('识别结果：--')
        self.result_label.setObjectName('result')
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setWordWrap(True)
        right.addWidget(self.result_label)

        self.conf_label = QLabel('置信度：--')
        self.conf_label.setAlignment(Qt.AlignCenter)
        self.conf_label.setObjectName('confidence')
        right.addWidget(self.conf_label)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setObjectName('line')
        right.addWidget(line)

        self.bars = {}
        for cls in CLASSES:
            name = QLabel('{}（{}）'.format(CLASSES_CN[cls], cls))
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setFormat('%p%')
            self.bars[cls] = bar
            right.addWidget(name)
            right.addWidget(bar)

        right.addStretch(1)
        layout.addLayout(right, 1)

        self.setCentralWidget(root)

    def select_weight_file(self):
        start_dir = os.path.dirname(self.weight_edit.text().strip()) or BASE_DIR
        path, _ = QFileDialog.getOpenFileName(
            self, '选择权重文件', start_dir,
            'PyTorch 权重 (*.pth *.pt);;所有文件 (*)')
        if not path:
            return
        self.weight_edit.setText(path)
        self.load_weight()

    def load_weight(self):
        path = self.weight_edit.text().strip()
        if not path:
            QMessageBox.warning(self, '路径为空', '请先填写或选择权重文件路径。')
            return
        try:
            predictor = FruitPredictor(path)
        except Exception as exc:
            QMessageBox.warning(self, '权重加载失败', '无法加载权重文件：\n{}'.format(exc))
            return
        self.predictor = predictor
        self.weight_edit.setText(path)
        self.weight_status.setText('已加载：{}'.format(os.path.basename(path)))
        self._reset_result()

    def select_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, '选择图片', BASE_DIR,
            '图片文件 (*.jpg *.jpeg *.png *.bmp *.webp *.gif)')
        if not path:
            return
        try:
            image = Image.open(path)
            image.load()
        except Exception as exc:
            QMessageBox.warning(self, '打开失败', '无法打开图片：\n{}'.format(exc))
            return

        self.current_image = image
        pixmap = QPixmap(path)
        self.image_label.setPixmap(pixmap.scaled(
            self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.btn_predict.setEnabled(True)
        self._reset_result()

    def _reset_result(self):
        self.result_label.setText('识别结果：--')
        self.conf_label.setText('置信度：--')
        for bar in self.bars.values():
            bar.setValue(0)

    def do_predict(self):
        if self.current_image is None:
            return
        try:
            probs = self.predictor.predict(self.current_image)
        except Exception as exc:
            QMessageBox.critical(self, '识别失败', '模型推理出错：\n{}'.format(exc))
            return

        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        best_cls = CLASSES[best_idx]
        self.result_label.setText('识别结果：{}（{}）'.format(CLASSES_CN[best_cls], best_cls))
        self.conf_label.setText('置信度：{:.1f}%'.format(probs[best_idx] * 100))
        for cls, prob in zip(CLASSES, probs):
            self.bars[cls].setValue(round(prob * 100))

    @staticmethod
    def _style():
        return """
            QWidget { background: #f5f7fa; color: #2c3e50; }
            QLabel#title { font-size: 22px; font-weight: bold; color: #2b6cb0; padding: 4px; }
            QLabel#imageLabel { background: #ffffff; border: 2px dashed #b8c4d0; border-radius: 8px; color: #8a97a5; font-size: 14px; }
            QLabel#result { font-size: 20px; font-weight: bold; color: #2f855a; padding-top: 6px; }
            QLabel#confidence { font-size: 14px; color: #4a5568; }
            QLabel#weightStatus { font-size: 12px; color: #2f855a; }
            QLineEdit#weightEdit { background: #ffffff; border: 1px solid #cbd5e0; border-radius: 6px; padding: 6px; }
            QFrame#line { color: #d7dee6; }
            QPushButton { background: #ffffff; border: 1px solid #cbd5e0; border-radius: 6px; padding: 8px; }
            QPushButton#browse { padding: 6px 12px; }
            QPushButton:hover { background: #e2e8f0; }
            QPushButton#primary { background: #3182ce; color: #ffffff; border: none; font-weight: bold; }
            QPushButton#primary:hover { background: #2b6cb0; }
            QPushButton#primary:disabled { background: #a0aec0; }
            QProgressBar { border: 1px solid #cbd5e0; border-radius: 4px; background: #ffffff; height: 16px; text-align: center; }
            QProgressBar::chunk { background: #63b3ed; border-radius: 3px; }
        """


def main():
    app = QApplication(sys.argv)
    try:
        predictor = FruitPredictor()
    except FileNotFoundError as exc:
        QMessageBox.critical(None, '缺少模型', str(exc))
        return 1
    window = MainWindow(predictor)
    window.show()
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())
