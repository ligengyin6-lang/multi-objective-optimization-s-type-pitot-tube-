"""
mlp_predictor_gui.py - MLP Prediction GUI (Simplified, no charts)
Dynamically reads optimal structure from optimal_structure.json
"""

import sys
import numpy as np
import joblib
import os
import json
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *


class MLPRealGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model = None
        self.scaler_X = None
        self.scaler_Y = None
        self.model_loaded = False
        self.structure_str = "Unknown"
        self.initUI()
        self.load_model()

    def initUI(self):
        self.setWindowTitle('MLP Aerodynamic Prediction System')
        self.setGeometry(100, 100, 600, 700)
        self.setMinimumSize(500, 600)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.setStyleSheet("""
            QMainWindow { background-color: #f5f6fa; }
            QGroupBox {
                font-weight: bold; border: 2px solid #dcdde1;
                border-radius: 8px; margin-top: 10px;
                padding-top: 15px; background-color: white;
            }
            QGroupBox::title {
                subcontrol-origin: margin; left: 10px;
                padding: 0 10px; color: #2c3e50;
            }
            QLabel { color: #2c3e50; }
            QPushButton {
                border: none; border-radius: 6px; padding: 14px;
                font-size: 18px; font-weight: bold; color: white;
                background-color: #3498db;
            }
            QPushButton:hover { background-color: #2980b9; }
            QPushButton:pressed { background-color: #1f618d; }
            QDoubleSpinBox {
                padding: 10px; border: 2px solid #dcdde1;
                border-radius: 5px; font-size: 16px;
                background-color: white;
            }
            QDoubleSpinBox:focus { border-color: #3498db; }
            QStatusBar { background-color: #2c3e50; color: white; padding: 5px; }
        """)

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setSpacing(20)
        main_layout.setContentsMargins(30, 30, 30, 30)

        # ---------- Title ----------
        title = QLabel('Input Parameters')
        title.setStyleSheet('font-size: 24px; font-weight: bold; color: #2c3e50;')
        main_layout.addWidget(title)

        # ---------- Input Parameters ----------
        input_group = QGroupBox('Input Parameters')
        input_layout = QGridLayout()
        input_layout.setVerticalSpacing(15)
        input_layout.setHorizontalSpacing(20)

        # ========== Modified labels ==========
        params = [
            ('Pitch Angle (θ/°)', 0.0, -180, 180, 2),
            ('Yaw Angle (ψ/°)', 0.0, -180, 180, 2),
            ('Temperature (K)', 300.0, 0, 2000, 2),
            ('Reynolds Number', 500000.0, 0, 10000000, 2)
        ]

        self.input_widgets = {}
        for i, (name, default, minv, maxv, dec) in enumerate(params):
            lbl = QLabel(name)
            lbl.setStyleSheet('font-size: 16px; font-weight: bold;')
            input_layout.addWidget(lbl, i, 0)
            spin = QDoubleSpinBox()
            spin.setRange(minv, maxv)
            spin.setValue(default)
            spin.setDecimals(dec)
            spin.setStyleSheet('font-size: 16px; font-weight: bold; padding: 10px;')
            if 'Reynolds' in name:
                spin.setSingleStep(1000.0)
            else:
                spin.setSingleStep(0.1 if dec > 0 else 1)
            self.input_widgets[name] = spin
            input_layout.addWidget(spin, i, 1)

        input_group.setLayout(input_layout)
        main_layout.addWidget(input_group)

        # ---------- Predict Button ----------
        btn_predict = QPushButton('Predict')
        btn_predict.clicked.connect(self.predict)
        btn_predict.setStyleSheet('''
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                padding: 16px;
                border-radius: 6px;
                font-size: 20px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #2980b9; }
            QPushButton:pressed { background-color: #1f618d; }
        ''')
        main_layout.addWidget(btn_predict)

        # ---------- Prediction Results ----------
        result_group = QGroupBox('Prediction Results')
        result_layout = QVBoxLayout()
        self.result_labels = {}
        outputs = [('Pressure Loss', 'Pa', '#e74c3c'), ('Measurement Error', '%', '#3498db')]
        for name, unit, color in outputs:
            row = QHBoxLayout()
            lbl = QLabel(f'{name}:')
            lbl.setStyleSheet('font-size: 18px; font-weight: bold;')
            val = QLabel('--')
            val.setStyleSheet(f'''
                font-size: 28px; font-weight: bold;
                color: {color}; background-color: #ecf0f1;
                padding: 12px; border-radius: 5px;
                min-width: 160px;
            ''')
            val.setAlignment(Qt.AlignCenter)
            self.result_labels[name] = val
            unit_lbl = QLabel(unit)
            unit_lbl.setStyleSheet('font-size: 16px; color: #7f8c8d; font-weight: bold;')
            row.addWidget(lbl)
            row.addWidget(val)
            row.addWidget(unit_lbl)
            result_layout.addLayout(row)

        result_group.setLayout(result_layout)
        main_layout.addWidget(result_group)

        # ---------- Model Info ----------
        self.model_info = QLabel('Model: Not loaded')
        self.model_info.setStyleSheet('color: #7f8c8d; padding: 8px; font-size: 14px; font-weight: bold;')
        main_layout.addWidget(self.model_info)

        main_layout.addStretch()

        # ---------- Status Bar ----------
        self.statusBar = QStatusBar()
        self.statusBar.setStyleSheet('font-size: 14px; font-weight: bold;')
        self.setStatusBar(self.statusBar)
        self.statusBar.showMessage('Ready')

    def load_model(self):
        """Load model and scalers, read optimal structure from JSON"""
        model_dir = 'model_training'
        data_dir = 'preprocessed_data'

        if not os.path.exists(model_dir):
            self.model_info.setText('Model directory not found, please run training first')
            self.statusBar.showMessage('Model not loaded')
            return
        if not os.path.exists(data_dir):
            self.model_info.setText('Preprocessed data directory not found')
            self.statusBar.showMessage('Model not loaded')
            return

        try:
            opt_json = os.path.join(model_dir, 'optimal_structure.json')
            if os.path.exists(opt_json):
                with open(opt_json, 'r', encoding='utf-8') as f:
                    opt_data = json.load(f)
                    self.structure_str = opt_data.get('structure_string', 'Unknown')
            else:
                self.structure_str = 'Unknown (no JSON)'

            model_path = os.path.join(model_dir, 'best_mlp_model.pkl')
            if not os.path.exists(model_path):
                self.model_info.setText('Model file not found')
                self.statusBar.showMessage('Model not loaded')
                return

            self.model = joblib.load(model_path)

            scaler_X_path = os.path.join(data_dir, 'scaler_X.pkl')
            scaler_Y_path = os.path.join(data_dir, 'scaler_Y.pkl')
            if not os.path.exists(scaler_X_path) or not os.path.exists(scaler_Y_path):
                self.model_info.setText('Scaler files missing')
                self.statusBar.showMessage('Model not loaded')
                return

            self.scaler_X = joblib.load(scaler_X_path)
            self.scaler_Y = joblib.load(scaler_Y_path)

            self.model_loaded = True
            self.model_info.setText(f'Model: MLP ({self.structure_str}) | Loaded')
            self.statusBar.showMessage('Model loaded successfully')
        except Exception as e:
            self.model_info.setText(f'Load failed: {str(e)}')
            self.statusBar.showMessage('Model load failed')

    def get_input(self):
        # Order of widgets: Pitch Angle (θ/°), Yaw Angle (ψ/°), Temperature (K), Reynolds Number
        # We can iterate in the same order as params, but using the keys is safer.
        # However, since we rely on order in the list, we can just get values in that order.
        # We'll use the list of names that we used in params.
        names = ['Pitch Angle (θ/°)', 'Yaw Angle (ψ/°)', 'Temperature (K)', 'Reynolds Number']
        vals = [self.input_widgets[name].value() for name in names]
        return np.array(vals).reshape(1, -1)

    def predict(self):
        if not self.model_loaded:
            QMessageBox.warning(self, 'Error', 'Model not loaded. Please run training first.')
            return
        try:
            X_raw = self.get_input()
            X_scaled = self.scaler_X.transform(X_raw)
            Y_scaled = self.model.predict(X_scaled)
            Y_pred = self.scaler_Y.inverse_transform(Y_scaled)
            pl, me = Y_pred[0, 0], Y_pred[0, 1]
            self.result_labels['Pressure Loss'].setText(f'{pl:.2f}')
            self.result_labels['Measurement Error'].setText(f'{me:.3f}')
            self.statusBar.showMessage(f'Prediction complete | PL: {pl:.2f} Pa, ME: {me:.3f}%')
        except Exception as e:
            self.statusBar.showMessage(f'Prediction failed: {str(e)}')
            QMessageBox.critical(self, 'Prediction Error', str(e))

    def closeEvent(self, event):
        reply = QMessageBox.question(self, 'Confirm Exit', 'Are you sure you want to exit?',
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.Yes:
            event.accept()
        else:
            event.ignore()


def run_gui():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    font = QFont('Times New Roman', 12, QFont.Bold)
    app.setFont(font)
    window = MLPRealGUI()
    window.showMaximized()
    sys.exit(app.exec_())


if __name__ == '__main__':
    run_gui()