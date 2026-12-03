"""
vision/ui/theme.py
Centralized Liquid Glass design tokens, typography, and Qt stylesheet.
Palette: obsidian / charcoal base, frosted translucent surfaces, crisp white/slate text,
subtle sapphire accent, delicate 1px hairline borders with top specular rim. Zero neon.
"""

PALETTE = {
    "bg_base": "#080A0E",
    "bg_elevated": "#0E1218",
    "glass_top": "rgba(24, 29, 38, 0.80)",
    "glass_bottom": "rgba(13, 16, 22, 0.86)",
    "border_subtle": "rgba(255, 255, 255, 0.11)",
    "border_specular": "rgba(255, 255, 255, 0.22)",
    "text_primary": "#F3F5F8",
    "text_secondary": "#949EAD",
    "text_muted": "#646E7D",
    "accent": "#4F8CFF",
    "accent_hover": "#669CFF",
    "accent_soft": "rgba(79, 140, 255, 0.16)",
    "success": "#34D399",
    "warning": "#F59E0B",
    "danger": "#F87171",
}

APP_QSS = """
QMainWindow, QWidget#RootWindow {
    background-color: #080A0E;
    color: #F3F5F8;
    font-family: 'Segoe UI Variable Text', 'Segoe UI', -apple-system, sans-serif;
    font-size: 12px;
}

QLabel {
    color: #F3F5F8;
    background: transparent;
}

QLabel.SectionTitle {
    font-size: 14px;
    font-weight: 600;
    color: #F3F5F8;
    letter-spacing: 0.2px;
}

QLabel.GroupCaption {
    font-size: 10px;
    font-weight: 700;
    color: #717C8C;
    letter-spacing: 1.0px;
    margin-top: 6px;
}

QLabel.MutedText {
    font-size: 11px;
    color: #949EAD;
}

QLabel.MonoValue {
    font-family: 'Cascadia Code', 'Consolas', monospace;
    font-size: 11px;
    font-weight: 600;
    color: #D8E2F0;
}

/* Left Navigation Rail Buttons */
QPushButton.NavBtn {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 9px;
    padding: 8px 10px;
    text-align: left;
    font-size: 12px;
    font-weight: 500;
    color: #949EAD;
}

QPushButton.NavBtn:hover {
    background-color: rgba(255, 255, 255, 0.06);
    color: #F3F5F8;
}

QPushButton.NavBtn:checked {
    background-color: rgba(79, 140, 255, 0.16);
    border: 1px solid rgba(79, 140, 255, 0.40);
    color: #FFFFFF;
    font-weight: 600;
}

/* Glass Action Buttons */
QPushButton.GlassBtn {
    background-color: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 11px;
    font-weight: 600;
    color: #E6EAF0;
}

QPushButton.GlassBtn:hover {
    background-color: rgba(255, 255, 255, 0.11);
    border-color: rgba(255, 255, 255, 0.20);
}

QPushButton.GlassBtn:checked {
    background-color: rgba(79, 140, 255, 0.22);
    border-color: rgba(79, 140, 255, 0.55);
    color: #FFFFFF;
}

QPushButton.PrimaryBtn {
    background-color: #3B7BFF;
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 8px;
    padding: 6px 14px;
    font-size: 11px;
    font-weight: 600;
    color: #FFFFFF;
}

QPushButton.PrimaryBtn:hover {
    background-color: #4F8CFF;
}

QPushButton.DangerBtn {
    background-color: rgba(248, 113, 113, 0.14);
    border: 1px solid rgba(248, 113, 113, 0.35);
    border-radius: 7px;
    padding: 4px 9px;
    font-size: 11px;
    font-weight: 600;
    color: #FCA5A5;
}

QPushButton.DangerBtn:hover {
    background-color: rgba(248, 113, 113, 0.26);
}

QPushButton.IconToolBtn {
    background-color: rgba(16, 20, 28, 0.72);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 8px;
    padding: 5px 9px;
    font-size: 11px;
    font-weight: 600;
    color: #D8E0EB;
}

QPushButton.IconToolBtn:hover {
    background-color: rgba(34, 42, 56, 0.86);
    border-color: rgba(255, 255, 255, 0.26);
    color: #FFFFFF;
}

QPushButton.IconToolBtn:checked {
    background-color: rgba(79, 140, 255, 0.28);
    border-color: rgba(79, 140, 255, 0.65);
    color: #FFFFFF;
}

/* Inputs, Comboboxes, Spinboxes */
QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox {
    background-color: #0B0E14;
    border: 1px solid rgba(255, 255, 255, 0.13);
    border-radius: 7px;
    padding: 5px 9px;
    color: #F3F5F8;
    font-size: 11px;
    selection-background-color: #3B7BFF;
}

QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus {
    border-color: #4F8CFF;
}

QComboBox::drop-down {
    border: none;
    width: 18px;
}

QComboBox QAbstractItemView {
    background-color: #10141C;
    border: 1px solid rgba(255, 255, 255, 0.16);
    color: #F3F5F8;
    selection-background-color: rgba(79, 140, 255, 0.30);
    outline: none;
}

/* Sliders */
QSlider::groove:horizontal {
    height: 4px;
    background: rgba(255, 255, 255, 0.10);
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background: #4F8CFF;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #F3F5F8;
    border: 1px solid rgba(0, 0, 0, 0.35);
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}

QSlider::handle:horizontal:hover {
    background: #FFFFFF;
}

/* Progress Bars */
QProgressBar {
    background-color: rgba(255, 255, 255, 0.08);
    border: none;
    border-radius: 3px;
    height: 6px;
    text-align: center;
    color: transparent;
}

QProgressBar::chunk {
    background-color: #4F8CFF;
    border-radius: 3px;
}

/* Scroll Areas */
QScrollArea {
    background: transparent;
    border: none;
}

QScrollBar:vertical {
    background: transparent;
    width: 6px;
    margin: 2px;
}

QScrollBar::handle:vertical {
    background: rgba(255, 255, 255, 0.14);
    border-radius: 3px;
    min-height: 24px;
}

QScrollBar::handle:vertical:hover {
    background: rgba(255, 255, 255, 0.28);
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
"""
