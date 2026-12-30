"""VisionSense look and feel: one light palette and one global stylesheet.

Everything visual is defined here so the whole window changes together (light theme, no blue).  Widgets pick up their style from
Qt object names (``primaryBtn``, ``card``, ``bigText`` ...) set by :mod:`visionsense.ui.common`.
"""

from __future__ import annotations

# --- palette (light, warm, no blue) -----------------------------------------------------------
BG = "#FAF8F5"          # window: warm off-white
PANEL = "#FFFFFF"       # cards
PANEL_2 = "#F3EEE8"     # inputs, secondary buttons
BORDER = "#E4DDD3"
TEXT = "#2A2521"
MUTED = "#7B7168"
PRIMARY = "#F26B1D"     # orange
PRIMARY_2 = "#E0481C"   # vermilion (gradient end)
ACCENT = "#16803C"      # green: the detected sign
SUCCESS = "#1F9D55"
WARNING = "#B7791F"
ERROR = "#D93B3B"
READY_BG = "#FFF1E6"    # soft orange tint (status banner)
WARN_BG = "#FFF4D6"     # soft amber tint
FONT = "Segoe UI"


def stylesheet() -> str:
    """The application-wide Qt stylesheet."""
    return f"""
    * {{ font-family: '{FONT}'; color: {TEXT}; }}
    QMainWindow, QWidget#centralWidget {{ background: {BG}; }}
    QWidget {{ background: transparent; font-size: 14px; }}
    QToolTip {{ background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER}; padding: 6px; }}

    QFrame#card {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 18px; }}
    QLabel#appTitle {{ font-size: 24px; font-weight: 700; }}
    QLabel#appSub {{ color: {MUTED}; font-size: 13px; }}
    QLabel#cardTitle {{ color: {MUTED}; font-size: 12px; font-weight: 700; letter-spacing: 1px; }}
    QLabel#hint {{ color: {MUTED}; font-size: 12px; }}
    QLabel#bigSign {{ color: {ACCENT}; font-size: 84px; font-weight: 800; }}

    QPushButton {{ border: none; border-radius: 12px; padding: 11px 18px; font-size: 15px; font-weight: 600; }}
    QPushButton:disabled {{ background: {PANEL_2}; color: #B3A99E; }}
    QPushButton#primaryBtn {{ color: white;
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {PRIMARY}, stop:1 {PRIMARY_2}); }}
    QPushButton#primaryBtn:hover {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #FF8240, stop:1 #EE5A2B); }}
    QPushButton#secondaryBtn {{ background: {PANEL_2}; border: 1px solid {BORDER}; }}
    QPushButton#secondaryBtn:hover {{ border-color: {PRIMARY}; }}
    QPushButton#successBtn {{ background: {SUCCESS}; color: white; }}
    QPushButton#dangerBtn {{ background: {ERROR}; color: white; }}
    QPushButton#chipBtn {{ background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 16px;
        padding: 7px 16px; font-size: 14px; }}
    QPushButton#chipBtn:hover {{ border-color: {ACCENT}; color: {ACCENT}; }}
    QPushButton#segBtn {{ background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 10px;
        padding: 8px 14px; }}
    QPushButton#segBtn:checked {{ background: {PRIMARY}; border-color: {PRIMARY}; color: white; }}

    QComboBox {{ background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 12px;
        padding: 9px 14px; font-size: 16px; font-weight: 600; min-height: 22px; }}
    QComboBox:hover {{ border-color: {PRIMARY}; }}
    QComboBox::drop-down {{ border: none; width: 30px; }}
    QComboBox QAbstractItemView {{ background: {PANEL}; border: 1px solid {BORDER};
        selection-background-color: {PRIMARY}; selection-color: white; padding: 4px; outline: none; }}

    QTextEdit {{ background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 14px; padding: 10px;
        font-size: 24px; selection-background-color: #FFD2B3; selection-color: {TEXT}; }}
    QTextEdit:focus {{ border-color: {PRIMARY}; }}

    QCheckBox {{ spacing: 8px; color: {MUTED}; font-size: 13px; }}
    QCheckBox::indicator {{ width: 18px; height: 18px; border-radius: 5px; border: 1px solid {BORDER};
        background: {PANEL_2}; }}
    QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}

    QScrollArea {{ border: none; background: transparent; }}
    QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
    QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 5px; min-height: 30px; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
    """
