from __future__ import annotations

import csv
import io
import json
import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Analisis Sentimen Produk Sarana Farm — GRU & DistilBERT",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Multi-Theme System (Light, Dark & Farm Modes — High-Contrast Fix)
# ---------------------------------------------------------------------------
THEMES: Dict[str, dict] = {
    "Eduplex Terang": {
        "mode": "light",
        "mode_label": "Mode Terang",
        "canvas": "#FBFBFD",
        "surface": "#FFFFFF",
        "surface_subtle": "#F3F4F8",
        "input_bg": "#FFFFFF",
        "sidebar": "#161722",
        "sidebar_elevated": "#212232",
        "sidebar_line": "#2B2D42",
        "sidebar_ink": "#FFFFFF",
        "sidebar_muted": "#B8BDD0",
        "ink": "#161722",
        "ink_muted": "#4B5563",
        "ink_subtle": "#6B7280",
        "line": "#E5E7EB",
        "line_strong": "#CBD5E1",
        "accent": "#C8F159",
        "accent_hover": "#D4F85E",
        "accent_ink": "#161722",
        "accent_text_on_surface": "#3F6212",
        "shadow": "0 2px 14px rgba(22, 23, 34, 0.04)",
        "lavender_soft": "#EAE4FF",
        "lavender_border": "rgba(109, 92, 231, 0.25)",
        "lavender_ink": "#5140CC",
        "mint_soft": "#E4F6E8",
        "mint_border": "rgba(45, 106, 79, 0.25)",
        "mint_ink": "#1F543D",
        "peach_soft": "#FFF0E5",
        "peach_border": "rgba(224, 122, 95, 0.30)",
        "peach_ink": "#9A3E25",
        "coral": "#E76F51",
        "coral_soft": "#FDEEE9",
        "coral_border": "rgba(231, 111, 81, 0.30)",
        "coral_ink": "#B0321E",
        "bar_primary": "#161722",
        "bar_accent": "#C8F159",
        "bar_accent_line": "#99BE2C",
        "line_secondary": "#6D5CE7",
        "line_marker_border": "#161722",
        "bar_pos": "#C8F159",
        "bar_pos_line": "#99BE2C",
        "bar_neg": "#E76F51",
        "bar_neg_line": "#B0321E",
        "grid": "#ECEEF2",
        "tooltip_bg": "#161722",
        "tooltip_ink": "#FFFFFF",
        "cm_gru_scale": [[0.0, "#F6F7FA"], [0.45, "#E2E4EC"], [1.0, "#B4B9CB"]],
        "cm_bert_scale": [[0.0, "#F6F7FA"], [0.45, "#E8F9B3"], [1.0, "#C8F159"]],
        "cm_text_color": "#161722",
        "progress_track": "#E5E7EB",
        "label_text": {
            "negative": "#B0321E",
            "neutral": "#5140CC",
            "positive": "#1F543D",
            "others": "#9A3E25",
        },
        "label_soft_bg": {
            "negative": "#FDEEE9",
            "neutral": "#EAE4FF",
            "positive": "#E4F6E8",
            "others": "#FFF0E5",
        },
        "label_colors": {
            "negative": "#E76F51",
            "neutral": "#6D5CE7",
            "positive": "#2D6A4F",
            "others": "#E07A5F",
        },
    },
    "Eduplex Gelap": {
        "mode": "dark",
        "mode_label": "Mode Gelap",
        "canvas": "#0F111A",
        "surface": "#181B27",
        "surface_subtle": "#222637",
        "input_bg": "#121520",
        "sidebar": "#0B0C14",
        "sidebar_elevated": "#181B27",
        "sidebar_line": "#282D42",
        "sidebar_ink": "#F3F4F8",
        "sidebar_muted": "#A9B1C7",
        "ink": "#F3F4F8",
        "ink_muted": "#C5CBD9",
        "ink_subtle": "#9CA5BC",
        "line": "#2C3248",
        "line_strong": "#3E4663",
        "accent": "#C8F159",
        "accent_hover": "#D4F85E",
        "accent_ink": "#161722",
        "accent_text_on_surface": "#C8F159",
        "shadow": "0 4px 18px rgba(0, 0, 0, 0.35)",
        "lavender_soft": "#242044",
        "lavender_border": "rgba(167, 155, 255, 0.32)",
        "lavender_ink": "#CFC6FF",
        "mint_soft": "#153226",
        "mint_border": "rgba(110, 221, 165, 0.28)",
        "mint_ink": "#8BE5B5",
        "peach_soft": "#3A261B",
        "peach_border": "rgba(255, 168, 128, 0.30)",
        "peach_ink": "#FFC2A1",
        "coral": "#E76F51",
        "coral_soft": "#3D1D1A",
        "coral_border": "rgba(255, 138, 117, 0.32)",
        "coral_ink": "#FFA899",
        "bar_primary": "#7C86A6",
        "bar_accent": "#C8F159",
        "bar_accent_line": "#E0FA8F",
        "line_secondary": "#A79BFF",
        "line_marker_border": "#0F111A",
        "bar_pos": "#C8F159",
        "bar_pos_line": "#E0FA8F",
        "bar_neg": "#F08064",
        "bar_neg_line": "#FFB09C",
        "grid": "#2A3045",
        "tooltip_bg": "#25293B",
        "tooltip_ink": "#F3F4F8",
        "cm_gru_scale": [[0.0, "#1B1F2E"], [0.45, "#2E354E"], [1.0, "#4B567D"]],
        "cm_bert_scale": [[0.0, "#1B1F2E"], [0.45, "#3E5322"], [1.0, "#6E922A"]],
        "cm_text_color": "#F5F7FC",
        "progress_track": "#2C3248",
        "label_text": {
            "negative": "#FFA899",
            "neutral": "#CFC6FF",
            "positive": "#8BE5B5",
            "others": "#FFC2A1",
        },
        "label_soft_bg": {
            "negative": "#3D1D1A",
            "neutral": "#242044",
            "positive": "#153226",
            "others": "#3A261B",
        },
        "label_colors": {
            "negative": "#F08064",
            "neutral": "#9A8CFF",
            "positive": "#52B788",
            "others": "#F4A261",
        },
    },
    "Sarana Farm Hijau": {
        "mode": "light",
        "mode_label": "Mode Terang",
        "canvas": "#F4F8F4",
        "surface": "#FFFFFF",
        "surface_subtle": "#EAF2EB",
        "input_bg": "#FFFFFF",
        "sidebar": "#1B3B2B",
        "sidebar_elevated": "#264F3A",
        "sidebar_line": "#32634A",
        "sidebar_ink": "#F4FBF6",
        "sidebar_muted": "#BCD8C8",
        "ink": "#132A1F",
        "ink_muted": "#375447",
        "ink_subtle": "#506E60",
        "line": "#D6E5D9",
        "line_strong": "#B3CCB8",
        "accent": "#B7E4C7",
        "accent_hover": "#CAEFD7",
        "accent_ink": "#132A1F",
        "accent_text_on_surface": "#1B5E3F",
        "shadow": "0 2px 14px rgba(19, 42, 31, 0.05)",
        "lavender_soft": "#ECE8FA",
        "lavender_border": "rgba(96, 80, 200, 0.22)",
        "lavender_ink": "#4C3EB8",
        "mint_soft": "#DFF3E6",
        "mint_border": "rgba(27, 94, 63, 0.24)",
        "mint_ink": "#184F35",
        "peach_soft": "#FFF0E2",
        "peach_border": "rgba(208, 108, 66, 0.28)",
        "peach_ink": "#8E3D1C",
        "coral": "#DC6444",
        "coral_soft": "#FCECE7",
        "coral_border": "rgba(220, 100, 68, 0.28)",
        "coral_ink": "#9E2E17",
        "bar_primary": "#1B3B2B",
        "bar_accent": "#52B788",
        "bar_accent_line": "#2D6A4F",
        "line_secondary": "#D97706",
        "line_marker_border": "#132A1F",
        "bar_pos": "#52B788",
        "bar_pos_line": "#2D6A4F",
        "bar_neg": "#DC6444",
        "bar_neg_line": "#9E2E17",
        "grid": "#E1ECE3",
        "tooltip_bg": "#132A1F",
        "tooltip_ink": "#F4FBF6",
        "cm_gru_scale": [[0.0, "#F2F6F3"], [0.45, "#D5E4DA"], [1.0, "#9EBFA9"]],
        "cm_bert_scale": [[0.0, "#F2F6F3"], [0.45, "#D2F1DC"], [1.0, "#74C69D"]],
        "cm_text_color": "#132A1F",
        "progress_track": "#DCE8DE",
        "label_text": {
            "negative": "#9E2E17",
            "neutral": "#4C3EB8",
            "positive": "#184F35",
            "others": "#8E3D1C",
        },
        "label_soft_bg": {
            "negative": "#FCECE7",
            "neutral": "#ECE8FA",
            "positive": "#DFF3E6",
            "others": "#FFF0E2",
        },
        "label_colors": {
            "negative": "#DC6444",
            "neutral": "#6355C7",
            "positive": "#2D6A4F",
            "others": "#D9824C",
        },
    },
    "Midnight Farm Gelap": {
        "mode": "dark",
        "mode_label": "Mode Gelap",
        "canvas": "#0D1612",
        "surface": "#15241D",
        "surface_subtle": "#1E3329",
        "input_bg": "#101C16",
        "sidebar": "#08100C",
        "sidebar_elevated": "#162A20",
        "sidebar_line": "#244033",
        "sidebar_ink": "#ECF5F0",
        "sidebar_muted": "#9EC0AE",
        "ink": "#ECF5F0",
        "ink_muted": "#C1D6CA",
        "ink_subtle": "#94B3A2",
        "line": "#274336",
        "line_strong": "#385D4B",
        "accent": "#C8F159",
        "accent_hover": "#D4F85E",
        "accent_ink": "#132A1F",
        "accent_text_on_surface": "#C8F159",
        "shadow": "0 4px 18px rgba(0, 0, 0, 0.38)",
        "lavender_soft": "#22243E",
        "lavender_border": "rgba(167, 155, 255, 0.30)",
        "lavender_ink": "#CFC6FF",
        "mint_soft": "#163B29",
        "mint_border": "rgba(125, 224, 173, 0.30)",
        "mint_ink": "#94EDBE",
        "peach_soft": "#382819",
        "peach_border": "rgba(244, 162, 97, 0.32)",
        "peach_ink": "#FFC794",
        "coral": "#E76F51",
        "coral_soft": "#3B1E1B",
        "coral_border": "rgba(240, 128, 100, 0.34)",
        "coral_ink": "#FFAB9B",
        "bar_primary": "#6E9A84",
        "bar_accent": "#C8F159",
        "bar_accent_line": "#E0FA8F",
        "line_secondary": "#F4A261",
        "line_marker_border": "#0D1612",
        "bar_pos": "#C8F159",
        "bar_pos_line": "#E0FA8F",
        "bar_neg": "#F08064",
        "bar_neg_line": "#FFB09C",
        "grid": "#243E32",
        "tooltip_bg": "#1F352B",
        "tooltip_ink": "#ECF5F0",
        "cm_gru_scale": [[0.0, "#16241D"], [0.45, "#254033"], [1.0, "#3D6A54"]],
        "cm_bert_scale": [[0.0, "#16241D"], [0.45, "#325429"], [1.0, "#5B8F35"]],
        "cm_text_color": "#F2FAF5",
        "progress_track": "#274336",
        "label_text": {
            "negative": "#FFAB9B",
            "neutral": "#CFC6FF",
            "positive": "#94EDBE",
            "others": "#FFC794",
        },
        "label_soft_bg": {
            "negative": "#3B1E1B",
            "neutral": "#22243E",
            "positive": "#163B29",
            "others": "#382819",
        },
        "label_colors": {
            "negative": "#F08064",
            "neutral": "#9A8CFF",
            "positive": "#52B788",
            "others": "#F4A261",
        },
    },
}

DEFAULT_THEME = "Eduplex Terang"
if "theme_name" not in st.session_state or st.session_state.theme_name not in THEMES:
    st.session_state.theme_name = DEFAULT_THEME
THEME = THEMES[st.session_state.theme_name]


def build_theme_css(t: dict) -> str:
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700&display=swap');

:root {{
  color-scheme: {t['mode']};
  --canvas: {t['canvas']};
  --surface: {t['surface']};
  --surface-subtle: {t['surface_subtle']};
  --input-bg: {t['input_bg']};
  --sidebar: {t['sidebar']};
  --sidebar-elevated: {t['sidebar_elevated']};
  --sidebar-line: {t['sidebar_line']};
  --sidebar-ink: {t['sidebar_ink']};
  --sidebar-muted: {t['sidebar_muted']};
  --ink: {t['ink']};
  --ink-muted: {t['ink_muted']};
  --ink-subtle: {t['ink_subtle']};
  --line: {t['line']};
  --line-strong: {t['line_strong']};
  --accent: {t['accent']};
  --accent-hover: {t['accent_hover']};
  --accent-ink: {t['accent_ink']};
  --accent-text: {t['accent_text_on_surface']};
  --shadow: {t['shadow']};
  --lavender-soft: {t['lavender_soft']};
  --lavender-border: {t['lavender_border']};
  --lavender-ink: {t['lavender_ink']};
  --mint-soft: {t['mint_soft']};
  --mint-border: {t['mint_border']};
  --mint-ink: {t['mint_ink']};
  --peach-soft: {t['peach_soft']};
  --peach-border: {t['peach_border']};
  --peach-ink: {t['peach_ink']};
  --coral: {t['coral']};
  --coral-soft: {t['coral_soft']};
  --coral-border: {t['coral_border']};
  --coral-ink: {t['coral_ink']};
  --progress-track: {t['progress_track']};
}}

/* Root containers & base typography */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
  background-color: var(--canvas) !important;
  color: var(--ink) !important;
  font-family: 'DM Sans', 'Plus Jakarta Sans', system-ui, sans-serif;
  color-scheme: {t['mode']};
}}

[data-testid="stHeader"] {{
  background-color: var(--canvas) !important;
  color: var(--ink) !important;
}}

[data-testid="stToolbar"] button,
[data-testid="stHeader"] button,
[data-testid="collapsedControl"] button,
[data-testid="stSidebarCollapseButton"] button {{
  color: var(--ink) !important;
}}

[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4,
[data-testid="stMain"] h5,
[data-testid="stMain"] h6 {{
  font-family: 'Plus Jakarta Sans', 'DM Sans', system-ui, sans-serif !important;
  color: var(--ink) !important;
}}

[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] em,
[data-testid="stMain"] [data-testid="stWidgetLabel"] p,
[data-testid="stMain"] [data-testid="stWidgetLabel"] label,
[data-testid="stMain"] label,
[data-testid="stMain"] .stCheckbox label span,
[data-testid="stMain"] .stCheckbox p {{
  color: var(--ink) !important;
}}

[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] p,
[data-testid="stMain"] [data-testid="stCaptionContainer"] span {{
  color: var(--ink-muted) !important;
}}

[data-testid="stMain"] code {{
  background-color: var(--surface-subtle) !important;
  color: var(--ink) !important;
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 0.08rem 0.35rem;
}}

/* Sidebar (scoped so dropdown popovers & active pills stay legible) */
section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div {{
  background-color: var(--sidebar) !important;
  border-right: 1px solid var(--sidebar-line);
  color: var(--sidebar-ink) !important;
}}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] label {{
  color: var(--sidebar-ink) !important;
}}

section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
  color: var(--sidebar-muted) !important;
}}

section[data-testid="stSidebar"] button[kind="header"],
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {{
  color: var(--sidebar-ink) !important;
}}

section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label {{
  padding: 0.45rem 0.9rem;
  border-radius: 9999px;
  transition: background-color 150ms ease;
  margin-bottom: 0.25rem;
  background-color: transparent;
}}

section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label p,
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label span {{
  color: var(--sidebar-ink) !important;
}}

section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:hover {{
  background-color: var(--sidebar-elevated);
}}

section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label[data-checked="true"],
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:has(input:checked) {{
  background-color: var(--accent) !important;
}}

section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:has(input:checked) p,
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:has(input:checked) span,
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label[data-checked="true"] p,
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label[data-checked="true"] span {{
  color: var(--accent-ink) !important;
  font-weight: 700 !important;
}}

section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
  background-color: var(--sidebar-elevated) !important;
  border: 1px solid var(--sidebar-line) !important;
  color: var(--sidebar-ink) !important;
  border-radius: 12px !important;
}}

section[data-testid="stSidebar"] div[data-baseweb="select"] span,
section[data-testid="stSidebar"] div[data-baseweb="select"] input,
section[data-testid="stSidebar"] div[data-baseweb="select"] svg {{
  color: var(--sidebar-ink) !important;
  fill: var(--sidebar-ink) !important;
}}

section[data-testid="stSidebar"] hr {{
  border-color: var(--sidebar-line) !important;
}}

/* Inputs, textareas & selects in main area */
[data-testid="stMain"] div[data-baseweb="input"] > div,
[data-testid="stMain"] div[data-baseweb="base-input"],
[data-testid="stMain"] div[data-baseweb="textarea"] > div,
[data-testid="stMain"] textarea,
[data-testid="stMain"] input[type="text"],
[data-testid="stMain"] div[data-baseweb="select"] > div {{
  background-color: var(--input-bg) !important;
  border-color: var(--line-strong) !important;
  color: var(--ink) !important;
  border-radius: 12px !important;
}}

[data-testid="stMain"] textarea::placeholder,
[data-testid="stMain"] input::placeholder {{
  color: var(--ink-subtle) !important;
}}

[data-testid="stMain"] div[data-baseweb="select"] span,
[data-testid="stMain"] div[data-baseweb="select"] svg {{
  color: var(--ink) !important;
  fill: var(--ink) !important;
}}

/* BaseWeb dropdown popover / listbox (mounted at document root) */
div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
ul[role="listbox"] {{
  background-color: var(--surface) !important;
  color: var(--ink) !important;
  border: 1px solid var(--line-strong) !important;
  border-radius: 12px !important;
}}

ul[role="listbox"] li,
li[role="option"],
li[role="option"] span,
li[role="option"] div {{
  background-color: transparent !important;
  color: var(--ink) !important;
}}

li[role="option"]:hover,
li[role="option"][aria-selected="true"] {{
  background-color: var(--surface-subtle) !important;
  color: var(--ink) !important;
}}

/* Expanders */
[data-testid="stExpander"] {{
  background-color: var(--surface) !important;
  border: 1px solid var(--line) !important;
  border-radius: 16px !important;
  overflow: hidden;
}}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary svg {{
  background-color: var(--surface) !important;
  color: var(--ink) !important;
  fill: var(--ink) !important;
}}

[data-testid="stExpanderDetails"] {{
  background-color: var(--surface) !important;
  color: var(--ink) !important;
}}

/* File uploader */
div[data-testid="stFileUploader"] {{
  background: var(--surface) !important;
  border: 2px dashed var(--line-strong) !important;
  border-radius: 18px !important;
  padding: 0.75rem !important;
}}

div[data-testid="stFileUploaderDropzone"] {{
  background-color: var(--surface-subtle) !important;
  border-radius: 14px !important;
  color: var(--ink) !important;
}}

div[data-testid="stFileUploaderDropzone"] span,
div[data-testid="stFileUploaderDropzone"] small,
div[data-testid="stFileUploaderDropzone"] div,
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFileName"],
div[data-testid="stFileUploader"] small {{
  color: var(--ink) !important;
}}

div[data-testid="stFileUploaderDropzone"] button {{
  background-color: var(--accent) !important;
  color: var(--accent-ink) !important;
  border: none !important;
  border-radius: 9999px !important;
  font-weight: 600 !important;
}}

/* Sliders & Progress bars */
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"],
[data-testid="stSlider"] p,
[data-testid="stSlider"] span {{
  color: var(--ink) !important;
}}

[data-testid="stProgress"] p,
[data-testid="stProgress"] span {{
  color: var(--ink) !important;
}}

[data-testid="stProgress"] > div > div > div {{
  background-color: var(--progress-track) !important;
}}

[data-testid="stProgress"] > div > div > div > div {{
  background-color: var(--accent) !important;
}}

/* Alerts (st.info / st.warning) */
div[data-testid="stAlert"] {{
  background-color: var(--surface-subtle) !important;
  border: 1px solid var(--line-strong) !important;
  border-radius: 14px !important;
}}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span,
div[data-testid="stAlert"] svg {{
  color: var(--ink) !important;
  fill: var(--ink) !important;
}}

/* Dataframe container */
[data-testid="stDataFrame"] {{
  border: 1px solid var(--line);
  border-radius: 14px;
  overflow: hidden;
}}

/* Custom cards & notices */
.edu-card {{
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 18px;
  padding: 1.15rem 1.35rem;
  box-shadow: var(--shadow);
  margin-bottom: 0.9rem;
  color: var(--ink);
}}

.edu-hero {{
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 20px;
  padding: 1.25rem 1.5rem;
  box-shadow: var(--shadow);
  margin-bottom: 1rem;
  display: flex;
  gap: 1rem;
  align-items: flex-start;
  color: var(--ink);
}}

.edu-hero-icon {{
  width: 44px;
  height: 44px;
  border-radius: 9999px;
  background: var(--mint-soft);
  color: var(--mint-ink);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.3rem;
  flex-shrink: 0;
}}

.edu-kpi {{
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 18px;
  padding: 1.1rem 1.25rem;
  box-shadow: var(--shadow);
  color: var(--ink);
}}

.edu-kpi-label {{
  font-size: 0.78rem;
  font-weight: 500;
  color: var(--ink-muted);
}}

.edu-kpi-value {{
  font-family: 'IBM Plex Mono', monospace;
  font-size: 1.6rem;
  font-weight: 700;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
  margin-top: 0.35rem;
  line-height: 1.2;
}}

.edu-kpi-sub {{
  font-size: 0.76rem;
  font-weight: 600;
  margin-top: 0.35rem;
  font-variant-numeric: tabular-nums;
  color: var(--ink-muted);
}}

.edu-pill-lime {{
  display: inline-block;
  background: var(--accent);
  color: var(--accent-ink);
  border-radius: 9999px;
  padding: 0.15rem 0.65rem;
  font-size: 0.75rem;
  font-weight: 700;
  font-family: 'IBM Plex Mono', monospace;
}}

.edu-notice {{
  border-radius: 16px;
  padding: 0.85rem 1.1rem;
  font-size: 0.85rem;
  margin-bottom: 1rem;
  line-height: 1.5;
}}

.edu-notice code {{
  background: rgba(127, 127, 127, 0.16) !important;
  color: inherit !important;
  border: none !important;
}}

.edu-notice-lavender {{
  background: var(--lavender-soft);
  border: 1px solid var(--lavender-border);
  color: var(--lavender-ink);
}}

.edu-notice-peach {{
  background: var(--peach-soft);
  border: 1px solid var(--peach-border);
  color: var(--peach-ink);
}}

.edu-notice-mint {{
  background: var(--mint-soft);
  border: 1px solid var(--mint-border);
  color: var(--mint-ink);
}}

.edu-notice-coral {{
  background: var(--coral-soft);
  border: 1px solid var(--coral-border);
  color: var(--coral-ink);
}}

.edu-result-box {{
  border-radius: 18px;
  padding: 1.15rem 1.35rem;
  margin-bottom: 1rem;
  border: 1px solid var(--line);
}}

/* Buttons */
.stButton > button, .stDownloadButton > button {{
  border-radius: 9999px !important;
  font-weight: 600 !important;
  font-size: 0.82rem !important;
  background-color: var(--surface) !important;
  color: var(--ink) !important;
  border: 1px solid var(--line-strong) !important;
  padding: 0.42rem 1.1rem !important;
  transition: background-color 150ms ease, border-color 150ms ease;
}}

.stButton > button:hover, .stDownloadButton > button:hover {{
  background-color: var(--surface-subtle) !important;
  border-color: var(--accent) !important;
  color: var(--ink) !important;
}}

.stButton > button p, .stDownloadButton > button p,
.stButton > button span, .stDownloadButton > button span {{
  color: inherit !important;
}}

.stButton > button[kind="primary"] {{
  background-color: var(--accent) !important;
  color: var(--accent-ink) !important;
  border: none !important;
}}

.stButton > button[kind="primary"]:hover {{
  background-color: var(--accent-hover) !important;
  color: var(--accent-ink) !important;
}}

/* Sidebar brand & footer */
.sidebar-brand {{
  display: flex;
  align-items: center;
  gap: 0.65rem;
  padding: 0.3rem 0.2rem 1rem 0.2rem;
  border-bottom: 1px solid var(--sidebar-line);
  margin-bottom: 0.9rem;
}}

.sidebar-brand-icon {{
  width: 34px;
  height: 34px;
  border-radius: 9999px;
  background: var(--accent);
  color: var(--accent-ink);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.1rem;
  flex-shrink: 0;
}}

.sidebar-badge {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: var(--coral);
  color: #FFFFFF;
  border-radius: 9999px;
  min-width: 20px;
  height: 20px;
  padding: 0 6px;
  font-size: 0.7rem;
  font-weight: 700;
}}
</style>
"""


st.markdown(build_theme_css(THEME), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Constants & Indonesian NLP Pipeline (ported from Google Colab script)
# ---------------------------------------------------------------------------
LABELS = ["negative", "neutral", "positive", "others"]
LABEL_DISPLAY = {
    "negative": "Negatif",
    "neutral": "Netral",
    "positive": "Positif",
    "others": "Others",
}
LABEL_COLORS = {
    "negative": "#E76F51",
    "neutral": "#6D5CE7",
    "positive": "#2D6A4F",
    "others": "#E07A5F",
}
LABEL_TEXT_COLORS = {
    "negative": "#C2412C",
    "neutral": "#6D5CE7",
    "positive": "#2D6A4F",
    "others": "#B85C42",
}
LABEL_SOFT_BG = {
    "negative": "#FDEEE9",
    "neutral": "#EAE4FF",
    "positive": "#E4F6E8",
    "others": "#FFF0E5",
}
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}

SLANG_MAP = {
    "yg": "yang", "bgt": "banget", "bngt": "banget", "bgtu": "begitu",
    "tdk": "tidak", "gak": "tidak", "ga": "tidak", "nggak": "tidak",
    "ngga": "tidak", "gk": "tidak", "kagak": "tidak", "blm": "belum",
    "blom": "belum", "jgn": "jangan", "udh": "sudah", "sdh": "sudah",
    "dah": "sudah", "kmrn": "kemarin", "bgs": "bagus", "bgus": "bagus",
    "bsg": "bagus", "bgtus": "bagus", "dgn": "dengan", "dr": "dari",
    "jg": "juga", "aja": "saja", "aj": "saja", "sy": "saya",
    "trs": "terus", "sm": "sama", "tp": "tapi", "tpi": "tapi",
    "kl": "kalau", "klo": "kalau", "kalo": "kalau", "krn": "karena",
    "karna": "karena", "recomended": "recommended", "rekomen": "recommended",
    "rekomendasi": "recommended", "mantul": "mantap betul", "cpt": "cepat",
    "cepet": "cepat", "cpet": "cepat", "bocor": "rusak", "layu": "mati",
    "kering": "mati", "zonk": "buruk",
}

EMOJI_MAP = {
    "👍": " bagus ", "👌": " oke ", "❤️": " suka ", "❤": " suka ",
    "😍": " sangat suka ", "🥰": " sangat suka ", "⭐": " bintang ",
    "🌟": " sangat bagus ", "💯": " mantap ", "😡": " marah ",
    "🤬": " sangat kecewa ", "👎": " jelek ", "😭": " kecewa ",
    "😢": " kecewa ", "💔": " rusak ", "🙏": " terima kasih ", "🙂": " biasa ",
}

NEG_PHRASE_1 = re.compile(
    r"\b(tidak|bukan|jangan|kurang|belum|tanpa|batal)\s+(bagus|mantap|oke|ok|sip|puas|sesuai|subur|segar|bermanfaat|recommended)\b"
)
NEG_PHRASE_2 = re.compile(
    r"\b(tidak|bukan|jangan|kurang|belum|tanpa)\s+(kecewa|rusak|mati|busuk|jelek|buruk|mahal|lama)\b"
)

POS_TERMS = {
    "bagus": 1.5, "mantap": 1.8, "oke": 1.0, "ok": 1.0, "sip": 1.2,
    "recommended": 2.0, "puas": 1.8, "cepat": 1.0, "ramah": 1.0, "subur": 2.0,
    "segar": 1.8, "bermanfaat": 1.6, "alhamdulillah": 1.2, "ori": 1.5,
    "original": 1.5, "sesuai": 1.2, "tebal": 1.0, "rapi": 1.0,
    "pos_kecewa": 1.5, "pos_rusak": 1.5, "pos_mati": 1.5, "pos_jelek": 1.5,
}
NEG_TERMS = {
    "jelek": -1.8, "buruk": -1.8, "kecewa": -2.2, "rusak": -2.0, "mati": -2.2,
    "busuk": -2.2, "parah": -2.0, "zonk": -2.5, "bohong": -2.5, "palsu": -2.5,
    "bocor": -2.0, "layu": -1.8, "kering": -1.2, "mahal": -1.0, "lama": -0.8,
    "neg_bagus": -1.8, "neg_mantap": -1.8, "neg_oke": -1.4, "neg_sip": -1.4,
    "neg_puas": -2.0, "neg_sesuai": -2.0, "neg_subur": -1.8, "neg_recommended": -2.0,
}

DOMAIN_RE = re.compile(
    r"\b(pupuk|benih|bibit|tanaman|daun|akar|buah|cabai|padi|jagung|media|tanam|pot|polybag|kemasan|packing|pengiriman|kurir|ongkir|toko|seller|barang|produk|harga|kualitas)\b"
)
OTHERS_RE = re.compile(
    r"\b(promo|diskon|voucher|affiliate|affiliasi|slot|judi|pinjol|crypto|wa\b|whatsapp|instagram|tiktok|cek profil|follow|subscribe|cuaca|politik|bola|film|resep|curhat)\b"
)
ISSUE_RE = re.compile(r"\b(bocor|rusak|mati|busuk|palsu|zonk|neg_sesuai|neg_puas)\b")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
NON_WORD_RE = re.compile(r"[^\w\s.,!?]")
ELONG_RE = re.compile(r"([a-z])\1{2,}")
SPACE_RE = re.compile(r"\s+")
PUNCT_RE = re.compile(r"[.,!?]")


def normalize_label(val: object) -> Optional[str]:
    s = str(val or "").strip().lower()
    if s in LABELS:
        return s
    if s in {"negatif", "neg", "0"}:
        return "negative"
    if s in {"netral", "neu", "1"}:
        return "neutral"
    if s in {"positif", "pos", "2"}:
        return "positive"
    if s in {"other", "lainnya", "3"}:
        return "others"
    return None


def normalize_indonesian_review(text: object) -> str:
    t = str(text or "").lower().replace("\ufe0f", "").replace("\u200d", "")
    for emo, rep in EMOJI_MAP.items():
        clean_emo = emo.replace("\ufe0f", "").replace("\u200d", "")
        if clean_emo in t:
            t = t.replace(clean_emo, rep)
    if "http" in t or "www." in t:
        t = URL_RE.sub(" ", t)
    t = NON_WORD_RE.sub(" ", t)
    t = ELONG_RE.sub(r"\1\1", t).strip()
    if not t:
        return ""
    tokens = [SLANG_MAP.get(tok, tok) for tok in SPACE_RE.split(t)]
    t = " ".join(tokens)
    t = NEG_PHRASE_1.sub(r"neg_\2", t)
    t = NEG_PHRASE_2.sub(r"pos_\2", t)
    return SPACE_RE.sub(" ", t).strip()


def scored_rule_label(norm_text: str) -> Tuple[str, float, float, float, bool]:
    cleaned = PUNCT_RE.sub(" ", norm_text).strip()
    tokens = SPACE_RE.split(cleaned) if cleaned else []
    has_domain = bool(DOMAIN_RE.search(norm_text))
    has_others = bool(OTHERS_RE.search(norm_text))
    has_lex = any(tok in POS_TERMS or tok in NEG_TERMS for tok in tokens)
    if (has_others and not has_domain) or (len(tokens) <= 2 and not has_domain and not has_lex):
        return "others", 0.0, 0.0, 0.0, True

    pos_score = sum(POS_TERMS[tok] for tok in tokens if tok in POS_TERMS)
    neg_score = sum(abs(NEG_TERMS[tok]) for tok in tokens if tok in NEG_TERMS)
    if ISSUE_RE.search(norm_text) and pos_score > 0:
        neg_score += 1.0
    total = round(pos_score - neg_score, 2)
    if total >= 1.5 and neg_score <= 1.0:
        return "positive", total, pos_score, neg_score, False
    if total <= -1.2 and pos_score <= 1.5:
        return "negative", total, pos_score, neg_score, False
    return "neutral", total, pos_score, neg_score, False


@st.cache_data(show_spinner=False)
def process_raw_dataset(raw_texts: Tuple[str, ...], explicit_labels: Tuple[Optional[str], ...]) -> dict:
    raw_count = len(raw_texts)
    filtered_short = 0
    entries = []
    grouped: Dict[str, Counter] = defaultdict(Counter)

    for raw, exp_lbl in zip(raw_texts, explicit_labels):
        r = str(raw or "").strip()
        if not r:
            filtered_short += 1
            continue
        norm = normalize_indonesian_review(r)
        if len(norm) < 2:
            filtered_short += 1
            continue
        rule_lbl, score, _, _, _ = scored_rule_label(norm)
        lbl = exp_lbl if exp_lbl in LABELS else rule_lbl
        entries.append((r, norm, lbl, score))
        grouped[norm][lbl] += 1

    conflict_groups = sum(1 for c in grouped.values() if len(c) > 1)
    resolved = {k: c.most_common(1)[0][0] for k, c in grouped.items()}

    seen = set()
    rows = []
    class_counts = {l: 0 for l in LABELS}
    for r, norm, lbl, score in entries:
        if norm in seen:
            continue
        seen.add(norm)
        final_lbl = resolved.get(norm, lbl)
        class_counts[final_lbl] += 1
        rows.append({
            "id": len(rows) + 1,
            "Ulasan": r,
            "norm_text": norm,
            "rule_score": score,
            "label": final_lbl,
        })

    df = pd.DataFrame(rows)
    return {
        "raw_count": raw_count,
        "filtered_short": filtered_short,
        "conflict_groups": conflict_groups,
        "before_dedup": len(entries),
        "after_dedup": len(rows),
        "duplicates_removed": len(entries) - len(rows),
        "class_counts": class_counts,
        "df": df,
    }


def compute_split_and_weights(
    class_counts: Dict[str, int],
    enable_oversample: bool,
    minority_ratio: float,
    max_per_orig: int,
    weight_power: float,
    weight_clip: float = 4.0,
) -> dict:
    train_orig, val_cnt, test_cnt = {}, {}, {}
    for l in LABELS:
        total = class_counts.get(l, 0)
        tr = int(round(total * 0.7))
        rem = max(0, total - tr)
        va = rem // 2
        te = rem - va
        train_orig[l], val_cnt[l], test_cnt[l] = tr, va, te

    max_c = max(list(train_orig.values()) + [1])
    target = int(max_c * minority_ratio)
    synth, train_bal = {}, {}
    for l in LABELS:
        c = train_orig[l]
        add = min(max(0, target - c), c * max_per_orig) if (enable_oversample and c > 0) else 0
        synth[l] = add
        train_bal[l] = c + add

    total_bal = sum(train_bal.values())
    damped_pre = {}
    for l in LABELS:
        rw = total_bal / (4.0 * max(train_bal[l], 1))
        damped_pre[l] = min(weight_clip, max(0.1, rw ** weight_power))
    mean_dw = sum(damped_pre.values()) / 4.0 or 1.0
    damped_w = {l: round(damped_pre[l] / mean_dw, 4) for l in LABELS}

    return {
        "train_orig": train_orig,
        "train_bal": train_bal,
        "synth": synth,
        "val": val_cnt,
        "test": test_cnt,
        "damped_weights": damped_w,
        "train_orig_total": sum(train_orig.values()),
        "train_bal_total": total_bal,
        "synth_total": sum(synth.values()),
        "val_total": sum(val_cnt.values()),
        "test_total": sum(test_cnt.values()),
    }


def softmax(logits: List[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def lexicon_probs(norm_text: str):
    label, score, pos_s, neg_s, out_domain = scored_rule_label(norm_text)
    if out_domain:
        logits = [-1.4, -0.8, -1.5, 2.8]
    else:
        logits = [
            -score * 0.95 + (0.6 if neg_s > 1.2 else -0.3),
            1.15 - abs(score) * 0.65,
            score * 0.9 + (0.4 if pos_s > 1.2 else -0.3),
            -1.6 - (pos_s + neg_s) * 0.25,
        ]
    p = softmax(logits)
    return {LABELS[i]: p[i] for i in range(4)}, score, pos_s, neg_s, out_domain


def predict_live(text: str, tau: float) -> dict:
    cleaned = normalize_indonesian_review(text)
    probs, score, pos_s, neg_s, out_domain = lexicon_probs(cleaned)
    raw_pred = max(LABELS, key=lambda l: probs[l])
    pred = "negative" if probs["negative"] >= tau else raw_pred
    triggered = raw_pred != pred and pred == "negative"

    toks = [t for t in SPACE_RE.split(PUNCT_RE.sub(" ", cleaned).strip()) if t]
    matched = []
    seen = set()
    for t in toks:
        if t in seen:
            continue
        if t in POS_TERMS:
            seen.add(t)
            matched.append((t, f"+{POS_TERMS[t]}", "pos"))
        elif t in NEG_TERMS:
            seen.add(t)
            matched.append((t, f"{NEG_TERMS[t]}", "neg"))
        elif DOMAIN_RE.search(t):
            seen.add(t)
            matched.append((t, "(produk)", "domain"))
        elif OTHERS_RE.search(t):
            seen.add(t)
            matched.append((t, "(luar)", "others"))

    base_conf = probs[pred]
    words = [w for w in SPACE_RE.split(cleaned) if w]
    impacts = []
    for i in range(len(words)):
        masked = " ".join(words[:i] + words[i + 1:])
        if not masked:
            continue
        mp, *_ = lexicon_probs(masked)
        drop = round(base_conf - mp[pred], 4)
        impacts.append({"token": words[i], "impact": drop})
    impacts.sort(key=lambda x: abs(x["impact"]), reverse=True)

    return {
        "cleaned": cleaned,
        "prediction": pred,
        "raw_prediction": raw_pred,
        "triggered": triggered,
        "confidence": base_conf,
        "rule_score": score,
        "pos_score": pos_s,
        "neg_score": neg_s,
        "out_of_domain": out_domain,
        "probs": probs,
        "matched": matched,
        "impacts": impacts[:8],
    }


def build_confusion_matrix(df: pd.DataFrame, pred_col: str) -> np.ndarray:
    cm = np.zeros((4, 4), dtype=int)
    for t_lbl, p_lbl in zip(df["true_label"], df[pred_col]):
        if t_lbl in LABEL2ID and p_lbl in LABEL2ID:
            cm[LABEL2ID[t_lbl], LABEL2ID[p_lbl]] += 1
    return cm


def compute_metrics_from_cm(cm: np.ndarray, model_name: str) -> dict:
    n = max(int(cm.sum()), 1)
    correct = int(np.trace(cm))
    precs, recs, f1s, supports = [], [], [], []
    for i in range(4):
        tp = int(cm[i, i])
        r_sum = int(cm[i, :].sum())
        c_sum = int(cm[:, i].sum())
        p = tp / c_sum if c_sum > 0 else 0.0
        r = tp / r_sum if r_sum > 0 else 0.0
        f = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precs.append(p)
        recs.append(r)
        f1s.append(f)
        supports.append(r_sum)
    return {
        "model": model_name,
        "test_samples": int(cm.sum()),
        "accuracy": correct / n,
        "precision_macro": sum(precs) / 4.0,
        "recall_macro": sum(recs) / 4.0,
        "f1_macro": sum(f1s) / 4.0,
        "f1_weighted": sum(f * s for f, s in zip(f1s, supports)) / n,
    }


def recalibrate_df(df: pd.DataFrame, tau: float) -> pd.DataFrame:
    prob_cols = ["prob_negative", "prob_neutral", "prob_positive", "prob_others"]
    if not all(c in df.columns for c in prob_cols):
        return df.copy()
    out = df.copy()
    preds, confs, losses, statuses = [], [], [], []
    for _, row in out.iterrows():
        probs = {LABELS[i]: float(row[prob_cols[i]]) for i in range(4)}
        raw_p = max(LABELS, key=lambda l: probs[l])
        p = "negative" if probs["negative"] >= tau else raw_p
        true_p = max(probs.get(row["true_label"], 1e-6), 1e-6)
        preds.append(p)
        confs.append(round(max(probs.values()), 4))
        losses.append(round(-math.log(true_p), 4))
        statuses.append("BENAR" if p == row["true_label"] else "SALAH")
    out["pred_label"] = preds
    out["confidence"] = confs
    out["unweighted_loss"] = losses
    out["status"] = statuses
    return out


# ---------------------------------------------------------------------------
# Built-in Sample Data (Subset of real Sarana Farm Dataset.csv reviews)
# ---------------------------------------------------------------------------
SAMPLE_REVIEWS = [
    "Mantap... Sesuai harapan. 👍👍👍",
    "Baranya bagus sesuai pesanan",
    "Kualitas pengerjaan: Bagus Performa: Bagus",
    "Sesuai pesan,, semoga nantinya bisa tumbuh subur",
    "Produknya bagus datangnya sesuai",
    "Baru nyobain dan udah dua kali pakai, hasilnya baik, pohonnya subur dan buahnya berkembang baik",
    "Kualitas produk: Bagus",
    "Baru mau coba, semoga tumbuh subur",
    "Udah nyampe langsung di coba di tanaman²ku semoga makin subur",
    "Respon cepat, pengiriman super cepat. Pesanan sudah diterima dengan baik, semoga bermanfaat. Terima kasih banyak bro.",
    "Media tanamnya bagus, membeli media tanam ini sudah yang ke-empat kalinya",
    "Cpt sampai peking rapih dan aman moga pupuknya bikin tanaman subur dan berbuah lebat dan berkah hasilnya",
    "sangat baguss untuk pemulaa,barang pun ori, pasti balik sini lagi lah beli pupuk",
    "Pupuk nya sampai dengan selamat Semoga tanaman ku tumbuh semakin subur",
    "Bibitnya bagus banget, cepat sampai juga",
    "Pekingannya bagus rapi, sampai dalam keadaan sangat bagus. Pokoknya rekomen banget.",
    "Paket sampai dengan baik,packingan tebal dan,pengiriman cepat",
    "Goooodd quality ,, udah 2x blnja dsini",
    "Alhamdulillah paketnya sudah sampai dengan baik semoga cocok untuk tanaman saya",
    "Paket udh diterima,kurir ramah,cepet",
    "Kualitas pengerjaan: Barang sesuai deskripsi,to blom dicoba, semoga bsgus",
    "Sesuai pesanan,.seller amanah",
    "Baru 6 hari pakai udah tumbuh tunas baru ,luar biasa",
    "Selalu langganan di sini, akar tumbuh sehaat",
    "Semoga bisa tumbuh dengan baik,sesuai iklan",
    "semoga berhasil buat nanam pohon cabe",
    "Paket sdh diterima.. Dan lagi cari waktu utk aplikasi pada tanaman..",
    "produk oke, cuma sedikit patah tapi masih bisa di gunakan",
    "Pengiriman cepat dan packaging aman",
    "Barang sudah sampai Terimakasih",
    "Ok barang d terima gk tau hasilnya... blm d coba",
    "Kenapa y baru d cobak 3 hri daun bunga saya agak kuning.",
    "Toko tidak amanah barang yg datang tidak sesuai dengan. Cukup sekali aja tau toko ini",
    "Agak tipiss, belum di coba untuk berkebun semoga tidak mudah bocor",
    "Tidak sesuai dengan pesanan",
    "Kecewa, mesen cabe yang dateng jagung",
    "Biji sdkit sekali tdk sesuai d kemasan bijinya cuman 50 kecewa",
    "Gk sesuai. Isi dikit bayar mahal lain yg di pesan.. Lain yg datang.... Kecewa",
    "Paketnya rusak.sangar kecewa.udah tnggu lama.pas sampek udah bocor lagi😡",
    "Udah saya coba tapi ngga numbuh palsu ngga kaya di iklan",
    "packing an nya di tingkatkan lagi ya kak patah tutupnya jadi bocor tinggi setengah kecewa banget 😣",
    "lumayan",
    "Josjis",
    "mantep",
    "Performa: top",
    "Terimakasih",
    "Semoga cocok",
    "Mantap... Sesuai harapan. 👍👍👍",
    "Baranya bagus sesuai pesanan",
    "Goooodd quality ,, udah 2x blnja dsini",
    "Kecewa, mesen cabe yang dateng jagung",
]

QUICK_EXAMPLES = {
    "Positif": "Mantap... Sesuai harapan. 👍👍👍",
    "Netral": "Paket sdh diterima.. Dan lagi cari waktu utk aplikasi pada tanaman..",
    "Negatif": "Kecewa, mesen cabe yang dateng jagung",
    "Others": "lumayan",
}

SAMPLE_GRU_HIST = pd.DataFrame([
    {"epoch": 1, "train_acc": 0.562, "val_acc": 0.641, "val_loss": 0.648},
    {"epoch": 2, "train_acc": 0.728, "val_acc": 0.735, "val_loss": 0.512},
    {"epoch": 3, "train_acc": 0.805, "val_acc": 0.774, "val_loss": 0.449},
    {"epoch": 4, "train_acc": 0.848, "val_acc": 0.791, "val_loss": 0.427},
    {"epoch": 5, "train_acc": 0.879, "val_acc": 0.796, "val_loss": 0.438},
    {"epoch": 6, "train_acc": 0.902, "val_acc": 0.788, "val_loss": 0.456},
])

SAMPLE_BERT_HIST = pd.DataFrame([
    {"epoch": 1, "train_acc": 0.784, "val_acc": 0.842, "val_loss": 0.354},
    {"epoch": 2, "train_acc": 0.896, "val_acc": 0.879, "val_loss": 0.278},
    {"epoch": 3, "train_acc": 0.934, "val_acc": 0.886, "val_loss": 0.265},
])


def make_sample_predictions() -> pd.DataFrame:
    rows = [
        ("Mantap... Sesuai harapan. 👍👍👍", "positive", "positive", "positive", [0.012, 0.038, 0.942, 0.008]),
        ("Baranya bagus sesuai pesanan", "positive", "positive", "positive", [0.011, 0.054, 0.928, 0.007]),
        ("Bibitnya bagus banget, cepat sampai juga", "positive", "positive", "positive", [0.008, 0.031, 0.954, 0.007]),
        ("Media tanamnya bagus, membeli media tanam ini sudah yang ke-empat kalinya", "positive", "positive", "positive", [0.011, 0.047, 0.936, 0.006]),
        ("Pekingannya bagus rapi, sampai dalam keadaan sangat bagus. Pokoknya rekomen banget.", "positive", "positive", "positive", [0.009, 0.041, 0.941, 0.009]),
        ("Paket sampai dengan baik,packingan tebal dan,pengiriman cepat", "positive", "positive", "positive", [0.014, 0.062, 0.916, 0.008]),
        ("Alhamdulillah , produk sesuai pesanan", "positive", "positive", "negative", [0.068, 0.081, 0.842, 0.009]),
        ("Produknya bagus datangnya sesuai", "positive", "positive", "positive", [0.019, 0.035, 0.938, 0.008]),
        ("Pengiriman cepat barang sesuai", "positive", "positive", "positive", [0.011, 0.062, 0.919, 0.008]),
        ("Kualitas pengerjaan: Puas dan bagus", "positive", "positive", "positive", [0.022, 0.068, 0.902, 0.008]),
        ("Paket sdh diterima.. Dan lagi cari waktu utk aplikasi pada tanaman..", "neutral", "neutral", "neutral", [0.032, 0.874, 0.068, 0.026]),
        ("Barang sudah sampai Terimakasih", "neutral", "neutral", "neutral", [0.041, 0.861, 0.078, 0.020]),
        ("Goooodd quality ,, udah 2x blnja dsini", "neutral", "neutral", "positive", [0.061, 0.685, 0.241, 0.013]),
        ("produk oke, cuma sedikit patah tapi masih bisa di gunakan", "neutral", "neutral", "negative", [0.312, 0.548, 0.132, 0.008]),
        ("Agak tipiss, belum di coba untuk berkebun semoga tidak mudah bocor", "neutral", "neutral", "positive", [0.246, 0.592, 0.151, 0.011]),
        ("Ok barang d terima gk tau hasilnya... blm d coba", "neutral", "neutral", "neutral", [0.062, 0.819, 0.105, 0.014]),
        ("Sudah dateng nlm di coba", "neutral", "neutral", "neutral", [0.036, 0.846, 0.088, 0.030]),
        ("Semoga bisa tumbuh dengan baik,sesuai iklan", "neutral", "positive", "positive", [0.052, 0.380, 0.562, 0.006]),
        ("Kecewa, mesen cabe yang dateng jagung", "negative", "negative", "negative", [0.958, 0.024, 0.009, 0.009]),
        ("Paketnya rusak.sangar kecewa.udah tnggu lama.pas sampek udah bocor lagi😡", "negative", "negative", "negative", [0.931, 0.041, 0.014, 0.014]),
        ("Toko tidak amanah barang yg datang tidak sesuai dengan. Cukup sekali aja tau toko ini", "negative", "negative", "positive", [0.892, 0.064, 0.034, 0.010]),
        ("Biji sdkit sekali tdk sesuai d kemasan bijinya cuman 50 kecewa", "negative", "negative", "neutral", [0.906, 0.056, 0.028, 0.010]),
        ("Gk sesuai. Isi dikit bayar mahal lain yg di pesan.. Lain yg datang.... Kecewa", "negative", "negative", "negative", [0.961, 0.021, 0.010, 0.008]),
        ("Udah saya coba tapi ngga numbuh palsu ngga kaya di iklan", "negative", "negative", "neutral", [0.614, 0.312, 0.061, 0.013]),
        ("packing an nya di tingkatkan lagi ya kak patah tutupnya jadi bocor tinggi setengah kecewa banget 😣", "negative", "negative", "negative", [0.914, 0.032, 0.046, 0.008]),
        ("Kenapa y baru d cobak 3 hri daun bunga saya agak kuning.", "negative", "neutral", "positive", [0.390, 0.451, 0.149, 0.010]),
        ("pecah packingan kurang tebal", "negative", "neutral", "neutral", [0.424, 0.488, 0.072, 0.016]),
        ("Udah disemai lambat x pertumbuhannya", "negative", "neutral", "neutral", [0.370, 0.521, 0.095, 0.014]),
        ("lumayan", "others", "others", "others", [0.010, 0.015, 0.010, 0.965]),
        ("Josjis", "others", "others", "neutral", [0.018, 0.044, 0.020, 0.918]),
        ("Performa: top", "others", "others", "others", [0.011, 0.029, 0.012, 0.948]),
        ("Terimakasih", "others", "neutral", "neutral", [0.041, 0.514, 0.063, 0.382]),
        ("mantep", "others", "positive", "positive", [0.026, 0.090, 0.674, 0.210]),
        ("Tidak ada", "others", "others", "others", [0.018, 0.052, 0.041, 0.889]),
    ]
    data = []
    for idx, (txt, t_lbl, b_pred, g_pred, p) in enumerate(rows, start=1):
        true_p = max(p[LABEL2ID[t_lbl]], 1e-6)
        data.append({
            "id": idx,
            "raw_review": txt,
            "norm_review": normalize_indonesian_review(txt),
            "true_label": t_lbl,
            "pred_label": b_pred,
            "gru_pred": g_pred,
            "confidence": round(max(p), 4),
            "unweighted_loss": round(-math.log(true_p), 4),
            "status": "BENAR" if b_pred == t_lbl else "SALAH",
            "prob_negative": p[0],
            "prob_neutral": p[1],
            "prob_positive": p[2],
            "prob_others": p[3],
        })
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# Artifact Auto-Detection & Flexible Parsers
# ---------------------------------------------------------------------------
TRUE_ALIASES = ["true_label", "y_true", "actual", "actual_label", "true_class", "label_aktual", "label_asli", "ground_truth", "true"]
PRED_ALIASES = ["pred_label", "y_pred", "predicted", "predicted_label", "pred_class", "distilbert_pred", "bert_pred", "pred_bert", "label_prediksi", "prediksi", "pred"]
GRU_ALIASES = ["gru_pred", "bigru_pred", "pred_gru", "pred_bigru", "gru_label", "bigru_label", "y_pred_gru"]
TEXT_PRIORITY = ["ulasan", "review", "komentar", "comment", "isi_ulasan", "review_text", "norm_text", "text", "pesan", "feedback", "content"]
LABEL_PRIORITY = ["label", "sentimen", "sentiment", "kelas", "class", "target", "label_sentimen"]


def find_col(cols: List[str], candidates: List[str]) -> Optional[str]:
    lower_map = {c.strip().lower(): c for c in cols}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def decode_uploaded_bytes(raw_bytes: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def detect_csv_delimiter(text: str) -> str:
    lines = [ln for ln in text.splitlines()[:80] if ln.strip()]
    if not lines:
        return ","
    sample = "\n".join(lines)
    candidates = [",", ";", "\t", "|"]
    best_delim = ","
    best_score = (-1.0, -1.0, 0, -999)
    for idx, delim in enumerate(candidates):
        try:
            rows = list(csv.reader(io.StringIO(sample), delimiter=delim))
        except csv.Error:
            continue
        widths = [len(r) for r in rows if r and any(cell.strip() for cell in r)]
        if not widths:
            continue
        header_w = widths[0]
        if header_w < 2:
            continue
        common_w, common_cnt = Counter(widths).most_common(1)[0]
        if common_w < 2:
            continue
        consistency = common_cnt / len(widths)
        exact_header_match = sum(1 for w in widths if w == header_w) / len(widths)
        score = (round(exact_header_match, 3), round(consistency, 3), header_w, -idx)
        if score > best_score:
            best_score = score
            best_delim = delim
    return best_delim


def read_uploaded_table(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    if not raw_bytes:
        raise ValueError("Berkas kosong.")

    if name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(raw_bytes))
    else:
        text = decode_uploaded_bytes(raw_bytes)
        if not text.strip():
            raise ValueError("Isi berkas CSV kosong.")
        delim = detect_csv_delimiter(text)
        df = None
        last_err: Optional[Exception] = None
        try:
            df = pd.read_csv(io.StringIO(text), sep=delim, low_memory=False)
        except Exception as exc:
            last_err = exc
        if df is None or len(df.columns) == 0:
            try:
                df = pd.read_csv(io.StringIO(text), sep=delim, engine="python", on_bad_lines="skip")
            except Exception as exc:
                last_err = exc
        if df is None or len(df.columns) == 0:
            # Final fallback for single-column or irregularly quoted CSVs
            try:
                rows = list(csv.reader(io.StringIO(text), delimiter=delim))
                if rows:
                    header = [str(h).replace("\ufeff", "").strip() for h in rows[0]]
                    body = rows[1:]
                    if len(header) == 1:
                        merged = [[delim.join(r).strip()] for r in body if any(c.strip() for c in r)]
                        df = pd.DataFrame(merged, columns=header)
                    else:
                        target_w = len(header)
                        fixed = [r[:target_w] + [""] * max(0, target_w - len(r)) for r in body if r]
                        df = pd.DataFrame(fixed, columns=header)
            except Exception as exc:
                last_err = exc
        if df is None or len(df.columns) == 0:
            raise ValueError(f"Format CSV tidak dapat dibaca ({last_err}).")

    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    if len(df.columns) > 1:
        non_empty_cols = [c for c in df.columns if not (c.startswith("Unnamed:") and df[c].isna().all())]
        if non_empty_cols:
            df = df[non_empty_cols]
    return df


def detect_artifact(name: str, cols: List[str]) -> str:
    low = name.lower()
    s = {c.strip().lower() for c in cols}
    if low.endswith(".json") or "inference_config" in low:
        return "inference_config"
    if (any(k in s for k in TRUE_ALIASES) and any(k in s for k in PRED_ALIASES)) or ("test_prediction" in low and any(k in s for k in TRUE_ALIASES)):
        return "test_predictions"
    if "model" in s and "accuracy" in s and ("f1-score (macro)" in s or "precision (macro)" in s or "f1_macro" in s):
        return "model_comparison"
    if "kelas" in s and ("bigru f1" in s or "bigru_f1" in s) and ("distilbert f1" in s or "distilbert_f1" in s):
        return "f1_per_class"
    if "agreement_rate" in s and "both_correct" in s:
        return "model_agreement"
    return "raw_dataset"


def detect_best_text_col(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    exact = find_col(cols, TEXT_PRIORITY)
    if exact:
        return exact
    for c in cols:
        cl = c.lower()
        if any(k in cl for k in ["ulasan", "review", "komentar", "text", "isi", "pesan"]):
            return c
    sample = df.head(60)
    best_col, best_len = cols[0], -1.0
    for c in cols:
        vals = sample[c].dropna().astype(str).str.strip()
        vals = vals[vals != ""]
        if len(vals) > 0:
            avg_len = vals.str.len().mean()
            if avg_len > best_len:
                best_len = avg_len
                best_col = c
    return best_col


def parse_predictions_df(df: pd.DataFrame) -> pd.DataFrame:
    cols = list(df.columns)
    t_col = find_col(cols, TRUE_ALIASES)
    p_col = find_col(cols, PRED_ALIASES)
    g_col = find_col(cols, GRU_ALIASES)
    r_col = find_col(cols, ["raw_review", "ulasan", "review", "review_text", "text", "komentar", "norm_review"])
    n_col = find_col(cols, ["norm_review", "norm_text"])
    c_col = find_col(cols, ["confidence", "conf", "score", "prob_max"])
    l_col = find_col(cols, ["unweighted_loss", "loss", "sample_loss"])

    p_neg = find_col(cols, ["prob_negative", "p_neg", "prob_neg", "prob_0"])
    p_neu = find_col(cols, ["prob_neutral", "p_neu", "prob_neu", "prob_1"])
    p_pos = find_col(cols, ["prob_positive", "p_pos", "prob_pos", "prob_2"])
    p_oth = find_col(cols, ["prob_others", "p_oth", "prob_oth", "prob_other", "prob_3"])
    has_probs = all(x is not None for x in [p_neg, p_neu, p_pos, p_oth])

    records = []
    for idx, row in df.iterrows():
        t_lbl = normalize_label(row[t_col]) if t_col else None
        p_lbl = normalize_label(row[p_col]) if p_col else None
        if not t_lbl or not p_lbl:
            continue
        raw_txt = str(row[r_col]).strip() if r_col and pd.notna(row[r_col]) else f"(Ulasan #{idx + 1})"
        norm_txt = str(row[n_col]).strip() if n_col and pd.notna(row[n_col]) else raw_txt
        conf = float(row[c_col]) if c_col and pd.notna(row[c_col]) else 0.5
        loss = float(row[l_col]) if l_col and pd.notna(row[l_col]) else 0.0
        rec = {
            "id": len(records) + 1,
            "raw_review": raw_txt,
            "norm_review": norm_txt,
            "true_label": t_lbl,
            "pred_label": p_lbl,
            "gru_pred": normalize_label(row[g_col]) if g_col and pd.notna(row[g_col]) else None,
            "confidence": conf if math.isfinite(conf) else 0.0,
            "unweighted_loss": loss if math.isfinite(loss) else 0.0,
            "status": "BENAR" if t_lbl == p_lbl else "SALAH",
        }
        if has_probs:
            rec["prob_negative"] = float(row[p_neg])
            rec["prob_neutral"] = float(row[p_neu])
            rec["prob_positive"] = float(row[p_pos])
            rec["prob_others"] = float(row[p_oth])
        records.append(rec)
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "raw_texts" not in st.session_state:
    st.session_state.raw_texts = tuple(SAMPLE_REVIEWS)
    st.session_state.raw_labels = tuple([None] * len(SAMPLE_REVIEWS))
    st.session_state.raw_source = None
if "base_preds" not in st.session_state:
    st.session_state.base_preds = make_sample_predictions()
    st.session_state.pred_source = None
if "comparison_df" not in st.session_state:
    st.session_state.comparison_df = None
    st.session_state.comp_source = None
if "f1_df" not in st.session_state:
    st.session_state.f1_df = None
if "agreement" not in st.session_state:
    st.session_state.agreement = None
if "tau" not in st.session_state:
    st.session_state.tau = 0.50
if "predict_input" not in st.session_state:
    st.session_state.predict_input = QUICK_EXAMPLES["Positif"]


def plot_cm_figure(cm: np.ndarray, title: str, accent: str, theme: dict = THEME) -> go.Figure:
    z_text = []
    for r in range(4):
        r_sum = cm[r].sum()
        row_t = []
        for c in range(4):
            pct = int(round(cm[r, c] / r_sum * 100)) if r_sum > 0 else 0
            row_t.append(f"<b>{cm[r, c]}</b><br><span style='font-size:10px'>{pct}%</span>")
        z_text.append(row_t)

    colorscale = theme["cm_bert_scale"] if accent == "bert" else theme["cm_gru_scale"]
    disp = [LABEL_DISPLAY[l] for l in LABELS]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=disp,
            y=disp,
            text=z_text,
            texttemplate="%{text}",
            textfont=dict(color=theme["cm_text_color"], size=12),
            colorscale=colorscale,
            showscale=False,
            hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, family="Plus Jakarta Sans", color=theme["ink"])),
        xaxis_title="Prediksi",
        yaxis_title="Aktual",
        xaxis=dict(color=theme["ink"], gridcolor=theme["grid"], linecolor=theme["line"]),
        yaxis=dict(autorange="reversed", color=theme["ink"], gridcolor=theme["grid"], linecolor=theme["line"]),
        margin=dict(l=20, r=20, t=44, b=20),
        height=310,
        paper_bgcolor=theme["surface"],
        plot_bgcolor=theme["surface"],
        font=dict(family="DM Sans", color=theme["ink"]),
        hoverlabel=dict(bgcolor=theme["tooltip_bg"], font_color=theme["tooltip_ink"], bordercolor=theme["line_strong"]),
    )
    return fig


def style_plotly(fig: go.Figure, height: int = 290, theme: dict = THEME) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=16, r=16, t=24, b=16),
        paper_bgcolor=theme["surface"],
        plot_bgcolor=theme["surface"],
        font=dict(family="DM Sans", color=theme["ink"]),
        hoverlabel=dict(bgcolor=theme["tooltip_bg"], font_color=theme["tooltip_ink"], bordercolor=theme["line_strong"]),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=theme["ink"]),
        ),
        xaxis=dict(gridcolor=theme["grid"], linecolor=theme["line"], tickfont=dict(color=theme["ink"]), title_font=dict(color=theme["ink"])),
        yaxis=dict(gridcolor=theme["grid"], linecolor=theme["line"], tickfont=dict(color=theme["ink"]), title_font=dict(color=theme["ink"])),
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar Navigation & Theme Switcher
# ---------------------------------------------------------------------------
active_files = sum(
    bool(x) for x in [st.session_state.raw_source, st.session_state.pred_source, st.session_state.comp_source]
)

with st.sidebar:
    st.markdown(
        f"""
        <div class="sidebar-brand">
          <div class="sidebar-brand-icon">🌱</div>
          <div>
            <div style="font-weight:700;font-size:0.95rem;line-height:1.2;color:{THEME['sidebar_ink']};">Sarana <span style="color:{THEME['accent']};">Farm</span></div>
            <div style="font-size:0.68rem;color:{THEME['sidebar_muted']};margin-top:2px;">Sentimen GRU &amp; DistilBERT</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Navigasi",
        ["Ringkasan", "Distribusi Data", "Analisis Error", "Coba Prediksi", "Impor Data"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.selectbox("Tema Tampilan", list(THEMES.keys()), key="theme_name")
    st.caption(f"Aktif: {THEME['mode_label']}")
    st.markdown("---")
    badge_html = f'<span class="sidebar-badge">{active_files}</span>' if active_files > 0 else ""
    status_txt = f"{active_files} berkas aktif" if active_files > 0 else "Data contoh aktif"
    st.markdown(
        f"""
        <div style="font-size:0.78rem;display:flex;justify-content:space-between;align-items:center;color:{THEME['sidebar_ink']};">
          <span style="font-weight:600;">{status_txt}</span>{badge_html}
        </div>
        <div style="font-size:0.7rem;color:{THEME['sidebar_muted']};margin-top:3px;">Tema Farm · GRU &amp; DistilBERT</div>
        """,
        unsafe_allow_html=True,
    )

# Precompute calibrated predictions & dataset summary
calibrated_preds = recalibrate_df(st.session_state.base_preds, st.session_state.tau)
has_gru_preds = "gru_pred" in calibrated_preds.columns and calibrated_preds["gru_pred"].notna().any()
has_probs = all(c in st.session_state.base_preds.columns for c in ["prob_negative", "prob_neutral", "prob_positive", "prob_others"])

cm_bert = build_confusion_matrix(calibrated_preds, "pred_label")
cm_gru = build_confusion_matrix(calibrated_preds, "gru_pred") if has_gru_preds else cm_bert

m_bert = compute_metrics_from_cm(cm_bert, "DistilBERT")
m_gru = compute_metrics_from_cm(cm_gru, "BiGRU")

if st.session_state.comparison_df is not None and len(st.session_state.comparison_df) > 0:
    cdf = st.session_state.comparison_df
    for _, row in cdf.iterrows():
        nm = str(row.get("model", "")).lower()
        if "bert" in nm:
            m_bert = row.to_dict()
        elif "gru" in nm:
            m_gru = row.to_dict()

# ---------------------------------------------------------------------------
# Page 1: Ringkasan
# ---------------------------------------------------------------------------
if page == "Ringkasan":
    st.markdown(
        f"""
        <div class="edu-hero">
          <div class="edu-hero-icon">🌱</div>
          <div>
            <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.15rem;font-weight:700;color:var(--ink);">
              Analisis Sentimen Ulasan Produk Sarana Farm Menggunakan GRU dan DistilBERT
            </div>
            <div style="font-size:0.84rem;color:var(--ink-muted);margin-top:4px;line-height:1.5;">
              Berfokus pada tema <strong style="color:var(--ink);">farm</strong> — mengklasifikasikan ulasan produk sarana pertanian dan peternakan
              (pupuk, benih, pakan, nutrisi, pestisida, dan alat farm) ke dalam 4 kelas sentimen:
              <span style="color:{THEME['label_text']['positive']};font-weight:600;">Positif</span>,
              <span style="color:{THEME['label_text']['neutral']};font-weight:600;">Netral</span>,
              <span style="color:{THEME['label_text']['negative']};font-weight:600;">Negatif</span>, dan
              <span style="color:{THEME['label_text']['others']};font-weight:600;">Others</span>.
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.pred_source and not st.session_state.comp_source:
        st.markdown(
            '<div class="edu-notice edu-notice-lavender">Saat ini metrik &amp; grafik evaluasi menampilkan <strong>data contoh</strong>. Unggah berkas hasil evaluasi CSV/JSON dari Google Colab di menu <strong>Impor Data</strong> untuk melihat hasil asli.</div>',
            unsafe_allow_html=True,
        )

    # Agreement calculation
    if st.session_state.agreement is not None:
        ag = st.session_state.agreement
    else:
        g_col = "gru_pred" if has_gru_preds else "pred_label"
        agree_n = int((calibrated_preds[g_col] == calibrated_preds["pred_label"]).sum())
        g_ok = calibrated_preds[g_col] == calibrated_preds["true_label"]
        b_ok = calibrated_preds["pred_label"] == calibrated_preds["true_label"]
        ag = {
            "agreement_rate": agree_n / max(len(calibrated_preds), 1),
            "both_correct": int((g_ok & b_ok).sum()),
            "only_gru": int((g_ok & ~b_ok).sum()),
            "only_bert": int((~g_ok & b_ok).sum()),
            "both_wrong": int((~g_ok & ~b_ok).sum()),
        }

    k1, k2, k3, k4 = st.columns(4)
    delta_acc = (m_bert["accuracy"] - m_gru["accuracy"]) * 100
    delta_f1 = m_bert["f1_macro"] - m_gru["f1_macro"]
    with k1:
        st.markdown(
            f'<div class="edu-kpi"><div class="edu-kpi-label">Akurasi DistilBERT</div>'
            f'<div class="edu-kpi-value">{m_bert["accuracy"]*100:.1f}%</div>'
            f'<div class="edu-kpi-sub"><span class="edu-pill-lime">{delta_acc:+.1f}% vs BiGRU</span></div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="edu-kpi"><div class="edu-kpi-label">F1 Macro DistilBERT</div>'
            f'<div class="edu-kpi-value">{m_bert["f1_macro"]:.4f}</div>'
            f'<div class="edu-kpi-sub" style="color:{THEME["label_text"]["positive"]};">{delta_f1:+.4f} selisih</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="edu-kpi"><div class="edu-kpi-label">F1 Macro BiGRU</div>'
            f'<div class="edu-kpi-value">{m_gru["f1_macro"]:.4f}</div>'
            f'<div class="edu-kpi-sub" style="color:{THEME["label_text"]["others"]};">Akurasi {m_gru["accuracy"]*100:.1f}%</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f'<div class="edu-kpi"><div class="edu-kpi-label">Kesepakatan Model</div>'
            f'<div class="edu-kpi-value">{ag["agreement_rate"]*100:.1f}%</div>'
            f'<div class="edu-kpi-sub" style="color:{THEME["label_text"]["neutral"]};">{m_bert["test_samples"]} data uji · τ={st.session_state.tau:.2f}</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    c1, c2 = st.columns([7, 5])
    with c1:
        st.markdown("#### Perbandingan Skor Model")
        metric_names = ["Akurasi", "Precision", "Recall", "F1 Macro", "F1 Weighted"]
        gru_vals = [m_gru["accuracy"], m_gru["precision_macro"], m_gru["recall_macro"], m_gru["f1_macro"], m_gru["f1_weighted"]]
        bert_vals = [m_bert["accuracy"], m_bert["precision_macro"], m_bert["recall_macro"], m_bert["f1_macro"], m_bert["f1_weighted"]]
        fig_bar = go.Figure(data=[
            go.Bar(name="BiGRU", x=metric_names, y=gru_vals, marker_color=THEME["bar_primary"]),
            go.Bar(name="DistilBERT", x=metric_names, y=bert_vals, marker_color=THEME["bar_accent"], marker_line_color=THEME["bar_accent_line"], marker_line_width=1),
        ])
        fig_bar.update_layout(barmode="group", yaxis_range=[0, 1])
        st.plotly_chart(style_plotly(fig_bar, 290), use_container_width=True)

    with c2:
        st.markdown("#### Validation Loss per Epoch")
        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(x=SAMPLE_GRU_HIST["epoch"], y=SAMPLE_GRU_HIST["val_loss"], name="BiGRU", line=dict(color=THEME["bar_primary"], width=2.5)))
        fig_loss.add_trace(go.Scatter(x=SAMPLE_BERT_HIST["epoch"], y=SAMPLE_BERT_HIST["val_loss"], name="DistilBERT", line=dict(color=THEME["line_secondary"], width=2.5), marker=dict(color=THEME["bar_accent"], size=8, line=dict(color=THEME["line_marker_border"], width=1.5))))
        fig_loss.update_layout(xaxis_title="Epoch")
        st.plotly_chart(style_plotly(fig_loss, 290), use_container_width=True)

    # Confusion Matrices
    st.write("")
    if st.session_state.raw_source and not st.session_state.pred_source:
        st.markdown(
            f'<div class="edu-notice edu-notice-peach">Confusion Matrix saat ini masih memakai <strong>{len(calibrated_preds)} data contoh</strong>. Dataset mentah hanya memperbarui menu <strong>Distribusi Data</strong>; unggah file prediksi hasil Colab (<code>test_predictions_distilbert.csv</code> atau CSV berkolom <code>true_label</code> &amp; <code>pred_label</code>) untuk memperbarui matriks ini.</div>',
            unsafe_allow_html=True,
        )

    cm_c1, cm_c2 = st.columns(2)
    with cm_c1:
        if st.session_state.pred_source and not has_gru_preds:
            st.markdown("#### Confusion Matrix — BiGRU")
            st.markdown(
                f'<div class="edu-notice edu-notice-peach">Berkas <strong>{st.session_state.pred_source}</strong> tidak memiliki kolom <code>gru_pred</code>, sehingga matriks BiGRU belum dapat ditampilkan terpisah.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.plotly_chart(plot_cm_figure(cm_gru, "Confusion Matrix — BiGRU", "gru"), use_container_width=True)
    with cm_c2:
        src_lbl = f"{st.session_state.pred_source} ({len(calibrated_preds)} sampel)" if st.session_state.pred_source else f"data contoh ({len(calibrated_preds)} sampel)"
        st.plotly_chart(plot_cm_figure(cm_bert, f"Confusion Matrix — DistilBERT · {src_lbl}", "bert"), use_container_width=True)

# ---------------------------------------------------------------------------
# Page 2: Distribusi Data
# ---------------------------------------------------------------------------
elif page == "Distribusi Data":
    summary = process_raw_dataset(st.session_state.raw_texts, st.session_state.raw_labels)
    src_name = st.session_state.raw_source or "cuplikan_Dataset_Sarana_Farm.csv (contoh)"

    c_ctrl1, c_ctrl2, c_ctrl3, c_ctrl4 = st.columns(4)
    with c_ctrl1:
        st.markdown(f'<div class="edu-kpi"><div class="edu-kpi-label">Total Baris Mentah</div><div class="edu-kpi-value">{summary["raw_count"]:,}</div><div class="edu-kpi-sub" style="color:{THEME["label_text"]["neutral"]};">{src_name}</div></div>', unsafe_allow_html=True)
    with c_ctrl2:
        st.markdown(f'<div class="edu-kpi"><div class="edu-kpi-label">Data Bersih (Unik)</div><div class="edu-kpi-value">{summary["after_dedup"]:,}</div><div class="edu-kpi-sub" style="color:{THEME["label_text"]["positive"]};">{summary["duplicates_removed"]:,} duplikat dihapus</div></div>', unsafe_allow_html=True)
    with c_ctrl3:
        st.markdown(f'<div class="edu-kpi"><div class="edu-kpi-label">Konflik Label</div><div class="edu-kpi-value">{summary["conflict_groups"]:,}</div><div class="edu-kpi-sub" style="color:{THEME["label_text"]["others"]};">{summary["filtered_short"]:,} kosong/pendek</div></div>', unsafe_allow_html=True)

    with st.expander("Atur Penyeimbangan Data (Oversampling & Bobot Kelas)", expanded=False):
        o1, o2, o3, o4 = st.columns(4)
        enable_os = o1.checkbox("Aktifkan oversampling", value=True)
        ratio = o2.slider("Target rasio minoritas", 0.2, 1.0, 0.5, 0.05)
        max_orig = o3.slider("Maks. variasi/ulasan", 1, 5, 3, 1)
        w_power = o4.slider("Peredaman bobot", 0.25, 1.0, 0.5, 0.05)

    split = compute_split_and_weights(summary["class_counts"], enable_os, ratio, max_orig, w_power)
    with c_ctrl4:
        st.markdown(f'<div class="edu-kpi"><div class="edu-kpi-label">Train Seimbang</div><div class="edu-kpi-value">{split["train_bal_total"]:,}</div><div class="edu-kpi-sub" style="color:var(--ink);">+{split["synth_total"]:,} sintetis</div></div>', unsafe_allow_html=True)

    st.write("")
    ch1, ch2 = st.columns([5, 7])
    with ch1:
        st.markdown("#### Jumlah Ulasan per Kelas")
        fig_dist = go.Figure(go.Bar(
            x=[LABEL_DISPLAY[l] for l in LABELS],
            y=[summary["class_counts"][l] for l in LABELS],
            marker_color=[THEME["label_colors"][l] for l in LABELS],
        ))
        st.plotly_chart(style_plotly(fig_dist, 280), use_container_width=True)

    with ch2:
        st.markdown(f"#### Pembagian Data 70% / 15% / 15% (Train: {split['train_orig_total']:,} · Val: {split['val_total']:,} · Test: {split['test_total']:,})")
        disp = [LABEL_DISPLAY[l] for l in LABELS]
        fig_sp = go.Figure(data=[
            go.Bar(name="Train Asal", x=disp, y=[split["train_orig"][l] for l in LABELS], marker_color=THEME["bar_primary"]),
            go.Bar(name="Sintetis (+)", x=disp, y=[split["synth"][l] for l in LABELS], marker_color=THEME["bar_accent"], marker_line_color=THEME["bar_accent_line"], marker_line_width=1),
            go.Bar(name="Val", x=disp, y=[split["val"][l] for l in LABELS], marker_color=THEME["label_colors"]["neutral"]),
            go.Bar(name="Test", x=disp, y=[split["test"][l] for l in LABELS], marker_color=THEME["label_colors"]["others"]),
        ])
        fig_sp.update_layout(barmode="group")
        st.plotly_chart(style_plotly(fig_sp, 280), use_container_width=True)

    st.markdown("#### Bobot Kelas untuk Pelatihan")
    w_df = pd.DataFrame([{
        "Kelas": LABEL_DISPLAY[l],
        "Train Asal": split["train_orig"][l],
        "Sintetis": split["synth"][l],
        "Total Train": split["train_bal"][l],
        "Bobot Kelas": split["damped_weights"][l],
    } for l in LABELS])
    st.dataframe(w_df, use_container_width=True, hide_index=True)

    st.markdown("#### Pratinjau Ulasan")
    f1, f2 = st.columns([2, 1])
    search_q = f1.text_input("Cari ulasan", placeholder="Ketik kata kunci...", label_visibility="collapsed")
    lbl_filter = f2.selectbox("Filter kelas", ["Semua"] + [LABEL_DISPLAY[l] for l in LABELS], label_visibility="collapsed")

    preview_df = summary["df"].copy()
    if lbl_filter != "Semua":
        inv = {v: k for k, v in LABEL_DISPLAY.items()}
        preview_df = preview_df[preview_df["label"] == inv[lbl_filter]]
    if search_q.strip():
        q = search_q.strip().lower()
        preview_df = preview_df[preview_df["Ulasan"].str.lower().str.contains(q, na=False) | preview_df["norm_text"].str.lower().str.contains(q, na=False)]

    st.dataframe(preview_df[["id", "Ulasan", "norm_text", "label"]].head(100), use_container_width=True, hide_index=True)
    csv_bytes = preview_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button("Unduh Sampel CSV", data=csv_bytes, file_name="audit_label_sample.csv", mime="text/csv")

# ---------------------------------------------------------------------------
# Page 3: Analisis Error
# ---------------------------------------------------------------------------
elif page == "Analisis Error":
    t_col1, t_col2 = st.columns([6, 6])
    with t_col1:
        new_tau = st.slider("Sensitivitas Kelas Negatif (τ)", 0.25, 0.85, float(st.session_state.tau), 0.025)
        st.session_state.tau = new_tau
        note = "Geser ke kiri agar ulasan negatif lebih cepat terdeteksi." if has_probs else "Berkas prediksi belum menyertakan probabilitas 4 kelas; τ berlaku pada Coba Prediksi."
        st.caption(note)
    calibrated_preds = recalibrate_df(st.session_state.base_preds, st.session_state.tau)
    wrong_cnt = int((calibrated_preds["status"] == "SALAH").sum())
    acc_err = (len(calibrated_preds) - wrong_cnt) / max(len(calibrated_preds), 1)
    avg_loss = float(calibrated_preds["unweighted_loss"].mean()) if len(calibrated_preds) else 0.0

    with t_col2:
        ek1, ek2, ek3 = st.columns(3)
        ek1.markdown(f'<div class="edu-kpi"><div class="edu-kpi-label">Akurasi</div><div class="edu-kpi-value">{acc_err*100:.1f}%</div></div>', unsafe_allow_html=True)
        ek2.markdown(f'<div class="edu-kpi"><div class="edu-kpi-label">Avg Loss</div><div class="edu-kpi-value">{avg_loss:.3f}</div></div>', unsafe_allow_html=True)
        ek3.markdown(f'<div class="edu-kpi"><div class="edu-kpi-label">Salah Tebak</div><div class="edu-kpi-value" style="color:{THEME["label_text"]["negative"]};">{wrong_cnt}</div></div>', unsafe_allow_html=True)

    st.write("")
    ef1, ef2, ef3 = st.columns([2, 1, 1])
    status_f = ef2.selectbox("Status", ["SALAH", "Semua", "BENAR"])
    q_err = ef1.text_input("Cari ulasan error", placeholder="Cari ulasan...", label_visibility="collapsed")
    sort_col = ef3.selectbox("Urutkan", ["confidence", "unweighted_loss", "id"])

    view_df = calibrated_preds.copy()
    if status_f != "Semua":
        view_df = view_df[view_df["status"] == status_f]
    if q_err.strip():
        q = q_err.strip().lower()
        view_df = view_df[view_df["raw_review"].str.lower().str.contains(q, na=False)]
    view_df = view_df.sort_values(sort_col, ascending=(sort_col == "id"))

    st.dataframe(view_df[["id", "raw_review", "true_label", "pred_label", "confidence", "unweighted_loss", "status"]], use_container_width=True, hide_index=True)
    st.download_button("Ekspor Prediksi CSV", data=calibrated_preds.to_csv(index=False).encode("utf-8-sig"), file_name="test_predictions_distilbert.csv", mime="text/csv")

# ---------------------------------------------------------------------------
# Page 4: Coba Prediksi
# ---------------------------------------------------------------------------
elif page == "Coba Prediksi":
    left, right = st.columns([7, 5])
    with left:
        st.markdown("#### Tulis atau Pilih Ulasan")
        user_text = st.text_area("Ulasan", value=st.session_state.predict_input, height=110, label_visibility="collapsed")
        st.session_state.predict_input = user_text

        st.caption("Coba contoh dari 4 kelas:")
        qcols = st.columns(2)
        for i, (lbl_name, sample_txt) in enumerate(QUICK_EXAMPLES.items()):
            with qcols[i % 2]:
                if st.button(f"{lbl_name}: {sample_txt[:34]}...", key=f"quick_{lbl_name}", use_container_width=True):
                    st.session_state.predict_input = sample_txt
                    st.rerun()

        tau_live = st.slider("Batas sensitivitas Negatif (τ)", 0.25, 0.85, float(st.session_state.tau), 0.025, key="tau_live")
        st.session_state.tau = tau_live

    res = predict_live(st.session_state.predict_input, st.session_state.tau)
    pred = res["prediction"]
    with right:
        st.markdown(
            f"""
            <div class="edu-result-box" style="background:{THEME['label_soft_bg'][pred]};">
              <div style="font-size:0.78rem;color:var(--ink-muted);font-weight:500;">Hasil Prediksi</div>
              <div style="display:flex;justify-content:space-between;align-items:baseline;margin-top:4px;">
                <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.9rem;font-weight:700;color:{THEME['label_text'][pred]};">{LABEL_DISPLAY[pred]}</span>
                <span style="font-family:'IBM Plex Mono',monospace;font-size:1.3rem;font-weight:700;color:{THEME['label_text'][pred]};">{res['confidence']*100:.1f}%</span>
              </div>
              <div style="font-size:0.78rem;color:var(--ink-muted);margin-top:6px;">
                Skor: <strong style="color:var(--ink);">{res['rule_score']:.2f}</strong> · Positif: <span style="color:{THEME['label_text']['positive']};font-weight:600;">{res['pos_score']:.1f}</span> · Negatif: <span style="color:{THEME['label_text']['negative']};font-weight:600;">{res['neg_score']:.1f}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if res["triggered"]:
            st.warning(f"Dialihkan ke Negatif karena melewati batas τ = {st.session_state.tau:.2f}.")
        if res["out_of_domain"]:
            st.info("Di luar topik ulasan produk sarana farm (kelas Others).")

        for l in LABELS:
            st.progress(min(1.0, max(0.02, res["probs"][l])), text=f"{LABEL_DISPLAY[l]} — {res['probs'][l]*100:.1f}%")

        st.caption(f"Teks bersih: `{res['cleaned'] or '—'}`")

    st.markdown("#### Kata yang Paling Berpengaruh")
    if res["impacts"]:
        imp_df = pd.DataFrame(res["impacts"])
        fig_imp = go.Figure(go.Bar(
            x=imp_df["impact"],
            y=imp_df["token"],
            orientation="h",
            marker_color=[THEME["bar_pos"] if v >= 0 else THEME["bar_neg"] for v in imp_df["impact"]],
            marker_line_color=[THEME["bar_pos_line"] if v >= 0 else THEME["bar_neg_line"] for v in imp_df["impact"]],
            marker_line_width=1,
        ))
        fig_imp.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(style_plotly(fig_imp, 260), use_container_width=True)
    else:
        st.info("Ketik minimal dua kata untuk melihat pengaruh tiap kata.")

# ---------------------------------------------------------------------------
# Page 5: Impor Data
# ---------------------------------------------------------------------------
elif page == "Impor Data":
    st.markdown("#### Unggah Dataset CSV, Excel, atau JSON dari Google Colab")
    st.caption("Bisa mengunggah satu atau beberapa file sekaligus (seperti Part-1 & Part-2) maupun hasil evaluasi model.")
    append_mode = st.checkbox("Tambahkan ke dataset saat ini (jangan timpa)", value=False)
    uploads = st.file_uploader("Pilih berkas", type=["csv", "xlsx", "xls", "json"], accept_multiple_files=True, label_visibility="collapsed")

    if "last_upload_sig" not in st.session_state:
        st.session_state.last_upload_sig = None
    if "last_import_messages" not in st.session_state:
        st.session_state.last_import_messages = []
    if "last_import_errors" not in st.session_state:
        st.session_state.last_import_errors = []

    if not uploads:
        st.session_state.last_upload_sig = None
    else:
        upload_sig = (append_mode, tuple((f.name, getattr(f, "size", 0)) for f in uploads))
        if upload_sig != st.session_state.last_upload_sig:
            raw_texts_acc, raw_labels_acc, raw_names = [], [], []
            messages, errors = [], []
            prog = st.progress(0, text="Memproses berkas...")
            for i, f in enumerate(uploads):
                try:
                    if f.name.lower().endswith(".json"):
                        raw_b = f.getvalue() if hasattr(f, "getvalue") else f.read()
                        cfg = json.loads(decode_uploaded_bytes(raw_b))
                        if "neg_threshold" in cfg:
                            st.session_state.tau = float(cfg["neg_threshold"])
                        messages.append(f"Konfigurasi dimuat dari {f.name} (τ = {st.session_state.tau:.2f}).")
                    else:
                        df = read_uploaded_table(f)
                        kind = detect_artifact(f.name, list(df.columns))
                        if kind == "test_predictions":
                            parsed = parse_predictions_df(df)
                            if len(parsed) > 0:
                                st.session_state.base_preds = parsed
                                st.session_state.pred_source = f.name
                                has_g = "gru_pred" in parsed.columns and parsed["gru_pred"].notna().any()
                                messages.append(f"{len(parsed):,} prediksi uji dimuat dari {f.name} (DistilBERT diperbarui{'; & BiGRU' if has_g else '; tanpa kolom gru_pred'}).")
                            else:
                                errors.append(f"Kolom prediksi di {f.name} tidak valid.")
                        elif kind == "model_comparison":
                            rows = []
                            for _, r in df.iterrows():
                                mname = str(r.get("Model", r.get("model", "")))
                                if mname and not mname.lower().startswith("selisih"):
                                    rows.append({
                                        "model": mname,
                                        "test_samples": int(r.get("Test Samples", r.get("test_samples", 0))),
                                        "accuracy": float(r.get("Accuracy", r.get("accuracy", 0))),
                                        "precision_macro": float(r.get("Precision (Macro)", r.get("precision_macro", 0))),
                                        "recall_macro": float(r.get("Recall (Macro)", r.get("recall_macro", 0))),
                                        "f1_macro": float(r.get("F1-Score (Macro)", r.get("f1_macro", 0))),
                                        "f1_weighted": float(r.get("F1-Score (Weighted)", r.get("f1_weighted", 0))),
                                    })
                            st.session_state.comparison_df = pd.DataFrame(rows)
                            st.session_state.comp_source = f.name
                            messages.append(f"Metrik komparasi dimuat dari {f.name}.")
                        elif kind == "model_agreement" and len(df) > 0:
                            r0 = df.iloc[0]
                            st.session_state.agreement = {
                                "agreement_rate": float(r0.get("agreement_rate", 0)),
                                "both_correct": int(r0.get("both_correct", 0)),
                                "only_gru": int(r0.get("only_gru", 0)),
                                "only_bert": int(r0.get("only_bert", 0)),
                                "both_wrong": int(r0.get("both_wrong", 0)),
                            }
                            messages.append(f"Kesepakatan model dimuat dari {f.name}.")
                        else:
                            text_col = detect_best_text_col(df)
                            lbl_col = find_col(list(df.columns), LABEL_PRIORITY)
                            raw_texts_acc.extend(df[text_col].fillna("").astype(str).tolist())
                            if lbl_col:
                                raw_labels_acc.extend([normalize_label(v) for v in df[lbl_col].tolist()])
                            else:
                                raw_labels_acc.extend([None] * len(df))
                            raw_names.append(f.name)
                except Exception as exc:
                    errors.append(f"Gagal membaca {f.name}: {exc}")
                prog.progress(int((i + 1) / len(uploads) * 100), text=f"Memproses {f.name} ({int((i+1)/len(uploads)*100)}%)")

            if raw_texts_acc:
                if append_mode and st.session_state.raw_source:
                    st.session_state.raw_texts = st.session_state.raw_texts + tuple(raw_texts_acc)
                    st.session_state.raw_labels = st.session_state.raw_labels + tuple(raw_labels_acc)
                    st.session_state.raw_source = f"{st.session_state.raw_source} + {', '.join(raw_names)}"
                else:
                    st.session_state.raw_texts = tuple(raw_texts_acc)
                    st.session_state.raw_labels = tuple(raw_labels_acc)
                    st.session_state.raw_source = raw_names[0] if len(raw_names) == 1 else f"{len(raw_names)} berkas"
                messages.append(f"{len(raw_texts_acc):,} baris ulasan dimuat ke Distribusi Data.")

            st.session_state.last_import_messages = messages
            st.session_state.last_import_errors = errors
            st.session_state.last_upload_sig = upload_sig

        for m in st.session_state.last_import_messages:
            st.markdown(f'<div class="edu-notice edu-notice-mint">{m}</div>', unsafe_allow_html=True)
        for e in st.session_state.last_import_errors:
            st.markdown(f'<div class="edu-notice edu-notice-coral">{e}</div>', unsafe_allow_html=True)

    if st.button("Reset ke Data Contoh"):
        st.session_state.raw_texts = tuple(SAMPLE_REVIEWS)
        st.session_state.raw_labels = tuple([None] * len(SAMPLE_REVIEWS))
        st.session_state.raw_source = None
        st.session_state.base_preds = make_sample_predictions()
        st.session_state.pred_source = None
        st.session_state.comparison_df = None
        st.session_state.comp_source = None
        st.session_state.agreement = None
        st.session_state.tau = 0.50
        st.session_state.last_upload_sig = None
        st.session_state.last_import_messages = []
        st.session_state.last_import_errors = []
        st.rerun()

    st.write("")
    st.markdown("#### Ringkasan Pengaturan Model")
    hp_cols = st.columns(3)
    hps = [
        ("Pembagian Data", "Split Ratio", "70% Train · 15% Val · 15% Test"),
        ("Oversampling", "Target Minoritas", "Rasio 0.50 · maks. 3x variasi aman"),
        ("Bobot Kelas", "Peredaman", "Power 0.50 · clip maks. 4.0"),
        ("Loss Function", "Focal Loss", "gamma = 1.5"),
        ("BiGRU", "Model 1", "2-layer BiGRU · 6 epoch · lr 1e-3"),
        ("DistilBERT", "Model 2", "multilingual-cased · 3 epoch · lr 2e-5"),
    ]
    for i, (grp, param, val) in enumerate(hps):
        with hp_cols[i % 3]:
            st.markdown(
                f'<div class="edu-card"><div style="font-size:0.72rem;color:var(--ink-subtle);">{grp}</div>'
                f'<div style="font-weight:700;font-size:0.86rem;color:var(--ink);margin-top:2px;">{param}</div>'
                f'<div style="font-size:0.78rem;color:var(--ink-muted);margin-top:2px;">{val}</div></div>',
                unsafe_allow_html=True,
            )
