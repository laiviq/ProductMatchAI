from pathlib import Path
import streamlit as st


def apply_style():
    css = Path(__file__).with_name('theme.css').read_text(encoding='utf-8')
    st.markdown('<style>' + css + '</style>', unsafe_allow_html=True)


def hero(title: str, subtitle: str = ''):
    st.title(title)
