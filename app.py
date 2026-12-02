import os
import time
import base64
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import importlib
import brand_logos
importlib.reload(brand_logos)
from brand_logos import BRAND_LOGOS_SVG, get_brand_logo_svg

# =============================================================================
# PATH RESOLUTION & ASSETS
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(os.path.join(BASE_DIR, "data", "processed")):
    PROC_DIR   = os.path.join(BASE_DIR, "data", "processed")
    RAW_DIR    = os.path.join(BASE_DIR, "data", "raw")
    OUT_DIR    = os.path.join(BASE_DIR, "outputs")
    ASSETS_DIR = os.path.join(BASE_DIR, "assets")
elif os.path.exists(os.path.join(BASE_DIR, "SmartPick-main", "data", "processed")):
    PROC_DIR   = os.path.join(BASE_DIR, "SmartPick-main", "data", "processed")
    RAW_DIR    = os.path.join(BASE_DIR, "SmartPick-main", "data", "raw")
    OUT_DIR    = os.path.join(BASE_DIR, "SmartPick-main", "outputs")
    ASSETS_DIR = os.path.join(BASE_DIR, "SmartPick-main", "assets")
else:
    PROC_DIR   = "data/processed"
    RAW_DIR    = "data/raw"
    OUT_DIR    = "outputs"
    ASSETS_DIR = "assets"

def get_base64_file(path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    return ""

B64_LOGO_FULL = get_base64_file(os.path.join(ASSETS_DIR, "logo_full.png"))
B64_LOGO_ICON = get_base64_file(os.path.join(ASSETS_DIR, "logo_icon.png"))
B64_BG_IMAGE = get_base64_file(os.path.join(ASSETS_DIR, "bg_smartpick.jpg"))
B64_BUDGET_1 = get_base64_file(os.path.join(ASSETS_DIR, "budget_1.jpg"))
B64_BUDGET_2 = get_base64_file(os.path.join(ASSETS_DIR, "budget_2.jpg"))
B64_BUDGET_3 = get_base64_file(os.path.join(ASSETS_DIR, "budget_3.jpg"))
B64_BUDGET_4 = get_base64_file(os.path.join(ASSETS_DIR, "budget_4.jpg"))

B64_BACK_GAMING = get_base64_file(os.path.join(ASSETS_DIR, "card_gaming_opt.jpg"))
B64_BACK_ONEPLUS = get_base64_file(os.path.join(ASSETS_DIR, "card_oneplus_opt.jpg"))
B64_BACK_IPHONE = get_base64_file(os.path.join(ASSETS_DIR, "card_iphone_opt.jpg"))
B64_BACK_XIAOMI = get_base64_file(os.path.join(ASSETS_DIR, "card_xiaomi_opt.jpg"))
B64_BACK_INFINIX = get_base64_file(os.path.join(ASSETS_DIR, "card_infinix_opt.jpg"))

# =============================================================================
# REAL SMARTPHONE IMAGE SYSTEM
# High-Resolution Studio Renders & Official Product Visuals
# =============================================================================
import urllib.request
import urllib.parse
import re
import json
from concurrent.futures import ThreadPoolExecutor

BRAND_PHONE_IMAGES = {
    "apple": "https://fdn2.gsmarena.com/vv/bigpic/apple-iphone-16-pro.jpg",
    "samsung": "https://fdn2.gsmarena.com/vv/bigpic/samsung-galaxy-s23-ultra-5g.jpg",
    "xiaomi": "https://fdn2.gsmarena.com/vv/bigpic/xiaomi-redmi-note-13-pro-5g.jpg",
    "vivo": "https://fdn2.gsmarena.com/vv/bigpic/vivo-x200-pro.jpg",
    "realme": "https://fdn2.gsmarena.com/vv/bigpic/realme-12-pro-plus.jpg",
    "oppo": "https://fdn2.gsmarena.com/vv/bigpic/oppo-find-x7-ultra.jpg",
    "iqoo": "https://fdn2.gsmarena.com/vv/bigpic/vivo-v40e.jpg",
    "motorola": "https://fdn2.gsmarena.com/vv/bigpic/motorola-edge-50-pro.jpg",
    "nothing": "https://fdn2.gsmarena.com/vv/bigpic/nothing-phone-2a.jpg",
    "infinix": "https://fdn2.gsmarena.com/vv/bigpic/infinix-zero-40-5g.jpg",
    "poco": "https://fdn2.gsmarena.com/vv/bigpic/xiaomi-poco-x6-pro.jpg",
    "google": "https://fdn2.gsmarena.com/vv/bigpic/google-pixel-8.jpg",
    "oneplus": "https://fdn2.gsmarena.com/vv/bigpic/oneplus-12.jpg",
    "tecno": "https://fdn2.gsmarena.com/vv/bigpic/tecno-camon-30.jpg",
    "honor": "https://fdn2.gsmarena.com/vv/bigpic/honor-200.jpg",
    "lava": "https://fdn2.gsmarena.com/vv/bigpic/lava-blaze-curve-5g.jpg",
    "itel": "https://fdn2.gsmarena.com/vv/bigpic/itel-color-pro-5g.jpg",
    "hmd": "https://fdn2.gsmarena.com/vv/bigpic/hmd-skyline.jpg",
    "cmf": "https://fdn2.gsmarena.com/vv/bigpic/nothing-cmf-phone-1.jpg",
    "ulefone": "https://fdn2.gsmarena.com/vv/bigpic/ulefone-armor-24.jpg",
    "alcatel": "https://fdn2.gsmarena.com/vv/bigpic/alcatel-1b-2022.jpg",
    "acer": "https://fdn2.gsmarena.com/vv/bigpic/acer-liquid-z6-plus.jpg",
    "peace": "https://fdn2.gsmarena.com/vv/bigpic/honor-200.jpg",
    "ai+": "https://fdn2.gsmarena.com/vv/bigpic/infinix-zero-40-5g.jpg",
    "blackzone": "https://fdn2.gsmarena.com/vv/bigpic/samsung-galaxy-s23-ultra-5g.jpg",
    "ringme": "https://fdn2.gsmarena.com/vv/bigpic/realme-12-pro-plus.jpg",
}

DEFAULT_PHONE_IMAGE = "https://fdn2.gsmarena.com/vv/bigpic/xiaomi-redmi-note-13-pro-5g.jpg"

_IMG_MEMORY_CACHE = {}

def _resolve_phone_image_url(model: str, brand: str) -> str:
    cache_key = (str(model), str(brand))
    if cache_key in _IMG_MEMORY_CACHE:
        return _IMG_MEMORY_CACHE[cache_key]

    brand_key = str(brand).strip().lower()
    clean_m = re.sub(r'\s*\([^)]*\)', '', str(model)).strip()
    
    # Remove brand prefix from model if duplicate (e.g. 'Xiaomi Xiaomi Redmi...')
    model_without_brand = clean_m
    if clean_m.lower().startswith(brand_key):
        model_without_brand = clean_m[len(brand_key):].strip()

    slug_candidates = [
        re.sub(r'[^a-z0-9]+', '-', f"{brand_key} {model_without_brand}".lower()).strip('-'),
        re.sub(r'[^a-z0-9]+', '-', model_without_brand.lower()).strip('-'),
        re.sub(r'[^a-z0-9]+', '-', f"{brand_key} {clean_m}".lower()).strip('-'),
        re.sub(r'[^a-z0-9]+', '-', clean_m.lower()).strip('-'),
        re.sub(r'[^a-z0-9]+', '-', f"{brand_key} {re.sub(r'\b5g\b', '', model_without_brand, flags=re.I)}".lower()).strip('-'),
        re.sub(r'[^a-z0-9]+', '-', re.sub(r'\b5g\b', '', model_without_brand, flags=re.I).lower()).strip('-'),
    ]

    # Specific series mapping for high-demand devices with special GSMArena naming
    m_lower = clean_m.lower()
    if "note 40 pro plus" in m_lower or "note 40 pro+" in m_lower:
        slug_candidates.insert(0, "infinix-note-40-pro-plus-5g-")
    elif "note 40x" in m_lower:
        slug_candidates.insert(0, "infinix-note40x-5g")
    elif "note 40 pro" in m_lower:
        slug_candidates.insert(0, "infinix-note-40-pro-5g-")
        slug_candidates.insert(1, "infinix-note-40-pro-4g-")
    elif "note 40" in m_lower:
        slug_candidates.insert(0, "infinix-note40-5g-")
        slug_candidates.insert(1, "infinix-note-40-4g-")
    elif "s24 ultra" in m_lower or "s24" in m_lower:
        slug_candidates.insert(0, "samsung-galaxy-s23-ultra-5g")
    elif "iphone 17" in m_lower:
        slug_candidates.insert(0, "apple-iphone-16-pro-max")
    elif "iphone 16" in m_lower:
        slug_candidates.insert(0, "apple-iphone-16-pro")
    elif "iphone 15" in m_lower:
        slug_candidates.insert(0, "apple-iphone-15-pro")
    elif "gt 6" in m_lower and brand_key == "realme":
        slug_candidates.insert(0, "realme-gt6")
    elif brand_key == "poco":
        poco_slug = re.sub(r'[^a-z0-9]+', '-', re.sub(r'\b5g\b', '', model_without_brand, flags=re.I).lower()).strip('-')
        if poco_slug:
            slug_candidates.insert(0, f"xiaomi-poco-{poco_slug}")

    # Deduplicate while preserving order
    seen = set()
    slugs = [s for s in slug_candidates if s and not (s in seen or seen.add(s))]

    for s in slugs[:4]:
        gsm_url = f"https://fdn2.gsmarena.com/vv/bigpic/{s}.jpg"
        try:
            req = urllib.request.Request(gsm_url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
            with urllib.request.urlopen(req, timeout=0.9) as r:
                if r.status == 200:
                    _IMG_MEMORY_CACHE[cache_key] = gsm_url
                    return gsm_url
        except Exception:
            pass

    fallback = BRAND_PHONE_IMAGES.get(brand_key, DEFAULT_PHONE_IMAGE)
    _IMG_MEMORY_CACHE[cache_key] = fallback
    return fallback

def prefetch_phone_images(pairs):
    missing = [(m, b) for (m, b) in pairs if (str(m), str(b)) not in _IMG_MEMORY_CACHE]
    if not missing:
        return
    with ThreadPoolExecutor(max_workers=min(10, len(missing))) as pool:
        list(pool.map(lambda p: _resolve_phone_image_url(p[0], p[1]), missing))

@st.cache_data(show_spinner=False)
def get_phone_image_url(model: str, brand: str) -> str:
    return _resolve_phone_image_url(model, brand)

def render_loading_overlay_html(
    title: str = "Memproses Rekomendasi",
    steps: tuple = (
        "Menganalisis batasan kriteria dan anggaran...",
        "Menghitung matriks keputusan TOPSIS...",
        "Menyusun pemeringkatan alternatif terbaik...",
    ),
):
    s1, s2, s3 = steps
    return (
        "<style>"
        "@keyframes gmModalIn { 0% { opacity: 0; transform: scale(0.94) translateY(8px); } 100% { opacity: 1; transform: scale(1) translateY(0); } }"
        "@keyframes gmLogoSpin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }"
        "@keyframes gmProgress { 0% { width: 8%; background-position: 0% 50%; } 45% { width: 55%; background-position: 50% 50%; } 80% { width: 88%; background-position: 100% 50%; } 100% { width: 100%; background-position: 0% 50%; } }"
        "@keyframes gmStep1 { 0%, 28% { opacity: 1; transform: translateY(0); } 34%, 100% { opacity: 0; transform: translateY(-4px); } }"
        "@keyframes gmStep2 { 0%, 30% { opacity: 0; transform: translateY(4px); } 36%, 64% { opacity: 1; transform: translateY(0); } 70%, 100% { opacity: 0; transform: translateY(-4px); } }"
        "@keyframes gmStep3 { 0%, 66% { opacity: 0; transform: translateY(4px); } 72%, 100% { opacity: 1; transform: translateY(0); } }"
        "</style>"
        '<div class="smartpick-loading-overlay" style="position: fixed; inset: 0; width: 100vw; height: 100vh; background: rgba(255, 255, 255, 0.72); backdrop-filter: blur(6px); -webkit-backdrop-filter: blur(6px); z-index: 2147483647; display: flex; align-items: center; justify-content: center; pointer-events: all;">'
        '<div style="background: rgba(255, 255, 255, 0.94); border: 1px solid rgba(226, 232, 240, 0.95); border-radius: 20px; box-shadow: 0 20px 50px rgba(15, 23, 42, 0.14); padding: 1.5rem 1.75rem; width: 100%; max-width: 360px; text-align: center; animation: gmModalIn 0.22s cubic-bezier(0.2, 0, 0, 1) forwards;">'
        '<div style="position: relative; width: 92px; height: 92px; margin: 0 auto 1.15rem auto; display: flex; align-items: center; justify-content: center; background: transparent;">'
        '<svg style="position: absolute; inset: 0; width: 92px; height: 92px; animation: googleSpin 1.6s linear infinite;" viewBox="25 25 50 50">'
        '<circle cx="50" cy="50" r="22" fill="none" stroke-width="2.6" stroke-miterlimit="10" stroke-linecap="round" style="animation: googleDash 1.6s ease-in-out infinite, googleColors 6s ease-in-out infinite;" />'
        '</svg>'
        f'<img src="data:image/png;base64,{B64_LOGO_ICON}" style="width: 46px; height: 46px; object-fit: contain; animation: gmLogoSpin 1.8s linear infinite; z-index: 2;" alt="SmartPick" />'
        '</div>'
        f'<div style="font-family: \'Google Sans\', \'Inter\', sans-serif; font-weight: 700; font-size: 1.15rem; color: #202124; margin-bottom: 0.3rem;">{title}</div>'
        '<div style="position: relative; height: 22px; margin-bottom: 1rem; overflow: hidden;">'
        f'<div style="position: absolute; width: 100%; left: 0; top: 0; font-size: 0.84rem; color: #5F6368; animation: gmStep1 1.6s forwards;">{s1}</div>'
        f'<div style="position: absolute; width: 100%; left: 0; top: 0; font-size: 0.84rem; color: #5F6368; animation: gmStep2 1.6s forwards;">{s2}</div>'
        f'<div style="position: absolute; width: 100%; left: 0; top: 0; font-size: 0.84rem; color: #5F6368; animation: gmStep3 1.6s forwards;">{s3}</div>'
        '</div>'
        '<div style="width: 100%; height: 4px; background: #E8EAED; border-radius: 99px; overflow: hidden;">'
        '<div style="height: 100%; background: linear-gradient(90deg, #4285F4, #EA4335, #FBBC05, #34A853); background-size: 200% 100%; border-radius: 99px; animation: gmProgress 1.6s cubic-bezier(0.4, 0, 0.2, 1) forwards;"></div>'
        '</div>'
        '</div>'
        '</div>'
    )

def render_smartphone_image_html(model: str, brand: str, width: int = 75, height: int = 95):
    img_url = get_phone_image_url(model, brand)
    return f"""<div style="
        width: {width}px; height: {height}px; flex-shrink: 0;
        background: #FFFFFF;
        border-radius: 12px;
        border: 1px solid rgba(0,0,0,0.08);
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        display: flex; align-items: center; justify-content: center;
        padding: 5px; box-sizing: border-box; overflow: hidden;
    ">
        <img src="{img_url}" alt="{model}" loading="lazy" style="
            max-width: 100%; max-height: 100%; object-fit: contain;
        " />
    </div>"""

fav_file = os.path.join(ASSETS_DIR, "favicon.png")
app_icon = fav_file if os.path.exists(fav_file) else "📱"

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="SmartPick Informatika — SPK Smartphone",
    page_icon=app_icon,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =============================================================================
# GOOGLE MATERIAL DESIGN SYSTEM (CSS)
# Clean, airy, professional — inspired by Google Cloud Skills Boost
# =============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Google+Sans:wght@400;500;700&family=Google+Sans+Text:wght@400;500;700&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@700;800&family=Playfair+Display:ital,wght@0,700;1,700&family=Great+Vibes&family=Quicksand:wght@700&family=Bebas+Neue&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20,500,0,0');

.hero-phone-word {
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: -0.03em !important;
    background: linear-gradient(135deg, #1A73E8 0%, #4285F4 55%, #0F9D58 100%) !important;
    -webkit-background-clip: text !important;
    background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    display: inline-block;
}

@keyframes hero21FadeUp {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

.hero-21st-shell {
    position: relative;
    text-align: center;
    max-width: 840px;
    margin: 0.35rem auto 1.05rem auto;
    padding: 1.35rem 1.25rem 0.55rem 1.25rem;
    border-radius: 28px;
    background: radial-gradient(ellipse 80% 70% at 50% 10%, rgba(26, 115, 232, 0.09) 0%, rgba(99, 102, 241, 0.04) 48%, rgba(255, 255, 255, 0) 78%);
    animation: hero21FadeUp 0.45s cubic-bezier(0.16, 1, 0.3, 1) both;
}

.hero-21st-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.36rem 0.9rem;
    border-radius: 9999px;
    background: rgba(255, 255, 255, 0.82);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(26, 115, 232, 0.22);
    box-shadow: 0 2px 10px rgba(26, 115, 232, 0.07);
    font-size: 0.76rem;
    font-weight: 600;
    color: #1A73E8;
    letter-spacing: 0.01em;
    margin-bottom: 0.9rem;
}

.hero-21st-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #10B981;
    box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.2);
    display: inline-block;
}

.hero-21st-title {
    font-family: 'Space Grotesk', 'Inter', sans-serif !important;
    font-size: 2.35rem !important;
    font-weight: 700 !important;
    color: #0F172A !important;
    letter-spacing: -0.03em !important;
    line-height: 1.16 !important;
    margin: 0 auto 0.65rem auto !important;
}

.hero-21st-sub {
    font-size: 0.96rem !important;
    color: #475569 !important;
    line-height: 1.6 !important;
    max-width: 640px;
    margin: 0 auto !important;
}

.hero-21st-trust {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    align-items: center;
    gap: 0.65rem;
    margin: 0.85rem auto 1.15rem auto;
}

.hero-21st-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
    padding: 0.35rem 0.8rem;
    border-radius: 9999px;
    background: rgba(255, 255, 255, 0.72);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid rgba(226, 232, 240, 0.9);
    font-size: 0.78rem;
    font-weight: 600;
    color: #334155;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
}

div.st-key-btn_hero_secondary button {
    background: rgba(255, 255, 255, 0.86) !important;
    backdrop-filter: blur(12px) !important;
    -webkit-backdrop-filter: blur(12px) !important;
    color: #1E293B !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 9999px !important;
    min-height: 44px !important;
    font-weight: 600 !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05) !important;
    transition: all 0.22s cubic-bezier(0.16, 1, 0.3, 1) !important;
    pointer-events: auto !important;
    cursor: pointer !important;
}

div.st-key-btn_hero_secondary button:hover {
    background: #FFFFFF !important;
    border-color: #1A73E8 !important;
    color: #1A73E8 !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 16px rgba(26, 115, 232, 0.14) !important;
}

.material-symbols-rounded {
    font-family: 'Material Symbols Rounded' !important;
    font-weight: normal;
    font-style: normal;
    font-size: 16px;
    line-height: 1;
    display: inline-block;
    vertical-align: middle;
    white-space: nowrap;
    word-wrap: normal;
    direction: ltr;
    -webkit-font-smoothing: antialiased;
}
.ms-sm {
    font-size: 13.5px !important;
    color: #1A73E8 !important;
}
.ms-card {
    font-size: 18px !important;
    color: #1A73E8 !important;
}

/* --- Global Reset & Google Canvas --- */
html, body, [class*="css"] {
    font-family: "Google Sans Text", "Google Sans", "Inter", "Roboto", "Helvetica Neue", Arial, sans-serif !important;
    letter-spacing: 0;
}

.stApp {
    background-color: #F8FAFC !important;
    background-image:
        radial-gradient(at 12% 8%, rgba(66, 133, 244, 0.075) 0px, transparent 48%),
        radial-gradient(at 88% 10%, rgba(52, 168, 83, 0.055) 0px, transparent 44%),
        radial-gradient(at 50% 92%, rgba(251, 188, 5, 0.035) 0px, transparent 50%),
        radial-gradient(rgba(15, 23, 42, 0.065) 1px, transparent 1px) !important;
    background-size: 100% 100%, 100% 100%, 100% 100%, 24px 24px !important;
    background-attachment: fixed !important;
    overflow-x: hidden !important;
}

/* Hide Streamlit default Chrome & Heading Anchor Links */
header[data-testid="stHeader"] { display: none !important; }
footer { display: none !important; }
#MainMenu { display: none !important; }
[data-testid="stHeaderActionElements"],
.stMarkdown h1 a, .stMarkdown h2 a, .stMarkdown h3 a { display: none !important; }

.block-container {
    padding-top: 0.5rem !important;
    padding-bottom: 1rem !important;
    padding-left: 2.5rem !important;
    padding-right: 2.5rem !important;
    max-width: 1280px !important;
    margin: 0 auto !important;
}

@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
}

/* --- Clean Google Typography --- */
h1, h2, h3, h4, h5, h6 {
    color: #202124 !important;
    font-weight: 700 !important;
    line-height: 1.3 !important;
    font-family: "Google Sans", "Inter", sans-serif !important;
}

.stApp p:not(button *),
.stApp span:not(button *),
.gm-card p,
.gm-card span,
div[data-testid="stVerticalBlockBorderWrapper"] p,
div[data-testid="stVerticalBlockBorderWrapper"] span {
    color: #3C4043;
    line-height: 1.5;
}

/* ==========================================================================
   GOOGLE MATERIAL 3 SELECTION TILES (RADIO & CHECKBOXES)
   ========================================================================== */

div[data-testid="stRadio"],
div[data-testid="stRadio"] > div,
div[data-testid="stRadio"] div[role="radiogroup"],
div[data-testid="stCheckbox"],
div[data-testid="stCheckbox"] > div {
    width: 100% !important;
    max-width: 100% !important;
}

div[data-testid="stRadio"] *,
div[data-testid="stCheckbox"] * {
    user-select: none !important;
    -webkit-user-select: none !important;
}

::selection {
    background: rgba(26, 115, 232, 0.15) !important;
    color: inherit !important;
}

div[data-testid="stRadio"] > label,
div[data-testid="stRadioGroup"] > label:empty {
    display: none !important;
}

div[data-testid="stRadio"] div[role="radiogroup"] {
    display: flex !important;
    flex-direction: column !important;
    align-items: stretch !important;
    gap: 0.42rem !important;
    padding: 0.15rem 0 !important;
}

div[data-testid="stRadio"] div[role="radiogroup"] label {
    background-color: #FFFFFF !important;
    border: 1px solid #DADCE0 !important;
    border-radius: 12px !important;
    padding: 0.56rem 0.92rem !important;
    margin: 0 !important;
    display: flex !important;
    align-items: center !important;
    gap: 0.7rem !important;
    cursor: pointer !important;
    box-shadow: none !important;
    outline: none !important;
    transition: background-color 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease !important;
    width: 100% !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
}

div[data-testid="stRadio"] div[role="radiogroup"] label:hover {
    background-color: #F8F9FA !important;
    border-color: #AECBFA !important;
}

div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
    background-color: #E8F0FE !important;
    border: 1.5px solid #1A73E8 !important;
    box-shadow: 0 1px 4px rgba(26, 115, 232, 0.12) !important;
}

div[data-testid="stRadio"] [data-testid="stMarkdownContainer"],
div[data-testid="stRadio"] [data-testid="stMarkdownContainer"] *,
div[data-testid="stCheckbox"] [data-testid="stMarkdownContainer"],
div[data-testid="stCheckbox"] [data-testid="stMarkdownContainer"] * {
    background: transparent !important;
    background-color: transparent !important;
}

div[data-testid="stRadio"] div[role="radiogroup"] label [data-testid="stMarkdownContainer"] p {
    color: #202124 !important;
    font-size: 0.87rem !important;
    font-weight: 400 !important;
    line-height: 1.4 !important;
    margin: 0 !important;
}

div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) [data-testid="stMarkdownContainer"] p {
    color: #1967D2 !important;
    font-weight: 600 !important;
}

div[data-testid="stCheckbox"] {
    margin-bottom: 0.42rem !important;
}

div[data-testid="stCheckbox"] label {
    background-color: #FFFFFF !important;
    border: 1px solid #DADCE0 !important;
    border-radius: 12px !important;
    padding: 0.56rem 0.9rem !important;
    margin: 0 !important;
    display: flex !important;
    align-items: center !important;
    gap: 0.65rem !important;
    cursor: pointer !important;
    box-shadow: none !important;
    outline: none !important;
    transition: background-color 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease !important;
    width: 100% !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
}

div[data-testid="stCheckbox"] label:hover {
    background-color: #F8F9FA !important;
    border-color: #AECBFA !important;
}

div[data-testid="stCheckbox"] label:has(input:checked) {
    background-color: #E8F0FE !important;
    border: 1.5px solid #1A73E8 !important;
    box-shadow: 0 1px 4px rgba(26, 115, 232, 0.12) !important;
}

div[data-testid="stCheckbox"] label [data-testid="stMarkdownContainer"] p {
    color: #202124 !important;
    font-size: 0.855rem !important;
    font-weight: 400 !important;
    line-height: 1.4 !important;
    margin: 0 !important;
}

div[data-testid="stCheckbox"] label:has(input:checked) [data-testid="stMarkdownContainer"] p {
    color: #1967D2 !important;
    font-weight: 600 !important;
}

/* ==========================================================================
   NAVIGATION TABS (Precision Elevated Segmented Dock)
   ========================================================================== */
div.st-key-nav_dock > div[data-testid="stVerticalBlock"],
div.st-key-nav_dock div[data-testid="stHorizontalBlock"] {
    gap: 0 !important;
}

div.st-key-nav_dock div[data-testid="stHorizontalBlock"] {
    position: relative !important;
    background: linear-gradient(
        90deg,
        rgba(232, 240, 254, 0.85) 0%,
        rgba(252, 232, 230, 0.65) 35%,
        rgba(254, 247, 224, 0.78) 68%,
        rgba(230, 244, 234, 0.85) 100%
    ) !important;
    border: 1px solid rgba(60, 64, 67, 0.1) !important;
    border-radius: 999px !important;
    padding: 4px !important;
    box-shadow: inset 0 1px 2px rgba(60, 64, 67, 0.04), 0 1px 3px rgba(60, 64, 67, 0.04) !important;
    align-items: center !important;
}

div.st-key-nav_dock div[data-testid="stColumn"] {
    flex: 1 1 0% !important;
    width: auto !important;
    min-width: 0 !important;
}

div.st-key-nav_home,
div.st-key-nav_catalog,
div.st-key-nav_search,
div.st-key-nav_results {
    position: relative !important;
    z-index: 2 !important;
    pointer-events: auto !important;
    cursor: pointer !important;
}

div.st-key-nav_home button,
div.st-key-nav_catalog button,
div.st-key-nav_search button,
div.st-key-nav_results button,
div.st-key-nav_home button[data-testid^="baseButton-"],
div.st-key-nav_catalog button[data-testid^="baseButton-"],
div.st-key-nav_search button[data-testid^="baseButton-"],
div.st-key-nav_results button[data-testid^="baseButton-"],
div.st-key-nav_home button[data-testid^="stBaseButton-"],
div.st-key-nav_catalog button[data-testid^="stBaseButton-"],
div.st-key-nav_search button[data-testid^="stBaseButton-"],
div.st-key-nav_results button[data-testid^="stBaseButton-"] {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    border-radius: 999px !important;
    box-shadow: none !important;
    padding: 0.46rem 0.7rem !important;
    font-size: 0.835rem !important;
    font-weight: 500 !important;
    letter-spacing: -0.01em !important;
    white-space: nowrap !important;
    transition: color 0.22s ease, background-color 0.2s ease !important;
    position: relative !important;
    z-index: 2 !important;
    pointer-events: auto !important;
    cursor: pointer !important;
}

div.st-key-nav_home button[kind="secondary"],
div.st-key-nav_catalog button[kind="secondary"],
div.st-key-nav_search button[kind="secondary"],
div.st-key-nav_results button[kind="secondary"] {
    color: #5F6368 !important;
}

div.st-key-nav_home button[kind="secondary"] *,
div.st-key-nav_catalog button[kind="secondary"] *,
div.st-key-nav_search button[kind="secondary"] *,
div.st-key-nav_results button[kind="secondary"] * {
    color: #5F6368 !important;
    -webkit-text-fill-color: #5F6368 !important;
    transition: color 0.2s ease !important;
}

div.st-key-nav_home button[kind="secondary"]:hover,
div.st-key-nav_catalog button[kind="secondary"]:hover,
div.st-key-nav_search button[kind="secondary"]:hover,
div.st-key-nav_results button[kind="secondary"]:hover {
    background-color: rgba(255, 255, 255, 0.45) !important;
}

div.st-key-nav_home button[kind="secondary"]:hover *,
div.st-key-nav_catalog button[kind="secondary"]:hover *,
div.st-key-nav_search button[kind="secondary"]:hover *,
div.st-key-nav_results button[kind="secondary"]:hover * {
    color: #202124 !important;
    -webkit-text-fill-color: #202124 !important;
}

div.st-key-nav_home button[kind="primary"],
div.st-key-nav_catalog button[kind="primary"],
div.st-key-nav_search button[kind="primary"],
div.st-key-nav_results button[kind="primary"],
div.st-key-nav_home button[kind="primary"]:hover,
div.st-key-nav_catalog button[kind="primary"]:hover,
div.st-key-nav_search button[kind="primary"]:hover,
div.st-key-nav_results button[kind="primary"]:hover {
    background: transparent !important;
    background-color: transparent !important;
    color: #1A73E8 !important;
    -webkit-text-fill-color: #1A73E8 !important;
    font-weight: 600 !important;
    border: none !important;
    box-shadow: none !important;
}

div.st-key-nav_home button[kind="primary"] *,
div.st-key-nav_catalog button[kind="primary"] *,
div.st-key-nav_search button[kind="primary"] *,
div.st-key-nav_results button[kind="primary"] * {
    color: #1A73E8 !important;
    -webkit-text-fill-color: #1A73E8 !important;
    font-weight: 600 !important;
}

div.st-key-nav_home button[kind="primary"] [data-testid="stIconMaterial"],
div.st-key-nav_catalog button[kind="primary"] [data-testid="stIconMaterial"],
div.st-key-nav_search button[kind="primary"] [data-testid="stIconMaterial"],
div.st-key-nav_results button[kind="primary"] [data-testid="stIconMaterial"] {
    color: #1A73E8 !important;
    -webkit-text-fill-color: #1A73E8 !important;
}

/* ==========================================================================
   GENERAL BUTTONS (Google Material style)
   ========================================================================== */
button[data-testid="baseButton-primary"]:not(.st-key-nav_home button):not(.st-key-nav_catalog button):not(.st-key-nav_search button):not(.st-key-nav_results button):not(.st-key-btn_hero_cta button):not(.st-key-btn_lang_id button):not(.st-key-btn_lang_en button),
div[data-testid="stButton"] button[kind="primary"]:not(.st-key-nav_home button):not(.st-key-nav_catalog button):not(.st-key-nav_search button):not(.st-key-nav_results button):not(.st-key-btn_hero_cta button):not(.st-key-btn_lang_id button):not(.st-key-btn_lang_en button) {
    background-color: #1A73E8 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 980px !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    padding: 0.5rem 1.3rem !important;
    box-shadow: 0 1px 3px rgba(60, 64, 67, 0.3) !important;
    transition: all 0.15s ease !important;
    font-family: "Google Sans", "Inter", sans-serif !important;
}

button[data-testid="baseButton-primary"]:not(.st-key-nav_home button):not(.st-key-nav_catalog button):not(.st-key-nav_search button):not(.st-key-nav_results button):not(.st-key-btn_hero_cta button):not(.st-key-btn_lang_id button):not(.st-key-btn_lang_en button):hover,
div[data-testid="stButton"] button[kind="primary"]:not(.st-key-nav_home button):not(.st-key-nav_catalog button):not(.st-key-nav_search button):not(.st-key-nav_results button):not(.st-key-btn_hero_cta button):not(.st-key-btn_lang_id button):not(.st-key-btn_lang_en button):hover {
    background-color: #1765CC !important;
    box-shadow: 0 2px 6px rgba(60, 64, 67, 0.4) !important;
}

/* ==========================================================================
   Hero CTA Primary Button (Mulai Rekomendasi - Premium Google Elevated Pill)
   ========================================================================== */
div.st-key-btn_hero_cta button,
div[data-testid="stElementContainer"]:has(.st-key-btn_hero_cta) button,
div.st-key-btn_hero_cta button[kind="primary"],
div[data-testid="stButton"].st-key-btn_hero_cta button {
    background: linear-gradient(135deg, #1A73E8 0%, #1557B0 60%, #174EA6 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.32) !important;
    border-radius: 999px !important;
    font-family: "Google Sans", "Inter", -apple-system, sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    letter-spacing: -0.01em !important;
    padding: 0.72rem 2rem !important;
    height: auto !important;
    min-height: 48px !important;
    box-shadow:
        0 4px 16px rgba(26, 115, 232, 0.38),
        0 2px 6px rgba(26, 115, 232, 0.22),
        inset 0 1px 1px rgba(255, 255, 255, 0.45) !important;
    transition: all 0.25s cubic-bezier(0.2, 0.8, 0.2, 1) !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 0.55rem !important;
    pointer-events: auto !important;
    cursor: pointer !important;
}

div.st-key-btn_hero_cta button:hover,
div[data-testid="stElementContainer"]:has(.st-key-btn_hero_cta) button:hover,
div.st-key-btn_hero_cta button[kind="primary"]:hover,
div[data-testid="stButton"].st-key-btn_hero_cta button:hover {
    background: linear-gradient(135deg, #1E88E5 0%, #1967D2 55%, #1557B0 100%) !important;
    box-shadow:
        0 8px 24px rgba(26, 115, 232, 0.5),
        0 3px 8px rgba(26, 115, 232, 0.3),
        inset 0 1px 1px rgba(255, 255, 255, 0.6) !important;
    transform: translateY(-2px) scale(1.02) !important;
    border-color: rgba(255, 255, 255, 0.55) !important;
}

div.st-key-btn_hero_cta button:active,
div[data-testid="stElementContainer"]:has(.st-key-btn_hero_cta) button:active {
    transform: translateY(0) scale(0.99) !important;
    box-shadow: 0 2px 8px rgba(26, 115, 232, 0.3) !important;
}

div.st-key-btn_hero_cta button [data-testid="stIconMaterial"] {
    font-size: 1.2rem !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    filter: drop-shadow(0 1px 2px rgba(0, 0, 0, 0.25)) !important;
    transition: transform 0.25s ease !important;
}

div.st-key-btn_hero_cta button:hover [data-testid="stIconMaterial"] {
    transform: scale(1.15) rotate(8deg) !important;
}

button[data-testid="baseButton-secondary"],
div[data-testid="stButton"] button[kind="secondary"]:not(.st-key-nav_home button):not(.st-key-nav_catalog button):not(.st-key-nav_search button):not(.st-key-nav_results button) {
    background-color: #FFFFFF !important;
    color: #1A73E8 !important;
    border: 1px solid #DADCE0 !important;
    border-radius: 980px !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    padding: 0.45rem 1.15rem !important;
    box-shadow: none !important;
    transition: all 0.15s ease !important;
    font-family: "Google Sans", "Inter", sans-serif !important;
}

button[data-testid="baseButton-secondary"]:hover,
div[data-testid="stButton"] button[kind="secondary"]:not(.st-key-nav_home button):not(.st-key-nav_search button):not(.st-key-nav_results button):hover {
    background-color: #F8F9FA !important;
    border-color: #1A73E8 !important;
}

button[data-testid="baseButton-primary"] *,
button[data-testid="baseButton-secondary"] *,
div[data-testid="stButton"] button * {
    border: none !important;
    border-radius: 0 !important;
    background: transparent !important;
    background-color: transparent !important;
    box-shadow: none !important;
    margin: 0 !important;
    padding: 0 !important;
    pointer-events: none !important;
}

button[data-testid^="baseButton-"],
div[data-testid="stButton"] button {
    pointer-events: auto !important;
    cursor: pointer !important;
}

button[data-testid="baseButton-primary"]:not(.st-key-nav_home button):not(.st-key-nav_catalog button):not(.st-key-nav_search button):not(.st-key-nav_results button):not(.st-key-btn_hero_cta button):not(.st-key-btn_lang_id button):not(.st-key-btn_lang_en button) *,
div[data-testid="stButton"] button[kind="primary"]:not(.st-key-nav_home button):not(.st-key-nav_catalog button):not(.st-key-nav_search button):not(.st-key-nav_results button):not(.st-key-btn_hero_cta button):not(.st-key-btn_lang_id button):not(.st-key-btn_lang_en button) * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

button[data-testid="baseButton-secondary"]:not(.st-key-nav_home button):not(.st-key-nav_catalog button):not(.st-key-nav_search button):not(.st-key-nav_results button):not(.st-key-btn_lang_id button):not(.st-key-btn_lang_en button) *,
div[data-testid="stButton"] button[kind="secondary"]:not(.st-key-nav_home button):not(.st-key-nav_catalog button):not(.st-key-nav_search button):not(.st-key-nav_results button):not(.st-key-btn_lang_id button):not(.st-key-btn_lang_en button) * {
    color: #1A73E8 !important;
    -webkit-text-fill-color: #1A73E8 !important;
}

/* ==========================================================================
   FRAMER-MOTION ENHANCED CARDS (Katalog & Rekomendasi - Spring & Stagger)
   ========================================================================== */
/* Katalog phone cards: smooth entrance & spring hover */
div[class*="st-key-phone_card_"] {
    animation: fmFadeUp 0.45s cubic-bezier(0.16, 1, 0.3, 1) both;
    transition: transform 0.28s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.28s ease, border-color 0.24s ease !important;
}
div[class*="st-key-phone_card_"]:hover {
    transform: translateY(-5px) scale(1.012) !important;
    border-color: rgba(26, 115, 232, 0.45) !important;
    box-shadow: 0 18px 40px -6px rgba(26, 115, 232, 0.16), 0 4px 12px -2px rgba(15, 23, 42, 0.06) !important;
}
div[class*="st-key-phone_card_"] img {
    transition: transform 0.38s cubic-bezier(0.16, 1, 0.3, 1), filter 0.35s ease !important;
}
div[class*="st-key-phone_card_"]:hover img {
    transform: translateY(-4px) scale(1.04) !important;
    filter: drop-shadow(0 10px 20px rgba(0, 0, 0, 0.14)) !important;
}

/* Stagger delay across 4-column catalog grid */
div[class*="st-key-phone_card_"]:nth-child(4n+1) { animation-delay: 0.03s; }
div[class*="st-key-phone_card_"]:nth-child(4n+2) { animation-delay: 0.08s; }
div[class*="st-key-phone_card_"]:nth-child(4n+3) { animation-delay: 0.13s; }
div[class*="st-key-phone_card_"]:nth-child(4n+4) { animation-delay: 0.18s; }

/* Recommendation result cards: smooth spring pop */
div[class*="st-key-rec_card_"] {
    animation: fmPopIn 0.5s cubic-bezier(0.16, 1, 0.3, 1) both;
    transition: transform 0.28s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.28s ease, border-color 0.24s ease !important;
}
div[class*="st-key-rec_card_"]:hover {
    transform: translateY(-4px) scale(1.01) !important;
    border-color: rgba(26, 115, 232, 0.45) !important;
    box-shadow: 0 20px 44px -6px rgba(26, 115, 232, 0.18), 0 4px 14px rgba(15, 23, 42, 0.06) !important;
}
div[class*="st-key-rec_card_"] img {
    transition: transform 0.38s cubic-bezier(0.16, 1, 0.3, 1), filter 0.35s ease !important;
}
div[class*="st-key-rec_card_"]:hover img {
    transform: translateY(-4px) scale(1.05) !important;
    filter: drop-shadow(0 10px 22px rgba(0, 0, 0, 0.15)) !important;
}

/* Budget cards on beranda */
div[class*="st-key-budget_card_wrap_"] {
    animation: fmFadeUp 0.45s cubic-bezier(0.16, 1, 0.3, 1) both;
}

/* Usage preference cards on beranda */
div[class*="st-key-usage_card_wrap_"] {
    animation: fmScaleIn 0.45s cubic-bezier(0.16, 1, 0.3, 1) both;
}

/* FAQ expanders: interactive hover lift */
div[data-testid="stExpander"] {
    animation: fmFadeUp 0.4s cubic-bezier(0.16, 1, 0.3, 1) both;
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease !important;
}
div[data-testid="stExpander"]:hover {
    border-color: #AECBFA !important;
    box-shadow: 0 4px 16px rgba(26, 115, 232, 0.08) !important;
    transform: translateY(-1px) !important;
}

/* Stagger delays for usage cards */
div[class*="st-key-usage_card_wrap_"]:nth-child(1) { animation-delay: 0.04s; }
div[class*="st-key-usage_card_wrap_"]:nth-child(2) { animation-delay: 0.09s; }
div[class*="st-key-usage_card_wrap_"]:nth-child(3) { animation-delay: 0.14s; }
div[class*="st-key-usage_card_wrap_"]:nth-child(4) { animation-delay: 0.19s; }
div[class*="st-key-usage_card_wrap_"]:nth-child(5) { animation-delay: 0.24s; }

/* Micro-interaction: Spring Slider on Bottom Dock Lamp Switch */
div.st-key-bottom_dock_container .lamp-switch-slider {
    transition: transform 0.34s cubic-bezier(0.34, 1.56, 0.64, 1), background-color 0.22s ease !important;
}

/* Respect reduced-motion per accessibility guidelines */
@media (prefers-reduced-motion: reduce) {
    div[class*="st-key-phone_card_"],
    div[class*="st-key-rec_card_"],
    div[class*="st-key-budget_card_wrap_"],
    div[class*="st-key-usage_card_wrap_"],
    div[data-testid="stExpander"],
    .calm-card,
    .fm-reveal {
        animation: none !important;
        opacity: 1 !important;
        transform: none !important;
        transition: none !important;
    }
}

/* FALLBACK: fm-reveal always visible if animation doesn't trigger */
.fm-reveal {
    animation-fill-mode: both !important;
}



/* ==========================================================================
   PERFECT NATIVE SMOOTH SCROLL (Native Smooth, Zero Freezing)
   ========================================================================== */
html, body {
    scroll-behavior: smooth !important;
    overflow-y: auto !important;
    overflow-x: hidden !important;
    height: auto !important;
}

[data-testid="stAppViewContainer"],
section.main {
    scroll-behavior: smooth !important;
    overflow-y: auto !important;
    overflow-x: hidden !important;
}

/* ==========================================================================
   PURE NATIVE SMOOTH SCROLL (Native, Fast, Zero Freezing)
   ========================================================================== */

/* ==========================================================================
   FRAMER MOTION CINEMATIC PAGE TRANSITIONS (ui-ux-pro-max + 21st.dev)
   ========================================================================== */
html {
    scroll-behavior: smooth;
}

@keyframes slideFromRight {
    0% {
        opacity: 0;
        transform: translate3d(24px, 0, 0) scale(0.988);
        filter: blur(4px);
    }
    100% {
        opacity: 1;
        transform: translate3d(0, 0, 0) scale(1);
        filter: blur(0);
    }
}

@keyframes slideFromLeft {
    0% {
        opacity: 0;
        transform: translate3d(-24px, 0, 0) scale(0.988);
        filter: blur(4px);
    }
    100% {
        opacity: 1;
        transform: translate3d(0, 0, 0) scale(1);
        filter: blur(0);
    }
}

@keyframes smoothFadeIn {
    0% {
        opacity: 0;
        transform: translate3d(0, 14px, 0) scale(0.985);
        filter: blur(4px);
    }
    100% {
        opacity: 1;
        transform: translate3d(0, 0, 0) scale(1);
        filter: blur(0);
    }
}

/* --- Google Search Input --- */
div[data-testid="stTextInput"] {
    margin-bottom: 0.3rem !important;
}

div[data-testid="stTextInput"] > div > div {
    background-color: #F1F3F4 !important;
    border: 1px solid transparent !important;
    border-radius: 28px !important;
    box-shadow: none !important;
    transition: all 0.2s ease !important;
}

div[data-testid="stTextInput"] > div > div:focus-within {
    background-color: #FFFFFF !important;
    border-color: #1A73E8 !important;
    box-shadow: 0 1px 6px rgba(26, 115, 232, 0.22) !important;
}

div[data-testid="stTextInput"] input {
    color: #202124 !important;
    font-size: 0.88rem !important;
    padding: 0.55rem 1rem !important;
}

div[data-testid="stTextInput"] input::placeholder {
    color: #5F6368 !important;
    font-size: 0.86rem !important;
}

/* Google Container Card */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border-radius: 12px !important;
    border: 1px solid #DADCE0 !important;
    box-shadow: none !important;
    padding: 0.95rem 1.1rem !important;
    margin-bottom: 0.65rem !important;
    transition: all 0.2s ease !important;
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    box-shadow: 0 1px 6px rgba(60, 64, 67, 0.08) !important;
}

/* Google Card Surfaces */
.gm-card {
    background: #FFFFFF;
    border-radius: 12px;
    border: 1px solid #DADCE0;
    padding: 0.95rem 1.1rem;
    margin-bottom: 0.65rem;
    box-sizing: border-box;
    transition: all 0.2s ease;
}

.gm-card:hover {
    box-shadow: 0 1px 6px rgba(60, 64, 67, 0.1);
}

.gm-card-compact {
    background: #FFFFFF;
    border-radius: 10px;
    border: 1px solid #DADCE0;
    padding: 0.9rem 1rem;
    margin-bottom: 0.6rem;
    box-sizing: border-box;
}

/* Google Chip/Badge */
.gm-chip {
    font-size: 0.72rem;
    font-weight: 500;
    padding: 0.2rem 0.55rem;
    border-radius: 980px;
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    line-height: 1.2;
    white-space: nowrap;
    flex-shrink: 0;
    font-family: "Google Sans Text", "Inter", sans-serif;
}

.chip-neutral {
    background: #F1F3F4;
    color: #3C4043;
}

.chip-accent {
    background: #E8F0FE;
    color: #1A73E8;
}

.chip-cost {
    background: #FCE8E6;
    color: #C5221F;
}

.chip-benefit {
    background: #E8F0FE;
    color: #1A73E8;
}

.chip-success {
    background: #E6F4EA;
    color: #137333;
}

/* ==========================================================================
   TOP 1, 2, 3 CARD SURFACE DIFFERENTIATION (Google Material Palette)
   ========================================================================== */
div.st-key-top_card_1 {
    background: linear-gradient(155deg, #FFFDF6 0%, #FEF7E0 100%) !important;
    border: 1.5px solid #F9AB00 !important;
    border-radius: 12px !important;
    box-shadow: 0 4px 16px rgba(249, 171, 0, 0.16), 0 1px 3px rgba(60, 64, 67, 0.08) !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease !important;
}
div.st-key-top_card_1:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 22px rgba(249, 171, 0, 0.24), 0 2px 6px rgba(60, 64, 67, 0.1) !important;
}

div.st-key-top_card_2 {
    background: linear-gradient(155deg, #FFFFFF 0%, #EDF3FD 100%) !important;
    border: 1.5px solid #669DF6 !important;
    border-radius: 12px !important;
    box-shadow: 0 4px 14px rgba(66, 133, 244, 0.13), 0 1px 3px rgba(60, 64, 67, 0.06) !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease !important;
}
div.st-key-top_card_2:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 20px rgba(66, 133, 244, 0.2), 0 2px 6px rgba(60, 64, 67, 0.08) !important;
}

div.st-key-top_card_3 {
    background: linear-gradient(155deg, #FFFCFA 0%, #FDEFE6 100%) !important;
    border: 1.5px solid #E37400 !important;
    border-radius: 12px !important;
    box-shadow: 0 4px 14px rgba(227, 116, 0, 0.12), 0 1px 3px rgba(60, 64, 67, 0.06) !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease !important;
}
div.st-key-top_card_3:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 20px rgba(227, 116, 0, 0.18), 0 2px 6px rgba(60, 64, 67, 0.08) !important;
}

div.st-key-top_card_1 .spec-chip,
div.st-key-top_card_2 .spec-chip,
div.st-key-top_card_3 .spec-chip {
    background: rgba(255, 255, 255, 0.85) !important;
    border: 1px solid rgba(60, 64, 67, 0.08) !important;
}

.rank-pill-1 {
    background: #F9AB00;
    color: #FFFFFF !important;
    font-weight: 700;
}
.rank-pill-2 {
    background: #1A73E8;
    color: #FFFFFF !important;
    font-weight: 700;
}
.rank-pill-3 {
    background: #E37400;
    color: #FFFFFF !important;
    font-weight: 700;
}

/* Spec Chips */
.spec-group {
    display: flex;
    flex-wrap: wrap;
    gap: 0.3rem;
    margin: 0.6rem 0 0.75rem 0;
}

.spec-chip {
    font-size: 0.7rem;
    font-weight: 500;
    color: #5F6368;
    background: #F1F3F4;
    padding: 0.2rem 0.5rem;
    border-radius: 6px;
    display: inline-flex;
    align-items: center;
    gap: 0.2rem;
    white-space: nowrap;
}

/* Google 4-color loading spinner */
@keyframes googleSpin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}
@keyframes googleDash {
    0% { stroke-dasharray: 1, 200; stroke-dashoffset: 0; }
    50% { stroke-dasharray: 100, 200; stroke-dashoffset: -35; }
    100% { stroke-dasharray: 100, 200; stroke-dashoffset: -124; }
}
@keyframes googleColors {
    0%, 100% { stroke: #4285F4; }
    25% { stroke: #EA4335; }
    50% { stroke: #FBBC05; }
    75% { stroke: #34A853; }
}

/* ==========================================================================
   CALM & PEACEFUL BERANDA COMPONENTS (Material 3)
   ========================================================================== */
.calm-section-head {
    margin: 1.55rem 0 0.75rem 0;
}
.calm-section-kicker {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #5F6368;
    margin-bottom: 0.2rem;
}
.calm-section-title {
    font-size: 1.14rem;
    font-weight: 700;
    color: #202124;
    margin: 0 0 0.15rem 0;
    letter-spacing: -0.015em;
}
.calm-section-sub {
    font-size: 0.82rem;
    color: #5F6368;
    margin: 0;
    line-height: 1.45;
}

.calm-card {
    background: rgba(255, 255, 255, 0.92);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
    box-sizing: border-box;
}
/* Framer-motion entrance for calm-cards */
.calm-card {
    animation: fmFadeUp 0.5s cubic-bezier(0.16, 1, 0.3, 1) both;
}
.calm-card:hover {
    transform: translateY(-4px) scale(1.008) !important;
    border-color: rgba(26, 115, 232, 0.4) !important;
    box-shadow: 0 16px 36px -4px rgba(26, 115, 232, 0.12), 0 4px 12px rgba(15, 23, 42, 0.05) !important;
}

.brand-chip {
    background: rgba(255, 255, 255, 0.94);
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 0.72rem 0.85rem;
    display: flex;
    align-items: center;
    gap: 0.65rem;
    transition: all 0.2s ease;
}
.brand-chip:hover {
    background: #FFFFFF;
    border-color: #AECBFA;
    box-shadow: 0 4px 14px rgba(26, 115, 232, 0.08);
    transform: translateY(-1px);
}

/* 2x2 Interactive Photo Budget Cards */
div[class*="st-key-budget_card_wrap_"] {
    position: relative !important;
    height: 172px !important;
    border-radius: 20px !important;
    overflow: hidden !important;
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.05), 0 1px 3px rgba(15, 23, 42, 0.04) !important;
    transition: transform 0.24s cubic-bezier(0.2, 0, 0, 1), box-shadow 0.24s ease, border-color 0.24s ease !important;
    margin-bottom: 0.75rem !important;
    cursor: pointer !important;
}
div[class*="st-key-budget_card_wrap_"]:hover {
    transform: translateY(-4px) scale(1.012) !important;
    border-color: rgba(26, 115, 232, 0.45) !important;
    box-shadow: 0 16px 36px -4px rgba(26, 115, 232, 0.16), 0 4px 12px rgba(15, 23, 42, 0.06) !important;
}
div[class*="st-key-budget_card_wrap_"] > div[data-testid="stVerticalBlock"],
div[class*="st-key-budget_card_wrap_"] div[data-testid="stElementContainer"] {
    position: relative !important;
    gap: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    height: 172px !important;
}
div[class*="st-key-budget_card_wrap_"] [data-testid="stMarkdownContainer"],
div[class*="st-key-budget_card_wrap_"] [data-testid="stMarkdownContainer"] p {
    margin: 0 !important;
    padding: 0 !important;
    height: 172px !important;
}
div[class*="st-key-budget_card_wrap_"] .budget-bg-photo {
    transition: transform 0.45s cubic-bezier(0.2, 0, 0, 1) !important;
}
div[class*="st-key-budget_card_wrap_"]:hover .budget-bg-photo {
    transform: scale(1.04) !important;
}
div[class*="st-key-budget_card_wrap_"] .budget-cta-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.38rem 0.92rem;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.94);
    border: 1px solid #DADCE0;
    color: #1A73E8;
    font-size: 0.78rem;
    font-weight: 600;
    transition: all 0.2s ease;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
}
div[class*="st-key-budget_card_wrap_"]:hover .budget-cta-pill {
    background: #1A73E8 !important;
    color: #FFFFFF !important;
    border-color: #1A73E8 !important;
    box-shadow: 0 4px 12px rgba(26, 115, 232, 0.28) !important;
}

/* 5-card Usage Type Cards (Beranda) - Framer Motion Spring Hover Cards */
div[class*="st-key-usage_card_wrap_"] {
    position: relative !important;
    height: 160px !important;
    border-radius: 16px !important;
    overflow: hidden !important;
    background: #FFFFFF !important;
    border: 1px solid rgba(226, 232, 240, 0.9) !important;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.07) !important;
    margin-bottom: 0.75rem !important;
    cursor: pointer !important;
    will-change: transform, box-shadow !important;
    animation: fmPopIn 0.52s cubic-bezier(0.22, 1, 0.36, 1) backwards !important;
    transition:
        transform 0.44s cubic-bezier(0.22, 1.4, 0.36, 1),
        box-shadow 0.36s cubic-bezier(0.22, 1, 0.36, 1),
        border-color 0.28s ease !important;
}
div.st-key-usage_card_wrap_0 { animation-delay: 0.03s !important; }
div.st-key-usage_card_wrap_1 { animation-delay: 0.09s !important; }
div.st-key-usage_card_wrap_2 { animation-delay: 0.15s !important; }
div.st-key-usage_card_wrap_3 { animation-delay: 0.21s !important; }
div.st-key-usage_card_wrap_4 { animation-delay: 0.27s !important; }

div[class*="st-key-usage_card_wrap_"]:hover {
    transform: translateY(-8px) scale(1.024) !important;
    border-color: rgba(26, 115, 232, 0.52) !important;
    box-shadow:
        0 22px 44px -8px rgba(26, 115, 232, 0.24),
        0 8px 18px -4px rgba(15, 23, 42, 0.08),
        0 0 0 1px rgba(26, 115, 232, 0.12) !important;
}

div[class*="st-key-usage_card_wrap_"]:active {
    transform: translateY(-2px) scale(0.982) !important;
    transition-duration: 0.12s !important;
}

div[class*="st-key-usage_card_wrap_"] > div[data-testid="stVerticalBlock"] {
    position: relative !important;
    margin: 0 !important;
    padding: 0 !important;
    height: 160px !important;
    width: 100% !important;
}

div[class*="st-key-usage_card_wrap_"] div[data-testid="stMarkdownContainer"] {
    margin: 0 !important;
    padding: 0 !important;
    pointer-events: none !important;
    user-select: none !important;
}

div[class*="st-key-usage_card_wrap_"] img.fm-usage-img,
div[class*="st-key-usage_card_wrap_"] img {
    transition: transform 0.65s cubic-bezier(0.16, 1, 0.3, 1), filter 0.38s ease !important;
    will-change: transform !important;
}

div[class*="st-key-usage_card_wrap_"]:hover img.fm-usage-img,
div[class*="st-key-usage_card_wrap_"]:hover img {
    transform: scale(1.10) translateX(-4px) !important;
    filter: saturate(1.12) contrast(1.03) !important;
}

div[class*="st-key-usage_card_wrap_"] .fm-usage-sheen {
    position: absolute;
    top: -20%;
    left: 0;
    width: 45%;
    height: 140%;
    background: linear-gradient(105deg, rgba(255,255,255,0) 0%, rgba(255,255,255,0.52) 50%, rgba(255,255,255,0) 100%);
    transform: translateX(-140%) skewX(-18deg);
    opacity: 0;
    z-index: 4;
    pointer-events: none;
    transition: transform 0.75s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.25s ease;
}

div[class*="st-key-usage_card_wrap_"]:hover .fm-usage-sheen {
    transform: translateX(320%) skewX(-18deg);
    opacity: 1;
}

div[class*="st-key-usage_card_wrap_"] .fm-usage-bar {
    position: absolute;
    left: 0;
    top: 50%;
    transform: translateY(-50%);
    width: 4px;
    height: 0%;
    border-radius: 0 999px 999px 0;
    background: linear-gradient(180deg, #1A73E8 0%, #60A5FA 100%);
    opacity: 0;
    z-index: 5;
    transition: height 0.38s cubic-bezier(0.22, 1.4, 0.36, 1), opacity 0.25s ease;
}

div[class*="st-key-usage_card_wrap_"]:hover .fm-usage-bar {
    height: 58%;
    opacity: 1;
}

div[class*="st-key-usage_card_wrap_"] .fm-usage-text {
    transition: transform 0.4s cubic-bezier(0.22, 1.4, 0.36, 1);
    will-change: transform;
}

div[class*="st-key-usage_card_wrap_"]:hover .fm-usage-text {
    transform: translateX(6px);
}

div[class*="st-key-usage_card_wrap_"] .fm-usage-title {
    transition: color 0.26s ease, transform 0.36s cubic-bezier(0.22, 1.4, 0.36, 1);
}

div[class*="st-key-usage_card_wrap_"]:hover .fm-usage-title {
    color: #1A73E8 !important;
}

div[class*="st-key-usage_card_wrap_"] .fm-usage-desc {
    transition: color 0.26s ease;
}

div[class*="st-key-usage_card_wrap_"]:hover .fm-usage-desc {
    color: #475569 !important;
}

/* Pull the button's wrapper container to the top-left (0,0) and stretch across 100% of the card */
div[class*="st-key-usage_card_wrap_"] div[class*="st-key-quick_usage_"],
div[class*="st-key-usage_card_wrap_"] div[data-testid="stElementContainer"]:has(div[data-testid="stButton"]),
div[class*="st-key-usage_card_wrap_"] div[data-testid="stElementContainer"]:nth-child(2) {
    position: absolute !important;
    top: 0 !important;
    left: 0 !important;
    width: 100% !important;
    height: 100% !important;
    z-index: 50 !important;
    margin: 0 !important;
    padding: 0 !important;
}

div[class*="st-key-usage_card_wrap_"] div[data-testid="stButton"] {
    position: absolute !important;
    top: 0 !important;
    left: 0 !important;
    width: 100% !important;
    height: 100% !important;
    z-index: 51 !important;
    margin: 0 !important;
    padding: 0 !important;
}

div[class*="st-key-usage_card_wrap_"] div[data-testid="stButton"] button,
div[class*="st-key-usage_card_wrap_"] button {
    position: absolute !important;
    top: 0 !important;
    left: 0 !important;
    width: 100% !important;
    height: 100% !important;
    min-height: 160px !important;
    border: none !important;
    border-radius: 16px !important;
    background: transparent !important;
    background-color: transparent !important;
    color: transparent !important;
    opacity: 0 !important;
    cursor: pointer !important;
    pointer-events: auto !important;
    z-index: 55 !important;
    margin: 0 !important;
    padding: 0 !important;
}

/* Top 3 Detail Link Buttons */
div[class*="st-key-home_top3_btn_"] button {
    background: #F1F6FE !important;
    border: 1px solid #D2E3FC !important;
    border-radius: 999px !important;
    padding: 0.4rem 0.9rem !important;
    box-shadow: none !important;
    margin-top: 0.35rem !important;
}
div[class*="st-key-home_top3_btn_"] button:hover {
    background: #E8F0FE !important;
    border-color: #1A73E8 !important;
}
div[class*="st-key-home_top3_btn_"] button * {
    color: #1967D2 !important;
    -webkit-text-fill-color: #1967D2 !important;
    font-weight: 600 !important;
    font-size: 0.81rem !important;
}

/* Calm Google FAQ Expanders */
div[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.94) !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 14px !important;
    margin-bottom: 0.55rem !important;
    box-shadow: 0 1px 2px rgba(60, 64, 67, 0.03) !important;
    overflow: hidden !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}
div[data-testid="stExpander"]:hover {
    border-color: #CBD5E1 !important;
    box-shadow: 0 3px 10px rgba(60, 64, 67, 0.06) !important;
}
div[data-testid="stExpander"] details summary {
    padding: 0.85rem 1.05rem !important;
    font-family: "Google Sans", "Inter", sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    color: #202124 !important;
    background: transparent !important;
}
div[data-testid="stExpander"] details summary:hover {
    color: #1A73E8 !important;
}
div[data-testid="stExpander"] div[data-testid="stExpanderDetails"] {
    padding: 0 1.05rem 0.95rem 1.05rem !important;
    font-size: 0.84rem !important;
    color: #475569 !important;
    line-height: 1.55 !important;
}

/* ==========================================================================
   FROSTED TRANSPARENT GLASS TEXTURE DOCK (TOP & BOTTOM)
   ========================================================================== */
div.st-key-top_glass_dock,
div.st-key-bottom_dock_container,
.bottom-glass-dock {
    position: relative !important;
    background-color: rgba(255, 255, 255, 0.14) !important;
    background-image:
        url("data:image/svg+xml,%3Csvg viewBox='0 0 180 180' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='g'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.88' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23g)' opacity='0.075'/%3E%3C/svg%3E"),
        linear-gradient(125deg, rgba(255, 255, 255, 0.42) 0%, rgba(255, 255, 255, 0.10) 36%, rgba(255, 255, 255, 0.22) 66%, rgba(255, 255, 255, 0.36) 100%) !important;
    background-size: 180px 180px, 100% 100% !important;
    backdrop-filter: blur(18px) saturate(190%) brightness(1.04) !important;
    -webkit-backdrop-filter: blur(18px) saturate(190%) brightness(1.04) !important;
    border: 1px solid rgba(255, 255, 255, 0.72) !important;
    outline: 1px solid rgba(148, 163, 184, 0.14) !important;
    border-radius: 999px !important;
    box-shadow:
        0 10px 32px rgba(15, 23, 42, 0.07),
        0 2px 6px rgba(15, 23, 42, 0.04),
        inset 0 1.5px 1px rgba(255, 255, 255, 0.92),
        inset 0 -1.5px 2px rgba(148, 163, 184, 0.16) !important;
}
div.st-key-top_glass_dock {
    padding: 0.46rem 0.5rem 0.46rem 1.05rem !important;
    margin-top: 0.65rem !important;
    margin-bottom: 1.15rem !important;
}
div.st-key-bottom_dock_container {
    position: relative !important;
    background-color: rgba(255, 255, 255, 0.45) !important;
    background-image:
        url("data:image/svg+xml,%3Csvg viewBox='0 0 180 180' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='g'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.88' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23g)' opacity='0.075'/%3E%3C/svg%3E"),
        linear-gradient(125deg, rgba(255, 255, 255, 0.55) 0%, rgba(255, 255, 255, 0.20) 36%, rgba(255, 255, 255, 0.35) 66%, rgba(255, 255, 255, 0.50) 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.75) !important;
    outline: 1px solid rgba(148, 163, 184, 0.16) !important;
    border-radius: 9999px !important;
    box-shadow:
        0 10px 32px rgba(15, 23, 42, 0.07),
        0 2px 6px rgba(15, 23, 42, 0.04),
        inset 0 1.5px 1px rgba(255, 255, 255, 0.95),
        inset 0 -1.5px 2px rgba(148, 163, 184, 0.16) !important;
    backdrop-filter: blur(18px) saturate(190%) brightness(1.04) !important;
    -webkit-backdrop-filter: blur(18px) saturate(190%) brightness(1.04) !important;
    padding: 0.45rem 1.35rem !important;
    margin-top: 1.8rem !important;
    margin-bottom: 0.6rem !important;
    width: 100% !important;
    box-sizing: border-box !important;
}
div.st-key-bottom_dock_container > div[data-testid="stVerticalBlock"] {
    position: relative !important;
    gap: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}
div.st-key-bottom_dock_container div[data-testid="stElementContainer"],
div.st-key-bottom_dock_container div[data-testid="stMarkdownContainer"],
div.st-key-bottom_dock_container div[data-testid="stMarkdownContainer"] p {
    margin: 0 !important;
    padding: 0 !important;
    line-height: 1 !important;
}
div.st-key-bottom_dock_container .bottom-dock-inner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    width: 100%;
    height: 36px;
}
div.st-key-bottom_dock_container .dock-left {
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
div.st-key-bottom_dock_container .dock-brand {
    font-weight: 700;
    font-size: 0.92rem;
    color: #202124;
    letter-spacing: -0.01em;
    line-height: 1;
}
div.st-key-bottom_dock_container .dock-divider {
    width: 1px;
    height: 14px;
    background: #DADCE0;
    margin: 0 0.15rem;
}
div.st-key-bottom_dock_container .dock-sub {
    font-size: 0.74rem;
    color: #5F6368;
    font-weight: 500;
}
div.st-key-bottom_dock_container .dock-right {
    display: flex;
    align-items: center;
    gap: 0.7rem;
}
div.st-key-bottom_dock_container .dock-lang-label {
    font-size: 0.74rem;
    font-weight: 600;
    color: #5F6368;
    letter-spacing: 0.02em;
}
div.st-key-bottom_dock_container .lamp-switch-box {
    width: 68px;
    height: 30px;
    background: rgba(0, 0, 0, 0.06);
    border: 1px solid rgba(0, 0, 0, 0.08);
    border-radius: 9999px;
    box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.08);
    position: relative;
    display: flex;
    align-items: center;
    padding: 2px;
    box-sizing: border-box;
    cursor: pointer;
    user-select: none;
    transition: all 0.25s ease;
}
div.st-key-bottom_dock_container .lamp-switch-slider {
    position: absolute;
    top: 2px;
    width: 30px;
    height: 24px;
    border-radius: 9999px;
    background: #FFFFFF;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.18), 0 0 1px rgba(0, 0, 0, 0.15);
    transition: all 0.25s cubic-bezier(0.34, 1.56, 0.64, 1);
    z-index: 1;
}
div.st-key-bottom_dock_container .lamp-switch-box.is-id .lamp-switch-slider {
    left: 2px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.22), 0 1px 3px rgba(15, 23, 42, 0.12);
    border: 1px solid rgba(15, 23, 42, 0.08);
}
div.st-key-bottom_dock_container .lamp-switch-box.is-en .lamp-switch-slider {
    left: 34px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.22), 0 1px 3px rgba(15, 23, 42, 0.12);
    border: 1px solid rgba(15, 23, 42, 0.08);
}
div.st-key-bottom_dock_container .lamp-flag-item {
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    z-index: 2;
    pointer-events: none;
    transition: opacity 0.2s ease, transform 0.2s ease;
}
div.st-key-bottom_dock_container .lamp-switch-box.is-id .flag-id {
    opacity: 1;
    transform: scale(1.05);
}
div.st-key-bottom_dock_container .lamp-switch-box.is-id .flag-en {
    opacity: 0.35;
    transform: scale(0.88);
}
div.st-key-bottom_dock_container .lamp-switch-box.is-en .flag-en {
    opacity: 1;
    transform: scale(1.05);
}
div.st-key-bottom_dock_container .lamp-switch-box.is-en .flag-id {
    opacity: 0.35;
    transform: scale(0.88);
}
div.st-key-bottom_dock_container div[data-testid="stMarkdownContainer"] {
    pointer-events: none !important;
}
div.st-key-bottom_dock_container div.st-key-btn_lamp_switch,
div.st-key-bottom_dock_container div[data-testid="stElementContainer"]:has(button) {
    position: absolute !important;
    top: 50% !important;
    transform: translateY(-50%) !important;
    right: 0 !important;
    width: 68px !important;
    height: 30px !important;
    z-index: 50 !important;
    margin: 0 !important;
    padding: 0 !important;
}
div.st-key-bottom_dock_container div[data-testid="stButton"],
div.st-key-bottom_dock_container div[data-testid="stButton"] button {
    position: absolute !important;
    inset: 0 !important;
    width: 68px !important;
    height: 30px !important;
    min-height: 30px !important;
    opacity: 0 !important;
    cursor: pointer !important;
    pointer-events: auto !important;
    background: transparent !important;
    border: none !important;
    z-index: 55 !important;
    margin: 0 !important;
    padding: 0 !important;
}
.bottom-glass-dock {
    display: flex;
    width: 100%;
    align-items: center;
    justify-content: flex-start;
    padding: 0.56rem 1.05rem;
    box-sizing: border-box;
    transition: box-shadow 0.2s ease;
}
.bottom-glass-dock:hover {
    box-shadow:
        0 12px 36px rgba(15, 23, 42, 0.09),
        0 2px 8px rgba(15, 23, 42, 0.05),
        inset 0 1.5px 1px rgba(255, 255, 255, 0.96),
        inset 0 -1.5px 2px rgba(148, 163, 184, 0.18) !important;
}
.logo-glass-shield {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0;
    margin: 0;
    background: transparent;
}
div.st-key-top_glass_dock .logo-glass-shield {
    transform: translateY(4px) !important;
}
.logo-glass-shield img {
    display: block !important;
}
div.st-key-top_glass_dock div[data-testid="stVerticalBlock"],
div.st-key-top_glass_dock div[data-testid="stElementContainer"],
div.st-key-top_glass_dock div[data-testid="stMarkdownContainer"] {
    gap: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}
div.st-key-top_glass_dock div[data-testid="stHorizontalBlock"] {
    align-items: center !important;
}
div.st-key-top_glass_dock div[data-testid="stColumn"] {
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
}
div.st-key-top_glass_dock [data-testid="stMarkdownContainer"] p {
    margin: 0 !important;
    line-height: 1 !important;
}
@media (max-width: 768px) {
    div.st-key-top_glass_dock {
        border-radius: 24px !important;
        padding: 0.65rem 0.85rem !important;
    }
    .bottom-glass-dock {
        padding: 0.56rem 0.95rem !important;
    }
}

/* ==========================================================================
   FRAMER MOTION CSS ANIMATIONS (21st.dev & ui-ux-pro-max Inspired)
   100% Pure CSS - Guaranteed Component Visibility & Ultra-Smooth Performance
   ========================================================================== */

/* Keyframe Definitions */
@keyframes fmFadeUp {
    0%   { opacity: 0; transform: translateY(22px); }
    100% { opacity: 1; transform: translateY(0); }
}
@keyframes fmFadeDown {
    0%   { opacity: 0; transform: translateY(-18px); }
    100% { opacity: 1; transform: translateY(0); }
}
@keyframes fmScaleIn {
    0%   { opacity: 0; transform: scale(0.94); }
    100% { opacity: 1; transform: scale(1); }
}
@keyframes fmSlideLeft {
    0%   { opacity: 0; transform: translateX(24px); }
    100% { opacity: 1; transform: translateX(0); }
}
@keyframes fmSlideRight {
    0%   { opacity: 0; transform: translateX(-24px); }
    100% { opacity: 1; transform: translateX(0); }
}
@keyframes fmBlurIn {
    0%   { opacity: 0; filter: blur(6px); transform: translateY(10px); }
    100% { opacity: 1; filter: blur(0); transform: translateY(0); }
}
@keyframes fmPopIn {
    0%   { opacity: 0; transform: scale(0.92) translateY(12px); }
    65%  { transform: scale(1.02) translateY(-2px); }
    100% { opacity: 1; transform: scale(1) translateY(0); }
}
@keyframes fmLineGrow {
    0%   { width: 0; opacity: 0; }
    100% { width: 44px; opacity: 1; }
}
@keyframes fmGlowPulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(26, 115, 232, 0); }
    50%      { box-shadow: 0 0 20px 4px rgba(26, 115, 232, 0.12); }
}

/* Base utility: ALWAYS visible, animated via keyframes */
.fm-reveal {
    animation-duration: 0.55s;
    animation-timing-function: cubic-bezier(0.16, 1, 0.3, 1);
    animation-fill-mode: both;
}

/* Targeted data-fm types */
.fm-reveal[data-fm="fade-up"], .fm-fade-up { animation-name: fmFadeUp; }
.fm-reveal[data-fm="fade-down"], .fm-fade-down { animation-name: fmFadeDown; }
.fm-reveal[data-fm="scale-in"], .fm-scale-in { animation-name: fmScaleIn; }
.fm-reveal[data-fm="slide-left"], .fm-slide-left { animation-name: fmSlideLeft; }
.fm-reveal[data-fm="slide-right"], .fm-slide-right { animation-name: fmSlideRight; }
.fm-reveal[data-fm="blur-in"], .fm-blur-in { animation-name: fmBlurIn; }
.fm-reveal[data-fm="pop-in"], .fm-pop-in { animation-name: fmPopIn; }

/* Section indicator line */
.fm-section-line {
    height: 2.5px;
    background: linear-gradient(90deg, #1A73E8, #4285F4, transparent);
    border-radius: 2px;
    margin: 0 0 0.35rem 0;
    animation: fmLineGrow 0.55s cubic-bezier(0.16, 1, 0.3, 1) both;
}

/* Durations & Delays */
.fm-dur-300 { animation-duration: 0.3s !important; }
.fm-dur-400 { animation-duration: 0.4s !important; }
.fm-dur-500 { animation-duration: 0.5s !important; }
.fm-dur-600 { animation-duration: 0.6s !important; }
.fm-d1 { animation-delay: 0.05s !important; }
.fm-d2 { animation-delay: 0.10s !important; }
.fm-d3 { animation-delay: 0.15s !important; }
.fm-d4 { animation-delay: 0.20s !important; }
.fm-d5 { animation-delay: 0.25s !important; }
.fm-glow { animation: fmGlowPulse 2.8s ease-in-out infinite; }
</style>

""", unsafe_allow_html=True)



# =============================================================================
# DATA ENGINE
# =============================================================================
FEATURES = [
    "price_idr", "ram_gb", "storage_gb", "clock_speed_ghz",
    "battery_mah", "rear_camera_main_mp", "charging_watt",
]

CRITERIA = {
    "price_idr": {
        "code": "C1", "name": "Harga Perangkat", "type": "Cost", "w": 0.20,
        "unit": "Rupiah (IDR)", "icon": "sell",
        "desc": "Tingkat efisiensi dan kesesuaian harga terhadap alokasi anggaran investasi."
    },
    "ram_gb": {
        "code": "C2", "name": "Kapasitas RAM", "type": "Benefit", "w": 0.15,
        "unit": "Gigabyte (GB)", "icon": "memory",
        "desc": "Kapasitas memori utama untuk stabilitas eksekusi aplikasi simultan."
    },
    "storage_gb": {
        "code": "C3", "name": "Penyimpanan Internal", "type": "Benefit", "w": 0.12,
        "unit": "Gigabyte (GB)", "icon": "storage",
        "desc": "Volume kapasitas media penyimpanan data, berkas, dan sistem aplikasi."
    },
    "clock_speed_ghz": {
        "code": "C4", "name": "Frekuensi Prosesor", "type": "Benefit", "w": 0.18,
        "unit": "Gigahertz (GHz)", "icon": "speed",
        "desc": "Kecepatan frekuensi komputasi inti CPU dalam pemrosesan data."
    },
    "battery_mah": {
        "code": "C5", "name": "Kapasitas Baterai", "type": "Benefit", "w": 0.15,
        "unit": "mAh", "icon": "battery_full",
        "desc": "Kapasitas daya baterai untuk menunjang ketahanan operasional perangkat."
    },
    "rear_camera_main_mp": {
        "code": "C6", "name": "Resolusi Kamera", "type": "Benefit", "w": 0.10,
        "unit": "Megapixel (MP)", "icon": "photo_camera",
        "desc": "Tingkat ketajaman sensor optik primer pada modul kamera belakang."
    },
    "charging_watt": {
        "code": "C7", "name": "Daya Pengisian", "type": "Benefit", "w": 0.10,
        "unit": "Watt (W)", "icon": "bolt",
        "desc": "Besaran daya transfer energi pada sistem pengisian cepat (fast charging)."
    },
}

@st.cache_data
def load_and_prepare_data():
    feat_path = os.path.join(PROC_DIR, "02_feature_engineering.csv")
    clean_path = os.path.join(PROC_DIR, "01_clean_smartphones.csv")

    if not os.path.exists(feat_path):
        df_clean = pd.read_csv(clean_path)
        kurs_inr_idr = 190.22
        df_clean["price_idr"] = (df_clean["price_inr"] * kurs_inr_idr).round(0).astype("int64")
        df_feat = df_clean[["smartphone_brand", "model"] + FEATURES].copy()
    else:
        df_feat = pd.read_csv(feat_path)
        df_clean = pd.read_csv(clean_path)

    meta_cols = ["model", "processor_name", "processor_brand", "display_inches",
                 "refresh_rate_hz", "has_5g", "fast_charging", "rating_score"]
    meta_cols = [c for c in meta_cols if c in df_clean.columns]

    df = df_feat.merge(
        df_clean[meta_cols].drop_duplicates(subset=["model"]),
        on="model", how="left"
    )

    # K-Means Clustering K=2
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(X_scaled)
    centroids = kmeans.cluster_centers_
    df["dist_centroid"] = np.sqrt(((X_scaled - centroids[df["cluster"].values]) ** 2).sum(axis=1))

    return df

DF_SMARTPHONES = load_and_prepare_data()

@st.cache_data
def get_criteria_weights():
    weights_path = os.path.join(OUT_DIR, "bobot_kriteria_topsis.csv")
    if os.path.exists(weights_path):
        b_df = pd.read_csv(weights_path)
        return dict(zip(b_df["Kriteria"], b_df["Bobot"]))
    return {k: v["w"] for k, v in CRITERIA.items()}

WEIGHTS_DICT = get_criteria_weights()

USAGE_SCENARIO_WEIGHTS = {
    0: {"clock_speed_ghz": 0.28, "ram_gb": 0.22, "storage_gb": 0.15, "battery_mah": 0.15, "charging_watt": 0.10, "price_idr": 0.05, "rear_camera_main_mp": 0.05},
    1: {"rear_camera_main_mp": 0.35, "storage_gb": 0.20, "ram_gb": 0.15, "clock_speed_ghz": 0.12, "battery_mah": 0.08, "price_idr": 0.05, "charging_watt": 0.05},
    2: {"ram_gb": 0.25, "storage_gb": 0.20, "clock_speed_ghz": 0.20, "battery_mah": 0.15, "charging_watt": 0.10, "price_idr": 0.05, "rear_camera_main_mp": 0.05},
    3: {"battery_mah": 0.30, "price_idr": 0.20, "ram_gb": 0.15, "clock_speed_ghz": 0.15, "charging_watt": 0.10, "storage_gb": 0.05, "rear_camera_main_mp": 0.05},
    4: {"price_idr": 0.38, "battery_mah": 0.20, "ram_gb": 0.15, "clock_speed_ghz": 0.12, "storage_gb": 0.05, "charging_watt": 0.05, "rear_camera_main_mp": 0.05},
}

def build_user_weights(usage_idx: int, priorities: dict = None) -> dict:
    """Bangun bobot kriteria ternormalisasi dari skenario penggunaan dan prioritas spesifikasi."""
    w = dict(USAGE_SCENARIO_WEIGHTS.get(usage_idx, WEIGHTS_DICT))
    if priorities:
        if priorities.get("cpu"):
            w["clock_speed_ghz"] = w.get("clock_speed_ghz", 0.1) * 1.4
        if priorities.get("camera"):
            w["rear_camera_main_mp"] = w.get("rear_camera_main_mp", 0.1) * 1.4
        if priorities.get("ram_storage"):
            w["ram_gb"] = w.get("ram_gb", 0.1) * 1.35
            w["storage_gb"] = w.get("storage_gb", 0.1) * 1.35
        if priorities.get("battery"):
            w["battery_mah"] = w.get("battery_mah", 0.1) * 1.35
            w["charging_watt"] = w.get("charging_watt", 0.1) * 1.35
        if priorities.get("price"):
            w["price_idr"] = w.get("price_idr", 0.1) * 1.4
    total = sum(w.values())
    return {k: (v / total) for k, v in w.items()} if total > 0 else dict(WEIGHTS_DICT)

def calculate_topsis(data_subset, weights):
    df_calc = data_subset.copy().reset_index(drop=True)
    if len(df_calc) == 0:
        return df_calc

    X = df_calc[FEATURES].astype(float)
    divisors = np.sqrt((X ** 2).sum(axis=0)).replace(0, np.nan)
    R = X.div(divisors, axis=1).fillna(0)

    for col in FEATURES:
        df_calc[f"norm_{col}"] = R[col].values

    w_series = pd.Series({col: float(weights.get(col, 0.0)) for col in FEATURES})
    total_w = w_series.sum()
    if total_w > 0:
        w_series = w_series / total_w
    V = R.mul(w_series, axis=1)

    ideal_pos = {}
    ideal_neg = {}
    for col in FEATURES:
        if CRITERIA[col]["type"] == "Cost":
            ideal_pos[col] = V[col].min()
            ideal_neg[col] = V[col].max()
        else:
            ideal_pos[col] = V[col].max()
            ideal_neg[col] = V[col].min()

    d_pos = np.sqrt(((V - pd.Series(ideal_pos)) ** 2).sum(axis=1))
    d_neg = np.sqrt(((V - pd.Series(ideal_neg)) ** 2).sum(axis=1))

    df_calc["jarak_positif"] = d_pos
    df_calc["jarak_negatif"] = d_neg
    denom = d_pos + d_neg
    df_calc["nilai_preferensi"] = np.where(denom != 0, d_neg / denom, 0.0)

    df_calc = df_calc.sort_values(by="nilai_preferensi", ascending=False).reset_index(drop=True)
    df_calc["ranking"] = df_calc.index + 1
    return df_calc

def format_rupiah(num):
    return f"Rp {int(num):,}".replace(",", ".")

@st.cache_data(show_spinner=False)
def get_home_showcase_data():
    ranked = calculate_topsis(DF_SMARTPHONES, WEIGHTS_DICT)
    top3_rows = ranked.head(3).to_dict("records")
    for r in top3_rows:
        r["_img_url"] = _resolve_phone_image_url(r["model"], r["smartphone_brand"])

    prices = DF_SMARTPHONES["price_idr"]
    price_counts = {
        "u2": int((prices < 2000000).sum()),
        "2_4": int(((prices >= 2000000) & (prices <= 4000000)).sum()),
        "4_7": int(((prices > 4000000) & (prices <= 7000000)).sum()),
        "o7": int((prices > 7000000).sum()),
    }
    brand_counts = DF_SMARTPHONES["smartphone_brand"].str.strip().str.lower().value_counts().to_dict()
    return top3_rows, price_counts, brand_counts

# =============================================================================
# STATE MANAGEMENT & DIRECTIONAL NAVIGATION
# =============================================================================
PAGE_ORDER = {
    "Beranda": 0,
    "Katalog": 1,
    "Cari Rekomendasi": 2,
    "Hasil Rekomendasi": 3,
    "Detail": 4,
}

if "nav_page" not in st.session_state:
    st.session_state.nav_page = "Beranda"
if "prev_nav_page" not in st.session_state:
    st.session_state.prev_nav_page = "Beranda"
if "nav_direction" not in st.session_state:
    st.session_state.nav_direction = "fade"
if "nav_count" not in st.session_state:
    st.session_state.nav_count = 0
if "selected_phone" not in st.session_state:
    st.session_state.selected_phone = None
if "topsis_data" not in st.session_state:
    st.session_state.topsis_data = None
if "budget_choice" not in st.session_state or st.session_state.budget_choice > 4:
    st.session_state.budget_choice = 2
if "usage_choice" not in st.session_state:
    st.session_state.usage_choice = 0
if "detail_return_page" not in st.session_state:
    st.session_state.detail_return_page = "Hasil Rekomendasi"
if "app_lang" not in st.session_state:
    st.session_state.app_lang = "ID"

def tr(id_txt: str, en_txt: str) -> str:
    return en_txt if st.session_state.get("app_lang", "ID") == "EN" else id_txt

def _reset_search_preferences():
    """Reset form preferensi pencarian dengan aman sebelum rerun."""
    st.session_state.budget_choice = 2
    st.session_state.usage_choice = 0
    st.session_state.pop("radio_budget_input", None)
    st.session_state.pop("radio_usage_input", None)
    for cb_k in ("cb_p1", "cb_p2", "cb_p3", "cb_p4", "cb_p5", "cb_p6"):
        st.session_state.pop(cb_k, None)

def _clear_results_search():
    """Kosongkan kata kunci pencarian di halaman Hasil Rekomendasi."""
    st.session_state["search_phone_input"] = ""

def navigate(page_name, phone_model=None):
    prev_idx = PAGE_ORDER.get(st.session_state.nav_page, 0)
    new_idx = PAGE_ORDER.get(page_name, 0)

    if page_name == "Detail" and st.session_state.nav_page != "Detail":
        st.session_state.detail_return_page = st.session_state.nav_page

    if new_idx > prev_idx:
        st.session_state.nav_direction = "slide_right"  # Maju: slide dari kanan ke tengah
    elif new_idx < prev_idx:
        st.session_state.nav_direction = "slide_left"   # Mundur: slide dari kiri ke tengah
    else:
        st.session_state.nav_direction = "fade"

    st.session_state.prev_nav_page = st.session_state.nav_page
    st.session_state.nav_page = page_name
    st.session_state.nav_count += 1
    if phone_model is not None:
        st.session_state.selected_phone = phone_model
    st.rerun()

# =============================================================================
# UNIFIED NAVIGATION BAR (FROSTED WHITE GLASS DOCK)
# =============================================================================
with st.container(key="top_glass_dock"):
    nav_left, nav_right = st.columns([4.0, 8.0], vertical_alignment="center")

    with nav_left:
        logo_html = f'<img src="data:image/png;base64,{B64_LOGO_FULL}" style="height: 32px; width: auto; object-fit: contain; filter: drop-shadow(0 1px 2px rgba(255,255,255,0.85));" alt="SmartPick" />' if B64_LOGO_FULL else '<span style="font-size: 1.2rem; font-weight: 700; color: #202124;">SmartPick</span>'
        st.markdown(f"""
<div class="logo-glass-shield">{logo_html}</div>
""", unsafe_allow_html=True)

    with nav_right:
        with st.container(key="nav_dock"):
            n_c1, n_c2, n_c3, n_c4 = st.columns([1, 1, 1, 1], gap="small")
            with n_c1:
                active_nav = st.session_state.detail_return_page if st.session_state.nav_page == "Detail" else st.session_state.nav_page
                if st.button(tr("Beranda", "Home"), key="nav_home", icon=":material/home:", use_container_width=True,
                             type="primary" if active_nav == "Beranda" else "secondary"):
                    navigate("Beranda")
            with n_c2:
                if st.button(tr("Katalog", "Catalog"), key="nav_catalog", icon=":material/grid_view:", use_container_width=True,
                             type="primary" if active_nav in ["Katalog", "Katalog Hape"] else "secondary"):
                    navigate("Katalog")
            with n_c3:
                if st.button(tr("Cari Rekomendasi", "Find Recommendations"), key="nav_search", icon=":material/tune:", use_container_width=True,
                             type="primary" if active_nav == "Cari Rekomendasi" else "secondary"):
                    navigate("Cari Rekomendasi")
            with n_c4:
                if st.button(tr("Hasil Rekomendasi", "Results"), key="nav_results", icon=":material/smartphone:", use_container_width=True,
                             type="primary" if active_nav == "Hasil Rekomendasi" else "secondary"):
                    navigate("Hasil Rekomendasi")

# Sliding dock pill calculation (0: Beranda, 1: Katalog, 2: Cari Rekomendasi, 3: Hasil Rekomendasi/Detail)
def _dock_idx(page):
    if page == "Detail":
        page = st.session_state.get("detail_return_page", "Hasil Rekomendasi")
    if page == "Beranda":
        return 0
    if page in ["Katalog", "Katalog Hape"]:
        return 1
    if page == "Cari Rekomendasi":
        return 2
    return 3

prev_tab = _dock_idx(st.session_state.prev_nav_page)
curr_tab = _dock_idx(st.session_state.nav_page)
tab_left_expr = [
    "4px",
    "calc(4px + (100% - 8px) / 4)",
    "calc(4px + 2 * (100% - 8px) / 4)",
    "calc(4px + 3 * (100% - 8px) / 4)",
]
prev_left = tab_left_expr[prev_tab]
curr_left = tab_left_expr[curr_tab]

# Dynamic directional transition animation (Liquid Smooth Motion)
if st.session_state.nav_direction == "slide_right":
    anim_name = "slideFromRight"
    anim_duration = "0.32s"
elif st.session_state.nav_direction == "slide_left":
    anim_name = "slideFromLeft"
    anim_duration = "0.32s"
else:
    anim_name = "smoothFadeIn"
    anim_duration = "0.26s"

clean_page_slug = st.session_state.nav_page.replace(" ", "_")
view_key = f"main_view_{clean_page_slug}_{st.session_state.nav_count}"

st.markdown(f"""
<style>
{"" if not B64_BG_IMAGE else f'''
.stApp {{
    background-color: #F8FAFC !important;
    background-image:
        linear-gradient(180deg, rgba(248, 250, 252, 0.08) 0%, rgba(248, 250, 252, 0.16) 100%),
        url("data:image/jpeg;base64,{B64_BG_IMAGE}") !important;
    background-size: cover !important;
    background-position: center center !important;
    background-repeat: no-repeat !important;
    background-attachment: fixed !important;
}}
'''}
@keyframes dockGlide_{st.session_state.nav_count} {{
    0% {{ left: {prev_left}; }}
    100% {{ left: {curr_left}; }}
}}
div.st-key-nav_dock div[data-testid="stHorizontalBlock"]::before {{
    content: "";
    position: absolute;
    top: 4px;
    bottom: 4px;
    width: calc((100% - 8px) / 4);
    left: {curr_left};
    background: #FFFFFF;
    border: 1px solid rgba(255, 255, 255, 0.95);
    border-radius: 999px;
    box-shadow: 0 2px 10px rgba(66, 133, 244, 0.14), 0 1px 3px rgba(60, 64, 67, 0.08);
    z-index: 1;
    pointer-events: none;
    animation: dockGlide_{st.session_state.nav_count} 0.34s cubic-bezier(0.22, 1, 0.36, 1) forwards;
}}
div.st-key-{view_key} {{
    animation: {anim_name} {anim_duration} ease-out !important;
    position: relative;
    z-index: 1;
}}
</style>
""", unsafe_allow_html=True)

global_load_box = st.empty()

with st.container(key=view_key):


    # =============================================================================
    # SCREEN 1: BERANDA
    # =============================================================================
    if st.session_state.nav_page == "Beranda":
        total_models_count = len(DF_SMARTPHONES)
        total_brands_count = DF_SMARTPHONES["smartphone_brand"].nunique()
        st.markdown(f"""
            <div class="hero-21st-shell fm-reveal" data-fm="fade-down" style="animation-duration:0.6s; padding-top: 0.5rem; margin-bottom: 1.2rem;">
                <h1 class="hero-21st-title" style="margin-top: 0;">
                    {tr('Temukan <span class="hero-phone-word">Smartphone</span> Sesuai Kebutuhan Anda', 'Find the <span class="hero-phone-word">Smartphone</span> That Fits Your Needs')}
                </h1>
                <p class="hero-21st-sub">
                    {tr('Rekomendasi smartphone pintar yang disesuaikan dengan kebutuhan performa, fitur harian, dan anggaran terbaik Anda.', 'Smart smartphone recommendations tailored to your performance needs, daily features, and best budget.')}
                </p>
            </div>
        """, unsafe_allow_html=True)

        _, c_cta1, c_cta2, _ = st.columns([2.2, 2.8, 2.8, 2.2], gap="small")
        with c_cta1:
            if st.button(tr("Mulai Rekomendasi", "Start Recommendation"), icon=":material/rocket_launch:", type="primary", use_container_width=True, key="btn_hero_cta"):
                navigate("Cari Rekomendasi")
        with c_cta2:
            if st.button(tr("Jelajahi Katalog", "Browse Catalog"), icon=":material/grid_view:", type="secondary", use_container_width=True, key="btn_hero_secondary"):
                navigate("Katalog")

        top3_home, price_counts, brand_counts = get_home_showcase_data()

        # =====================================================================
        # SECTION 4: MULAI DARI KEBUTUHAN (5 USAGE-TYPE CLICKABLE PHOTO CARDS)
        # =====================================================================
        st.markdown(f"""
<div class="calm-section-head fm-reveal" data-fm="fade-up" style="margin-top: 0.6rem; margin-bottom: 0.6rem; animation-duration:0.5s;">
<div class="fm-section-line"></div>
<div class="calm-section-title">{tr("Kategori Preferensi Pengguna", "User Preference Categories")}</div>
</div>
""", unsafe_allow_html=True)

        usage_cards_home = [
            (
                tr("Gaming &amp; Performa Grafis", "Gaming &amp; Graphics Performance"),
                "Gaming",
                "ASUS ROG Phone",
                tr("Arsitektur prosesor performa tinggi, pendingin aktif, dan daya tahan operasional intensif.", "High-performance processor architecture, active cooling, and intensive operational endurance."),
                0,
                f"data:image/jpeg;base64,{B64_BACK_GAMING}" if B64_BACK_GAMING else "https://images.unsplash.com/photo-1593642632559-0c6d3fc62b89?w=900&q=85&fit=crop",
                "sports_esports",
                "#E8F0FE",
                "#1967D2"
            ),
            (
                tr("Fotografi &amp; Konten", "Photography &amp; Content"),
                tr("Fotografi", "Photography"),
                "OnePlus Hasselblad",
                tr("Sensor optik beresolusi tinggi, reproduksi warna presisi, dan kapabilitas videografi sinematik.", "High-resolution optical sensors, precise color reproduction, and cinematic videography."),
                1,
                f"data:image/jpeg;base64,{B64_BACK_ONEPLUS}" if B64_BACK_ONEPLUS else "https://images.unsplash.com/photo-1512941937669-90a1b58e7e9c?w=900&q=85&fit=crop",
                "photo_camera",
                "#FCE8E6",
                "#C5221F"
            ),
            (
                tr("Produktivitas &amp; Multitasking", "Productivity &amp; Multitasking"),
                tr("Produktivitas", "Productivity"),
                "Apple iPhone Pro",
                tr("Integrasi ekosistem terpadu, durabilitas material unggul, serta kestabilan multitasking profesional.", "Unified ecosystem integration, superior material durability, and pro multitasking stability."),
                2,
                f"data:image/jpeg;base64,{B64_BACK_IPHONE}" if B64_BACK_IPHONE else "https://images.unsplash.com/photo-1510557880182-3d4d3cba35a5?w=900&q=85&fit=crop",
                "work",
                "#E6F4EA",
                "#137333"
            ),
            (
                tr("Penggunaan Harian", "Daily Use"),
                tr("Harian", "Daily"),
                "Xiaomi Leica",
                tr("Desain ergonomis, efisiensi konsumsi daya sepanjang hari, dan keandalan komunikasi rutin.", "Ergonomic design, all-day power efficiency, and reliable everyday communication."),
                3,
                f"data:image/jpeg;base64,{B64_BACK_XIAOMI}" if B64_BACK_XIAOMI else "https://images.unsplash.com/photo-1601944179066-29786cb9d32a?w=900&q=85&fit=crop",
                "smartphone",
                "#FEF7E0",
                "#B06000"
            ),
            (
                tr("Efisiensi Anggaran", "Budget Efficiency"),
                tr("Ekonomis", "Budget"),
                "Infinix Zero Series",
                tr("Keseimbangan optimal antara spesifikasi fungsional dan efisiensi alokasi anggaran.", "Optimal balance between functional specifications and smart budget allocation."),
                4,
                f"data:image/jpeg;base64,{B64_BACK_INFINIX}" if B64_BACK_INFINIX else "https://images.unsplash.com/photo-1565849904461-04a58ad377e0?w=900&q=85&fit=crop",
                "savings",
                "#F3E8FF",
                "#7B1FA2"
            ),
        ]

        uc_row1 = st.columns(3, gap="medium")
        uc_row2 = st.columns(2, gap="medium")
        for uc_idx, (uc_full, uc_short, uc_brand, uc_desc, uc_val, uc_img, uc_icon, uc_bg, uc_fg) in enumerate(usage_cards_home):
            col_ctx = uc_row1[uc_idx] if uc_idx < 3 else uc_row2[uc_idx - 3]
            title_font_css = "font-family:'Great Vibes',cursive;font-size:1.82rem;font-weight:400;letter-spacing:0.01em;"
            with col_ctx:
                with st.container(key=f"usage_card_wrap_{uc_idx}"):
                    st.markdown(f"""
<div style="position:relative;height:160px;width:100%;overflow:hidden;border-radius:16px;">
<img class="fm-usage-img" src="{uc_img}" alt="{uc_short}" style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:center right;" />
<div style="position:absolute;inset:0;background:linear-gradient(90deg, rgba(255,255,255,0.97) 0%, rgba(255,255,255,0.88) 46%, rgba(255,255,255,0.3) 76%, rgba(255,255,255,0.04) 100%);"></div>
<div class="fm-usage-sheen"></div>
<div class="fm-usage-bar"></div>
<div class="fm-usage-text" style="position:absolute;top:22px;left:20px;z-index:3;max-width:64%;">
<div class="fm-usage-title" style="{title_font_css}color:#1E293B;line-height:1.18;">{uc_short}</div>
<div class="fm-usage-desc" style="font-size:0.78rem;color:#64748B;line-height:1.45;margin-top:8px;">{uc_desc}</div>
</div>
</div>
""", unsafe_allow_html=True)
                    if st.button(tr(f"Pilih {uc_short}", f"Select {uc_short}"), key=f"quick_usage_{uc_idx}", use_container_width=True):
                        st.session_state.usage_choice = uc_val
                        st.session_state.pop("radio_usage_input", None)
                        st.session_state.pop("search_notice", None)
                        w = build_user_weights(uc_val)
                        st.session_state.topsis_data = calculate_topsis(DF_SMARTPHONES, w)
                        st.session_state.show_results_loader = True
                        navigate("Hasil Rekomendasi")

        # =====================================================================
        # SECTION 1: CARA KERJA SMARTPICK (HOW IT WORKS)
        # =====================================================================
        st.markdown(f"""
<div class="calm-section-head fm-reveal" data-fm="fade-up" style="animation-duration:0.55s;">
<div class="fm-section-line"></div>
<div class="calm-section-title">{tr("Tahapan Pengambilan Keputusan", "Decision Making Workflow")}</div>
<div class="calm-section-sub">{tr("Alur komputasi sistematis dari konfigurasi preferensi pengguna hingga pemeringkatan alternatif optimal.", "Systematic computation flow from user preference configuration to optimal alternative ranking.")}</div>
</div>
""", unsafe_allow_html=True)

        steps_data = [
            ("01", tr("Konfigurasi Preferensi", "Preference Setup"), tr("Tentukan batasan anggaran finansial, skenario penggunaan dominan, dan prioritas kriteria perangkat.", "Set your financial budget limit, primary usage scenario, and device criteria priorities."), "tune", "#1A73E8", "#E8F0FE"),
            ("02", tr("Analisis Algoritma", "Algorithm Analysis"), tr("Sistem mengevaluasi matriks keputusan 7 kriteria menggunakan jarak Euclidean TOPSIS dan pengelompokan K-Means.", "The system evaluates a 7-criteria decision matrix using TOPSIS Euclidean distance and K-Means clustering."), "hub", "#E37400", "#FEF7E0"),
            ("03", tr("Hasil Pemeringkatan", "Ranking Results"), tr("Penyajian 10 alternatif perangkat dengan koefisien kedekatan relatif tertinggi secara transparan dan terukur.", "Presents the top 10 smartphone alternatives with the highest relative closeness coefficient."), "verified", "#1E8E3E", "#E6F4EA"),
        ]
        hw_cols = st.columns(3, gap="medium")
        for i, (num_str, title_str, desc_str, icon_str, fg_col, bg_col) in enumerate(steps_data):
            with hw_cols[i]:
                st.markdown(f"""
<div class="calm-card" style="padding:1.15rem 1.2rem;height:100%;">
<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:0.8rem;">
<div style="width:42px;height:42px;border-radius:12px;background:{bg_col};display:flex;align-items:center;justify-content:center;">
<span class="material-symbols-rounded" style="font-size:21px;color:{fg_col};">{icon_str}</span>
</div>
<span style="font-size:0.72rem;font-weight:700;letter-spacing:0.06em;color:{fg_col};background:{bg_col};padding:0.22rem 0.65rem;border-radius:999px;">{tr("LANGKAH", "STEP")} {num_str}</span>
</div>
<div style="font-size:1rem;font-weight:700;color:#202124;margin-bottom:0.35rem;">{title_str}</div>
<div style="font-size:0.81rem;color:#5F6368;line-height:1.52;">{desc_str}</div>
</div>
""", unsafe_allow_html=True)

        # =====================================================================
        # SECTION: KRITERIA PENILAIAN (7 CRITERIA)
        # =====================================================================
        st.markdown(f"""
<div class="calm-section-head fm-reveal" data-fm="blur-in" style="animation-duration:0.55s;">
<div class="fm-section-line"></div>
<div class="calm-section-title">{tr("Kriteria Penilaian Sistem", "System Evaluation Criteria")}</div>
<div class="calm-section-sub">{tr("Tujuh parameter teknis terstandarisasi yang diintegrasikan dalam matriks evaluasi multi-kriteria.", "Seven standardized technical parameters integrated into the multi-criteria evaluation matrix.")}</div>
</div>
""", unsafe_allow_html=True)

        CRITERIA_EN = {
            "price_idr": ("Device Price", "Cost efficiency and price alignment with your budget allocation."),
            "ram_gb": ("RAM Capacity", "Main memory capacity for smooth simultaneous app execution."),
            "storage_gb": ("Internal Storage", "Storage capacity for data, files, and system applications."),
            "clock_speed_ghz": ("Processor Clock", "CPU core clock frequency for fast data processing."),
            "battery_mah": ("Battery Capacity", "Battery power capacity to support all-day endurance."),
            "rear_camera_main_mp": ("Camera Resolution", "Primary optical sensor sharpness on the rear camera module."),
            "charging_watt": ("Charging Power", "Power transfer rate for fast charging support."),
        }

        # 7 Cards Grid
        crit_keys = list(CRITERIA.keys())

        # Row 1 (4 cards)
        row1 = st.columns(4)
        for i in range(4):
            k = crit_keys[i]
            c_item = CRITERIA[k]
            c_name = tr(c_item['name'], CRITERIA_EN[k][0])
            c_desc = tr(c_item['desc'], CRITERIA_EN[k][1])
            with row1[i]:
                st.markdown(f"""
<div class="gm-card" style="height: 100%; padding: 0.75rem 0.9rem; margin-bottom: 0.5rem;">
<div style="display: flex; align-items: center; gap: 0.35rem; margin-bottom: 0.35rem;">
<span class="material-symbols-rounded ms-card">{c_item['icon']}</span>
<span style="font-weight: 700; font-size: 0.86rem; color: #202124;">{i+1}. {c_name}</span>
</div>
<div style="font-size: 0.76rem; color: #3C4043; line-height: 1.38;">{c_desc}</div>
</div>
""", unsafe_allow_html=True)

        # Row 2 (3 cards)
        row2 = st.columns(3)
        for i in range(4, 7):
            k = crit_keys[i]
            c_item = CRITERIA[k]
            c_name = tr(c_item['name'], CRITERIA_EN[k][0])
            c_desc = tr(c_item['desc'], CRITERIA_EN[k][1])
            with row2[i - 4]:
                st.markdown(f"""
<div class="gm-card" style="height: 100%; padding: 0.75rem 0.9rem; margin-bottom: 0.5rem;">
<div style="display: flex; align-items: center; gap: 0.35rem; margin-bottom: 0.35rem;">
<span class="material-symbols-rounded ms-card">{c_item['icon']}</span>
<span style="font-weight: 700; font-size: 0.86rem; color: #202124;">{i+1}. {c_name}</span>
</div>
<div style="font-size: 0.76rem; color: #3C4043; line-height: 1.38;">{c_desc}</div>
</div>
""", unsafe_allow_html=True)

        # =====================================================================
        # SECTION 3: HIGHLIGHT TOP 3 SMARTPHONE TERATAS (DARI DATASET)
        # =====================================================================
        st.markdown(f"""
<div class="calm-section-head fm-reveal" data-fm="fade-up" style="animation-duration:0.55s;">
<div class="fm-section-line"></div>
<div class="calm-section-title">{tr("Tiga Perangkat Rekomendasi Teratas", "Top Three Recommended Devices")}</div>
</div>
""", unsafe_allow_html=True)

        rank_themes = [
            (tr("#1 Utama", "#1 Top Pick"), "#F9AB00", "#FEF7E0", "#B06000"),
            (tr("#2 Alternatif", "#2 Runner-up"), "#1A73E8", "#E8F0FE", "#1967D2"),
            (tr("#3 Alternatif", "#3 Alternative"), "#34A853", "#E6F4EA", "#137333"),
        ]
        top3_pairs = [(p.get("model", ""), p.get("smartphone_brand", "")) for p in top3_home]
        if any((str(m), str(b)) not in _IMG_MEMORY_CACHE for (m, b) in top3_pairs):
            global_load_box.markdown(
                render_loading_overlay_html(
                    title=tr("Memuat Perangkat Unggulan", "Loading Top Devices"),
                    steps=(
                        tr("Menyiapkan data perangkat teratas...", "Preparing top device data..."),
                        tr("Mengambil gambar smartphone resmi...", "Fetching official smartphone images..."),
                        tr("Menampilkan pratinjau Beranda...", "Rendering Home preview..."),
                    ),
                ),
                unsafe_allow_html=True,
            )
            prefetch_phone_images(top3_pairs)
            global_load_box.empty()

        t3_cols = st.columns(3, gap="medium")
        for idx, phone_row in enumerate(top3_home):
            badge_lbl, accent_col, tint_bg, tint_fg = rank_themes[idx]
            brand_raw = str(phone_row.get("smartphone_brand", ""))
            brand_title = brand_raw.title()
            fb_url = BRAND_PHONE_IMAGES.get(brand_raw.strip().lower(), DEFAULT_PHONE_IMAGE)
            img_url = phone_row.get("_img_url") or fb_url
            score_pct = float(phone_row.get("nilai_preferensi", 0)) * 100.0
            price_str = format_rupiah(phone_row["price_idr"])
            ram_str = f"{int(phone_row['ram_gb'])} GB RAM"
            rom_val = int(phone_row['storage_gb'])
            rom_str = "1 TB" if rom_val >= 1024 else f"{rom_val} GB"
            bat_str = f"{int(phone_row['battery_mah']):,} mAh"
            with t3_cols[idx]:
                st.markdown(f"""
<div class="calm-card" style="padding:1rem 1.05rem;">
<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:0.75rem;">
<span style="font-size:0.72rem;font-weight:700;background:{tint_bg};color:{tint_fg};padding:0.22rem 0.65rem;border-radius:999px;border:1px solid rgba(0,0,0,0.04);">{badge_lbl}</span>
<span style="font-size:0.74rem;font-weight:600;color:#5F6368;">{tr("Skor", "Score")} {score_pct:.1f}%</span>
</div>
<div style="height:142px;border-radius:14px;background:radial-gradient(circle at center,#FFFFFF 0%,#F8FAFC 100%);border:1px solid #F1F5F9;display:flex;align-items:center;justify-content:center;padding:0.75rem;margin-bottom:0.8rem;">
<img src="{img_url}" alt="{phone_row['model']}" loading="lazy" style="max-height:118px;max-width:100%;object-fit:contain;" />
</div>
<div style="font-size:0.7rem;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;color:#5F6368;">{brand_title}</div>
<div style="font-size:0.95rem;font-weight:700;color:#202124;line-height:1.3;min-height:2.45rem;margin:0.15rem 0 0.3rem 0;">{phone_row['model']}</div>
<div style="font-size:1.05rem;font-weight:700;color:#1A73E8;margin-bottom:0.55rem;">{price_str}</div>
<div style="display:flex;flex-wrap:wrap;gap:0.3rem;">
<span class="spec-chip">{ram_str}</span>
<span class="spec-chip">{rom_str}</span>
<span class="spec-chip">{bat_str}</span>
</div>
</div>
""", unsafe_allow_html=True)
                if st.button(tr("Lihat Analisis Detail", "View Detailed Analysis"), icon=":material/open_in_new:", use_container_width=True, key=f"home_top3_btn_{idx}", type="secondary"):
                    navigate("Detail", phone_model=phone_row["model"])

        # =====================================================================
        # SECTION 2: BRAND POPULER / BRAND SHOWCASE
        # =====================================================================
        st.markdown(f"""
<div class="calm-section-head fm-reveal" data-fm="slide-right" style="animation-duration:0.55s;">
<div class="fm-section-line"></div>
<div class="calm-section-title">{tr("Distribusi Produsen Global", "Global Brand Distribution")}</div>
</div>
""", unsafe_allow_html=True)

        showcase_brands = [
            ("Samsung", "samsung", "1428A0", True),
            ("Apple", "apple", "202124", True),
            ("Xiaomi", "xiaomi", "FF6900", True),
            ("OPPO", "oppo", "1D8A4E", True),
            ("Vivo", "vivo", "415FFF", True),
            ("Realme", "realme", "E5A500", False),
            ("POCO", "poco", "D99B00", False),
            ("OnePlus", "oneplus", "EB0028", True),
            ("Motorola", "motorola", "5C92FA", True),
            ("Infinix", "infinix", "16A34A", False),
            ("Tecno", "tecno", "2563EB", False),
            ("iQOO", "iqoo", "EA580C", False),
        ]
        brand_items_html = []
        for b_name, b_key, b_hex, has_cdn in showcase_brands:
            cnt = brand_counts.get(b_key, 0)
            if has_cdn:
                logo_html = (
                    f'<div style="width:36px;height:36px;border-radius:10px;background:#F8FAFC;border:1px solid #E2E8F0;display:flex;align-items:center;justify-content:center;flex-shrink:0;">'
                    f'<img src="https://cdn.simpleicons.org/{b_key}/{b_hex}" width="18" height="18" alt="{b_name}" loading="lazy" style="object-fit:contain;" />'
                    f'</div>'
                )
            else:
                monogram = b_name[:2].upper()
                logo_html = (
                    f'<div style="width:36px;height:36px;border-radius:10px;background:#{b_hex}15;border:1px solid #{b_hex}30;display:flex;align-items:center;justify-content:center;flex-shrink:0;font-weight:800;font-size:0.75rem;color:#{b_hex};">'
                    f'{monogram}'
                    f'</div>'
                )
            brand_items_html.append(
                f'<div class="brand-chip">'
                f'{logo_html}'
                f'<div style="min-width:0;">'
                f'<div style="font-size:0.86rem;font-weight:700;color:#202124;line-height:1.2;">{b_name}</div>'
                f'<div style="font-size:0.72rem;color:#5F6368;">{cnt} {tr("model", "models")}</div>'
                f'</div>'
                f'</div>'
            )
        st.markdown(f"""
<div style="background:rgba(255,255,255,0.75);backdrop-filter:blur(8px);border:1px solid #E2E8F0;border-radius:20px;padding:1rem;display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:0.65rem;">
{''.join(brand_items_html)}
</div>
""", unsafe_allow_html=True)

        # =====================================================================
        # SECTION 5: FAQ SINGKAT (ACCORDION)
        # =====================================================================
        st.markdown(f"""
<div class="calm-section-head fm-reveal" data-fm="fade-up" style="animation-duration:0.55s;">
<div class="fm-section-line"></div>
<div class="calm-section-title">{tr("Pertanyaan yang Sering Diajukan", "Frequently Asked Questions")}</div>
<div class="calm-section-sub">{tr("Penjelasan komprehensif mengenai landasan teori, metodologi komputasi, dan validitas hasil rekomendasi.", "Comprehensive explanation of theoretical foundations, computation methodology, and result validity.")}</div>
</div>
""", unsafe_allow_html=True)

        faq_c1, faq_c2 = st.columns(2, gap="medium")
        with faq_c1:
            with st.expander(tr("Bagaimana metode TOPSIS diimplementasikan dalam sistem ini?", "How is the TOPSIS method implemented in this system?")):
                st.write(tr("TOPSIS (*Technique for Order of Preference by Similarity to Ideal Solution*) adalah metode pengambilan keputusan multi-kriteria yang menentukan alternatif optimal dengan menghitung jarak Euclidean terpendek terhadap **solusi ideal positif** (spesifikasi terbaik) dan jarak terjauh terhadap **solusi ideal negatif**.", "TOPSIS (*Technique for Order of Preference by Similarity to Ideal Solution*) is a multi-criteria decision-making method that determines the optimal alternative by computing the shortest Euclidean distance to the **positive ideal solution** and the farthest distance from the **negative ideal solution**."))
            with st.expander(tr("Apa peran algoritma K-Means Clustering dalam analisis perangkat?", "What is the role of K-Means Clustering in device analysis?")):
                st.write(tr("K-Means Clustering digunakan untuk memetakan **758 perangkat smartphone** ke dalam dua klaster homogen (*Flagship Tier* dan *Mid-Range Tier*) berdasarkan vektor 7 fitur teknis guna mempertegas diferensiasi kelas spesifikasi.", "K-Means Clustering maps **758 smartphones** into two homogeneous clusters (*Flagship Tier* and *Mid-Range Tier*) based on 7 technical feature vectors to clarify specification tiers."))
        with faq_c2:
            with st.expander(tr("Berapa durasi komputasi yang dibutuhkan untuk menghasilkan rekomendasi?", "How fast is the computation to generate recommendations?")):
                st.write(tr("Kalkulasi matematis yang mencakup normalisasi matriks, pembobotan kriteria, dan pemeringkatan TOPSIS dieksekusi secara *real-time* dalam waktu **kurang dari 1 detik** langsung pada peramban pengguna.", "Matrix normalization, criteria weighting, and TOPSIS ranking are executed in *real-time* in **less than 1 second** directly in the user's browser."))
            with st.expander(tr("Bagaimana tingkat objektivitas dan akurasi hasil rekomendasi?", "How objective and accurate are the recommendation results?")):
                st.write(tr("Hasil pemeringkatan bersifat objektif dan bebas dari bias komersial, dihitung murni secara kuantitatif berdasarkan **data spesifikasi teknis numerik** (Harga, RAM, Penyimpanan, Frekuensi Prosesor, Kapasitas Baterai, Kamera, dan Daya Pengisian) dengan bobot terstandarisasi.", "Rankings are completely objective and free from commercial bias, calculated purely quantitatively from **numeric technical specifications** (Price, RAM, Storage, CPU Clock Speed, Battery, Camera, and Charging Power) with standardized weights."))

        st.markdown("<div style='margin-bottom: 1.05rem;'></div>", unsafe_allow_html=True)

        # Bottom Banner (Clean native container)
        with st.container(border=True):
            b_c1, b_c2 = st.columns([7.5, 2.5])
            with b_c1:
                st.markdown(f"""
<div style="font-size: 0.98rem; font-weight: 700; color: #202124; margin-top: 0.35rem;">
{tr("Siap Melakukan Analisis Pemilihan Smartphone?", "Ready to Analyze Your Next Smartphone?")}
</div>
""", unsafe_allow_html=True)
            with b_c2:
                if st.button(tr("Cari Rekomendasi", "Find Recommendations"), icon=":material/arrow_forward:", type="primary", use_container_width=True, key="btn_cta_bottom"):
                    navigate("Cari Rekomendasi")

    # =============================================================================
    # SCREEN: KATALOG (BAR KATEGORI & ISI LENGKAP SMARTPHONE)
    # =============================================================================
    elif st.session_state.nav_page in ["Katalog", "Katalog Hape"]:
        st.markdown(f"""
            <div style="margin-bottom: 0.95rem;">
                <div style="display: inline-flex; align-items: center; gap: 0.4rem; margin-bottom: 0.25rem;">
                    <span style="width: 7px; height: 7px; border-radius: 50%; background: #4285F4;"></span>
                    <span style="width: 7px; height: 7px; border-radius: 50%; background: #EA4335;"></span>
                    <span style="width: 7px; height: 7px; border-radius: 50%; background: #FBBC05;"></span>
                    <span style="width: 7px; height: 7px; border-radius: 50%; background: #34A853;"></span>
                    <span style="font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: #5F6368; margin-left: 0.2rem;">{tr("Katalog Lengkap", "Full Catalog")}</span>
                </div>
                <h2 style="font-size: 1.55rem; font-weight: 700; color: #202124; margin: 0 0 0.22rem 0; letter-spacing: -0.015em;">
                    {tr("Katalog Smartphone", "Smartphone Catalog")}
                </h2>
            </div>
        """, unsafe_allow_html=True)

        if "catalog_cat_filter" not in st.session_state:
            st.session_state.catalog_cat_filter = "Semua"

        # Bar 1: Kategori Pills Filter
        cat_options = [
            ("Semua", "apps", len(DF_SMARTPHONES)),
            ("Performa & Gaming", "sports_esports", int((DF_SMARTPHONES["ram_gb"] >= 12).sum())),
            ("Fotografi & Konten", "photo_camera", int((DF_SMARTPHONES["rear_camera_main_mp"] >= 50).sum())),
            ("Daya Baterai Tinggi", "battery_charging_full", int((DF_SMARTPHONES["battery_mah"] >= 5000).sum())),
            ("Segmen Flagship", "diamond", int((DF_SMARTPHONES["price_idr"] >= 10000000).sum())),
            ("Segmen Ekonomis", "savings", int((DF_SMARTPHONES["price_idr"] <= 3000000).sum())),
        ]

        cat_cols = st.columns(len(cat_options), gap="small")
        cat_label_en = {
            "Semua": "All",
            "Performa & Gaming": "Performance & Gaming",
            "Fotografi & Konten": "Photography & Content",
            "Daya Baterai Tinggi": "High Battery",
            "Segmen Flagship": "Flagship Tier",
            "Segmen Ekonomis": "Budget Tier",
        }
        for c_idx, (cat_label, cat_ico, count_val) in enumerate(cat_options):
            is_active = (st.session_state.catalog_cat_filter == cat_label)
            btn_type = "primary" if is_active else "secondary"
            disp_cat = tr(cat_label, cat_label_en.get(cat_label, cat_label))
            with cat_cols[c_idx]:
                if st.button(f"{disp_cat} ({count_val})", key=f"btn_cat_page_{c_idx}", type=btn_type, use_container_width=True):
                    st.session_state.catalog_cat_filter = cat_label
                    st.session_state.catalog_page_num = 1
                    st.rerun()

        # Filter the dataframe based on chosen category
        df_filtered = DF_SMARTPHONES.copy()
        if st.session_state.catalog_cat_filter == "Performa & Gaming":
            df_filtered = df_filtered[df_filtered["ram_gb"] >= 12]
        elif st.session_state.catalog_cat_filter == "Fotografi & Konten":
            df_filtered = df_filtered[df_filtered["rear_camera_main_mp"] >= 50]
        elif st.session_state.catalog_cat_filter == "Daya Baterai Tinggi":
            df_filtered = df_filtered[df_filtered["battery_mah"] >= 5000]
        elif st.session_state.catalog_cat_filter == "Segmen Flagship":
            df_filtered = df_filtered[df_filtered["price_idr"] >= 10000000]
        elif st.session_state.catalog_cat_filter == "Segmen Ekonomis":
            df_filtered = df_filtered[df_filtered["price_idr"] <= 3000000]

        # Reset brand logo filter if present
        if "catalog_brand_logo" in st.session_state:
            st.session_state.catalog_brand_logo = "all"

        st.markdown("<div style='margin-bottom: 1.25rem;'></div>", unsafe_allow_html=True)

        # Bar 3: Search input + Counter
        search_c1, search_c2 = st.columns([8.2, 3.8], gap="medium")
        with search_c1:
            q_search = st.text_input(tr("Cari model smartphone:", "Search smartphone model:"), placeholder=tr("Pencarian model atau spesifikasi (contoh: Galaxy S24, iPhone 15, Reno, Poco F6...)", "Search model or specs (e.g., Galaxy S24, iPhone 15, Reno, Poco F6...)"), key="catalog_phone_search", label_visibility="collapsed")

        q_clean = q_search.strip()
        if st.session_state.get("_last_catalog_search", "") != q_clean:
            st.session_state._last_catalog_search = q_clean
            st.session_state.catalog_page_num = 1

        if q_clean:
            df_filtered = df_filtered[
                df_filtered["model"].str.contains(q_clean, case=False, na=False, regex=False)
                | df_filtered["smartphone_brand"].str.contains(q_clean, case=False, na=False, regex=False)
            ]

        with search_c2:
            st.markdown(f"<div style='font-size:0.86rem;font-weight:700;color:#1A73E8;padding-top:0.45rem;text-align:right;'>{tr(f'Menampilkan {len(df_filtered)} perangkat', f'Showing {len(df_filtered)} devices')}</div>", unsafe_allow_html=True)

        st.markdown("<div style='margin-bottom: 0.65rem;'></div>", unsafe_allow_html=True)

        # Pagination / Limit display to keep page fast
        total_items = len(df_filtered)
        items_per_page = 24
        if "catalog_page_num" not in st.session_state:
            st.session_state.catalog_page_num = 1

        total_pages = max(1, (total_items + items_per_page - 1) // items_per_page)
        curr_page = min(st.session_state.catalog_page_num, total_pages)
        start_idx = (curr_page - 1) * items_per_page
        end_idx = min(start_idx + items_per_page, total_items)

        display_phones = df_filtered.iloc[start_idx:end_idx].to_dict("records")
        if display_phones:
            cat_pairs = [(p.get("model", ""), p.get("smartphone_brand", "")) for p in display_phones]
            if any((str(m), str(b)) not in _IMG_MEMORY_CACHE for (m, b) in cat_pairs):
                global_load_box.markdown(
                    render_loading_overlay_html(
                        title=tr("Memuat Daftar Smartphone", "Loading Smartphone Catalog"),
                        steps=(
                            tr("Menyiapkan spesifikasi perangkat...", "Preparing device specifications..."),
                            tr("Mengunduh gambar perangkat smartphone...", "Fetching smartphone images..."),
                            tr("Menyusun tampilan katalog...", "Building catalog view..."),
                        ),
                    ),
                    unsafe_allow_html=True,
                )
                t_start = time.time()
                prefetch_phone_images(cat_pairs)
                elapsed = time.time() - t_start
                if elapsed < 0.6:
                    time.sleep(0.6 - elapsed)
                global_load_box.empty()

            grid_cols = st.columns(4, gap="medium")
            for p_idx, phone in enumerate(display_phones):
                b_raw = str(phone.get("smartphone_brand", "")).strip()
                b_name = b_raw.title()
                p_model = str(phone.get("model", ""))
                p_price = format_rupiah(phone.get("price_idr", 0))
                p_ram = f"{int(phone.get('ram_gb', 0))} GB"
                p_rom = f"{int(phone.get('storage_gb', 0))} GB"
                p_bat = f"{int(phone.get('battery_mah', 0)):,} mAh"
                p_cam = f"{int(phone.get('rear_camera_main_mp', 0))} MP"
                fb_img = BRAND_PHONE_IMAGES.get(b_raw.lower(), DEFAULT_PHONE_IMAGE)
                card_img = get_phone_image_url(p_model, b_raw)
                card_brand_logo = get_brand_logo_svg(b_raw)
                brand_badge_html = f'<div style="height:15px;display:flex;align-items:center;margin-bottom:0.25rem;">{card_brand_logo}</div>' if card_brand_logo else f'<div style="font-size:0.68rem;font-weight:700;color:#1A73E8;text-transform:uppercase;letter-spacing:0.04em;">{b_name}</div>'

                with grid_cols[p_idx % 4]:
                    st.markdown(f"""
<div class="calm-card" style="padding:0.95rem;margin-bottom:0.95rem;height:100%;display:flex;flex-direction:column;justify-content:space-between;">
<div>
<div style="height:125px;border-radius:12px;background:#F8FAFC;border:1px solid #F1F5F9;display:flex;align-items:center;justify-content:center;padding:0.5rem;margin-bottom:0.65rem;">
<img src="{card_img}" alt="{p_model}" loading="lazy" style="max-height:105px;max-width:100%;object-fit:contain;" />
</div>
{brand_badge_html}
<div style="font-size:0.9rem;font-weight:700;color:#1E293B;line-height:1.25;margin:0.15rem 0 0.35rem 0;min-height:2.25rem;">{p_model}</div>
<div style="font-size:1.02rem;font-weight:700;color:#0F172A;margin-bottom:0.55rem;">{p_price}</div>
</div>
<div>
<div style="display:flex;flex-wrap:wrap;gap:0.25rem;margin-bottom:0.65rem;">
<span class="spec-chip" style="font-size:0.68rem;padding:0.15rem 0.45rem;">{p_ram}/{p_rom}</span>
<span class="spec-chip" style="font-size:0.68rem;padding:0.15rem 0.45rem;">{p_bat}</span>
<span class="spec-chip" style="font-size:0.68rem;padding:0.15rem 0.45rem;">{p_cam}</span>
</div>
</div>
</div>
""", unsafe_allow_html=True)
                    if st.button(tr("Lihat Detail", "View Details"), key=f"btn_cat_det_pg_{p_idx}", use_container_width=True, type="secondary"):
                        navigate("Detail", phone_model=p_model)

            # Pagination bar if more than 1 page
            if total_pages > 1:
                st.markdown("<div style='margin: 1rem 0 0.5rem 0;'></div>", unsafe_allow_html=True)
                p_c1, p_c2, p_c3 = st.columns([2, 6, 2])
                with p_c1:
                    if st.button(tr("← Sebelumnya", "← Previous"), key="btn_pg_prev", disabled=(curr_page <= 1), use_container_width=True):
                        st.session_state.catalog_page_num = max(1, curr_page - 1)
                        st.rerun()
                with p_c2:
                    st.markdown(f"<div style='text-align:center;font-size:0.85rem;color:#5F6368;padding-top:0.5rem;'>{tr(f'Halaman {curr_page} dari {total_pages} ({total_items} smartphone)', f'Page {curr_page} of {total_pages} ({total_items} smartphones)')}</div>", unsafe_allow_html=True)
                with p_c3:
                    if st.button(tr("Berikutnya →", "Next →"), key="btn_pg_next", disabled=(curr_page >= total_pages), use_container_width=True):
                        st.session_state.catalog_page_num = min(total_pages, curr_page + 1)
                        st.rerun()
        else:
            st.info(tr("Tidak ditemukan perangkat yang memenuhi kriteria filter atau kata kunci pencarian yang dimasukkan.", "No devices matched the selected filter or search keyword."))

    # =============================================================================
    # SCREEN 2: CARI REKOMENDASI (FORM)
    # =============================================================================
    elif st.session_state.nav_page == "Cari Rekomendasi":
        st.markdown("""
<style>
div[data-testid="stVerticalBlockBorderWrapper"]:has(div.st-key-radio_budget_input),
div[data-testid="stVerticalBlockBorderWrapper"]:has(div.st-key-radio_usage_input),
div[data-testid="stVerticalBlockBorderWrapper"]:has(div.st-key-cb_p1) {
    background: rgba(255, 255, 255, 0.84) !important;
    backdrop-filter: blur(14px) saturate(160%) !important;
    -webkit-backdrop-filter: blur(14px) saturate(160%) !important;
    border: 1px solid rgba(255, 255, 255, 0.92) !important;
    border-radius: 22px !important;
    box-shadow: 0 10px 30px rgba(26, 115, 232, 0.06), 0 2px 8px rgba(15, 23, 42, 0.04) !important;
    transition: transform 0.32s cubic-bezier(0.22, 1.4, 0.36, 1), box-shadow 0.3s ease !important;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(div.st-key-radio_budget_input):hover,
div[data-testid="stVerticalBlockBorderWrapper"]:has(div.st-key-radio_usage_input):hover,
div[data-testid="stVerticalBlockBorderWrapper"]:has(div.st-key-cb_p1):hover {
    transform: translateY(-3px) !important;
    box-shadow: 0 16px 36px rgba(26, 115, 232, 0.10), 0 4px 12px rgba(15, 23, 42, 0.05) !important;
}
div.st-key-radio_budget_input div[role="radiogroup"] label,
div.st-key-radio_usage_input div[role="radiogroup"] label,
div[class*="st-key-cb_p"] label {
    border-radius: 14px !important;
    transition: transform 0.25s cubic-bezier(0.22, 1.4, 0.36, 1), background-color 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease !important;
}
div.st-key-radio_budget_input div[role="radiogroup"] label:hover,
div.st-key-radio_usage_input div[role="radiogroup"] label:hover {
    transform: translateX(4px) !important;
    box-shadow: 0 4px 12px rgba(26, 115, 232, 0.08) !important;
}
div[class*="st-key-cb_p"] label:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 4px 12px rgba(26, 115, 232, 0.08) !important;
}
</style>
""", unsafe_allow_html=True)
        st.markdown(f"""
            <div style="margin-bottom: 0.95rem;">
                <div style="display: inline-flex; align-items: center; gap: 0.4rem; margin-bottom: 0.25rem;">
                    <span style="width: 7px; height: 7px; border-radius: 50%; background: #4285F4;"></span>
                    <span style="width: 7px; height: 7px; border-radius: 50%; background: #EA4335;"></span>
                    <span style="width: 7px; height: 7px; border-radius: 50%; background: #FBBC05;"></span>
                    <span style="width: 7px; height: 7px; border-radius: 50%; background: #34A853;"></span>
                    <span style="font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: #5F6368; margin-left: 0.2rem;">{tr("Parameter Masukan Pengguna", "User Input Parameters")}</span>
                </div>
                <h2 style="font-size: 1.55rem; font-weight: 700; color: #202124; margin: 0 0 0.22rem 0; letter-spacing: -0.015em;">
                    {tr("Konfigurasi Kriteria Rekomendasi", "Configure Recommendation Criteria")}
                </h2>
                <p style="font-size: 0.86rem; color: #5F6368; max-width: 720px; line-height: 1.48; margin: 0;">
                    {tr("Tentukan batasan anggaran finansial, skenario operasional utama, dan bobot prioritas parameter spesifikasi perangkat.", "Set your budget limit, primary usage scenario, and priority weights for device specifications.")}
                </p>
            </div>
        """, unsafe_allow_html=True)

        # Question 1 & Question 2 side by side for laptop viewport fit!
        q_col1, q_col2 = st.columns(2, gap="medium")

        with q_col1:
            with st.container(border=True):
                st.markdown(f"""
                    <div style="display: flex; align-items: center; gap: 0.55rem; margin-bottom: 0.55rem;">
                        <div style="width: 28px; height: 28px; border-radius: 8px; background: #E8F0FE; color: #1A73E8; display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 0.82rem; flex-shrink: 0;">1</div>
                        <div>
                            <div style="font-size: 0.95rem; font-weight: 700; color: #202124; line-height: 1.25;">{tr("Rentang Anggaran", "Budget Range")}</div>
                            <div style="font-size: 0.77rem; color: #5F6368;">{tr("Batasan alokasi dana pengadaan perangkat (Rupiah).", "Budget allocation limit for the device (IDR).")}</div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

                budget_options = [
                    tr(":material/savings:  Di bawah Rp 2.000.000", ":material/savings:  Under Rp 2,000,000"),
                    ":material/payments:  Rp 2.000.000 – Rp 3.000.000",
                    ":material/account_balance_wallet:  Rp 3.000.000 – Rp 5.000.000",
                    ":material/diamond:  Rp 5.000.000 – Rp 8.000.000",
                    tr(":material/workspace_premium:  Di atas Rp 8.000.000", ":material/workspace_premium:  Above Rp 8,000,000"),
                ]

                if not isinstance(st.session_state.get("radio_budget_input"), int):
                    st.session_state.pop("radio_budget_input", None)
                curr_b_idx = min(max(0, int(st.session_state.budget_choice)), len(budget_options) - 1)
                sel_b_idx = st.radio(
                    tr("Pilih Anggaran", "Select Budget"),
                    options=list(range(len(budget_options))),
                    format_func=lambda idx: budget_options[idx],
                    index=curr_b_idx,
                    label_visibility="collapsed",
                    key="radio_budget_input"
                )
                st.session_state.budget_choice = int(sel_b_idx)

        with q_col2:
            with st.container(border=True):
                st.markdown(f"""
                    <div style="display: flex; align-items: center; gap: 0.55rem; margin-bottom: 0.55rem;">
                        <div style="width: 28px; height: 28px; border-radius: 8px; background: #E8F0FE; color: #1A73E8; display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 0.82rem; flex-shrink: 0;">2</div>
                        <div>
                            <div style="font-size: 0.95rem; font-weight: 700; color: #202124; line-height: 1.25;">{tr("Kebutuhan Utama", "Primary Usage")}</div>
                            <div style="font-size: 0.77rem; color: #5F6368;">{tr("Skenario penggunaan dominan untuk penyesuaian bobot kriteria.", "Primary usage scenario to adjust criteria weights.")}</div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

                usage_options = [
                    tr(":material/sports_esports:  Performa Tinggi & Komputasi Grafis (Gaming)", ":material/sports_esports:  High Performance & Graphics (Gaming)"),
                    tr(":material/photo_camera:  Fotografi & Pembuatan Konten Kreatif", ":material/photo_camera:  Photography & Creative Content"),
                    tr(":material/work:  Produktivitas, Manajemen Dokumen & Multitasking", ":material/work:  Productivity, Documents & Multitasking"),
                    tr(":material/smartphone:  Kebutuhan Esensial & Komunikasi Harian", ":material/smartphone:  Essential Needs & Daily Communication"),
                    tr(":material/savings:  Efisiensi Anggaran & Nilai Ekonomis Optimal", ":material/savings:  Budget Efficiency & Best Value"),
                ]

                if not isinstance(st.session_state.get("radio_usage_input"), int):
                    st.session_state.pop("radio_usage_input", None)
                curr_u_idx = min(max(0, int(st.session_state.usage_choice)), len(usage_options) - 1)
                sel_u_idx = st.radio(
                    tr("Pilih Aktivitas", "Select Activity"),
                    options=list(range(len(usage_options))),
                    format_func=lambda idx: usage_options[idx],
                    index=curr_u_idx,
                    label_visibility="collapsed",
                    key="radio_usage_input"
                )
                st.session_state.usage_choice = int(sel_u_idx)

        # Question 3: Priority Checkboxes
        with st.container(border=True):
            st.markdown(f"""
                <div style="display: flex; align-items: center; gap: 0.55rem; margin-bottom: 0.55rem;">
                    <div style="width: 28px; height: 28px; border-radius: 8px; background: #E8F0FE; color: #1A73E8; display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 0.82rem; flex-shrink: 0;">3</div>
                    <div>
                        <div style="font-size: 0.95rem; font-weight: 700; color: #202124; line-height: 1.25;">{tr("Prioritas Spesifikasi Teknis", "Technical Specification Priorities")}</div>
                        <div style="font-size: 0.77rem; color: #5F6368;">{tr("Parameter teknis yang diprioritaskan dalam pembobotan evaluasi.", "Technical parameters prioritized in evaluation weighting.")}</div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

            p1, p2, p3 = st.columns(3)
            with p1:
                st.checkbox(tr(":material/memory:  Frekuensi Komputasi Prosesor", ":material/memory:  Processor Clock Speed"), value=True, key="cb_p1")
                st.checkbox(tr(":material/photo_camera:  Resolusi Sensor Kamera", ":material/photo_camera:  Camera Sensor Resolution"), value=False, key="cb_p2")
            with p2:
                st.checkbox(tr(":material/storage:  Kapasitas RAM & Penyimpanan", ":material/storage:  RAM & Storage Capacity"), value=False, key="cb_p3")
                st.checkbox(tr(":material/battery_charging_full:  Kapasitas Baterai & Daya Pengisian", ":material/battery_charging_full:  Battery & Fast Charging"), value=False, key="cb_p4")
            with p3:
                st.checkbox(tr(":material/sell:  Efisiensi Harga Ekonomis", ":material/sell:  Budget Price Efficiency"), value=False, key="cb_p5")
                st.checkbox(tr(":material/signal_cellular_alt:  Dukungan Jaringan 5G", ":material/signal_cellular_alt:  5G Network Support"), value=False, key="cb_p6")

        # Action Buttons
        ab1, ab2 = st.columns([3, 7])
        with ab1:
            st.button(
                tr("Reset Preferensi", "Reset Preferences"),
                icon=":material/restart_alt:",
                use_container_width=True,
                key="btn_reset",
                on_click=_reset_search_preferences,
            )
        with ab2:
            if st.button(tr("Hitung Rekomendasi", "Calculate Recommendations"), icon=":material/search:", type="primary", use_container_width=True, key="btn_calc"):
                df_pool = DF_SMARTPHONES.copy()
                b_idx = st.session_state.budget_choice
                u_idx = st.session_state.usage_choice

                if b_idx == 0:
                    df_pool = df_pool[df_pool["price_idr"] < 2000000]
                elif b_idx == 1:
                    df_pool = df_pool[(df_pool["price_idr"] >= 2000000) & (df_pool["price_idr"] <= 3000000)]
                elif b_idx == 2:
                    df_pool = df_pool[(df_pool["price_idr"] >= 3000000) & (df_pool["price_idr"] <= 5000000)]
                elif b_idx == 3:
                    df_pool = df_pool[(df_pool["price_idr"] >= 5000000) & (df_pool["price_idr"] <= 8000000)]
                elif b_idx == 4:
                    df_pool = df_pool[df_pool["price_idr"] >= 8000000]

                priorities = {
                    "cpu": st.session_state.get("cb_p1", True),
                    "camera": st.session_state.get("cb_p2", False),
                    "ram_storage": st.session_state.get("cb_p3", False),
                    "battery": st.session_state.get("cb_p4", False),
                    "price": st.session_state.get("cb_p5", False),
                    "5g": st.session_state.get("cb_p6", False),
                }

                notice_msg = None
                if priorities["5g"] and "has_5g" in df_pool.columns:
                    df_5g = df_pool[df_pool["has_5g"].astype(bool)]
                    if len(df_5g) > 0:
                        df_pool = df_5g
                    else:
                        notice_msg = tr(
                            "Tidak ada perangkat 5G pada rentang anggaran ini; menampilkan seluruh perangkat pada rentang anggaran terpilih.",
                            "No 5G devices found in this budget range; showing all devices within the selected budget.",
                        )

                if len(df_pool) == 0:
                    df_pool = DF_SMARTPHONES.copy()
                    notice_msg = tr(
                        "Rentang filter tidak menghasilkan kandidat; menampilkan seluruh basis data perangkat.",
                        "Filter criteria returned no candidates; showing the full device dataset.",
                    )

                user_weights = build_user_weights(u_idx, priorities)
                results = calculate_topsis(df_pool, user_weights)
                st.session_state.topsis_data = results
                st.session_state.search_notice = notice_msg
                st.session_state.pop("search_phone_input", None)
                st.session_state.show_results_loader = True
                navigate("Hasil Rekomendasi")

    # =============================================================================
    # SCREEN 3: HASIL REKOMENDASI (TOP 10 CARDS)
    # =============================================================================
    elif st.session_state.nav_page == "Hasil Rekomendasi":
        if st.session_state.topsis_data is None or len(st.session_state.topsis_data) == 0:
            st.session_state.topsis_data = calculate_topsis(DF_SMARTPHONES, WEIGHTS_DICT)

        df_results = st.session_state.topsis_data
        total_found = len(df_results)
        top_n = min(10, total_found)

        # Title
        st.markdown(f"""
            <h2 style="font-size: 1.5rem; font-weight: 700; color: #202124; margin: 0 0 0.65rem 0; letter-spacing: -0.015em;">
                {tr("Daftar Hasil Rekomendasi", "Recommendation Results")}
            </h2>
        """, unsafe_allow_html=True)

        if st.session_state.get("search_notice"):
            st.info(st.session_state["search_notice"])

        # Professional Search Bar with Real-time Filtering
        search_col, stat_col = st.columns([7.5, 2.5])
        with search_col:
            search_query = st.text_input(
                tr("Cari Smartphone Rekomendasi", "Search Recommended Smartphones"),
                placeholder=tr("Saring hasil berdasarkan model, merek, prosesor, atau kapasitas memori...", "Filter results by model, brand, processor, or memory capacity..."),
                key="search_phone_input",
                label_visibility="collapsed"
            )

        sq = search_query.strip().lower()
        if sq:
            def matches(r):
                text_pool = f"{r['model']} {r['smartphone_brand']} {r.get('processor_name', '')} {r.get('processor_brand', '')} {int(r['ram_gb'])}gb {int(r['storage_gb'])}gb"
                if r.get('has_5g', False):
                    text_pool += " 5g"
                return sq in text_pool.lower()
            
            display_df = df_results[df_results.apply(matches, axis=1)]
        else:
            display_df = df_results.head(10)

        with stat_col:
            if sq:
                st.markdown(f"""
                    <div style="display: flex; justify-content: flex-end; align-items: center; height: 100%; padding-top: 0.2rem;">
                        <span class="gm-chip chip-accent" style="padding: 0.45rem 0.85rem; font-size: 0.8rem; font-weight: 600;">
                            {tr(f"Ditemukan {len(display_df)} Perangkat", f"Found {len(display_df)} Devices")}
                        </span>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div style="display: flex; justify-content: flex-end; align-items: center; height: 100%; padding-top: 0.2rem;">
                        <span class="gm-chip chip-neutral" style="padding: 0.45rem 0.85rem; font-size: 0.8rem; font-weight: 600;">
                            {tr(f"Top {min(10, total_found)} Rekomendasi Optimal", f"Top {min(10, total_found)} Optimal Picks")}
                        </span>
                    </div>
                """, unsafe_allow_html=True)

        st.markdown("<div style='margin-bottom: 0.65rem;'></div>", unsafe_allow_html=True)

        # Show spinning SmartPick loader right on Hasil Rekomendasi while resolving images in parallel
        show_loader = st.session_state.pop("show_results_loader", False)
        img_pairs = [(r["model"], r["smartphone_brand"]) for _, r in display_df.head(30).iterrows()]
        needs_prefetch = any((str(m), str(b)) not in _IMG_MEMORY_CACHE for (m, b) in img_pairs)
        if show_loader or needs_prefetch:
            global_load_box.markdown(
                render_loading_overlay_html(
                    title=tr("Memproses Rekomendasi", "Processing Recommendations"),
                    steps=(
                        tr("Menganalisis batasan kriteria dan anggaran...", "Analyzing criteria and budget limits..."),
                        tr("Menghitung matriks keputusan TOPSIS...", "Computing TOPSIS decision matrix..."),
                        tr("Menyusun pemeringkatan alternatif terbaik...", "Ranking the best smartphone alternatives..."),
                    ),
                ),
                unsafe_allow_html=True,
            )
            t_start = time.time()
            prefetch_phone_images(img_pairs)
            elapsed = time.time() - t_start
            if show_loader and elapsed < 0.85:
                time.sleep(0.85 - elapsed)
            global_load_box.empty()

        if len(display_df) == 0:
            st.markdown(f"""
                <div class="gm-card" style="text-align: center; padding: 2.5rem 1.5rem; margin: 1rem 0;">
                    <div style="font-size: 2.4rem; margin-bottom: 0.5rem;">🔍</div>
                    <div style="font-weight: 700; font-size: 1.15rem; color: #202124; margin-bottom: 0.3rem;">
                        {tr("Tidak Ditemukan Perangkat yang Sesuai", "No Matching Devices Found")}
                    </div>
                    <div style="color: #5F6368; font-size: 0.85rem; max-width: 480px; margin: 0 auto 1rem auto; line-height: 1.5;">
                        {tr(f'Penelusuran untuk <strong>"{search_query}"</strong> tidak menghasilkan kecocokan pada daftar rekomendasi aktif. Silakan sesuaikan kata kunci atau atur ulang preferensi kriteria.', f'Searching for <strong>"{search_query}"</strong> yielded no matches in the active recommendation list. Try another keyword or reset your search.')}
                    </div>
                </div>
            """, unsafe_allow_html=True)
            st.button(
                tr("← Reset Pencarian", "← Reset Search"),
                key="btn_clear_search",
                type="secondary",
                on_click=_clear_results_search,
            )
        else:
            def render_phone_card(row, idx):
                rank_num = int(row.get("ranking", idx + 1))
                card_key = f"top_card_{rank_num}" if rank_num in (1, 2, 3) else f"card_{rank_num}_{idx}"
                with st.container(border=True, key=card_key):
                    price_str = format_rupiah(row["price_idr"])

                    # Highlight
                    highlight = tr("Konfigurasi spesifikasi seimbang untuk kebutuhan komputasi harian", "Balanced specifications for reliable everyday computing")
                    if row.get("charging_watt", 0) >= 67:
                        highlight = tr("Dukungan teknologi pengisian daya baterai berkecepatan tinggi", "Supports ultra-fast battery charging technology")
                    elif row.get("rear_camera_main_mp", 0) >= 64:
                        highlight = tr("Resolusi sensor kamera tinggi untuk kebutuhan fotografi detail", "High-resolution camera sensor for detailed photography")
                    elif row.get("clock_speed_ghz", 0) >= 3.0:
                        highlight = tr("Frekuensi prosesor tinggi untuk pemrosesan komputasi intensif", "High CPU clock speed for intensive computing workloads")

                    brand_str = str(row.get("smartphone_brand", "")).title()
                    brand_raw = str(row.get("smartphone_brand", ""))
                    phone_mockup = render_smartphone_image_html(row['model'], brand_raw, width=68, height=88)
                    net_badge = "5G" if row.get("has_5g", False) else "4G LTE"
                    match_pct = max(0.0, min(100.0, float(row.get("nilai_preferensi", 0.0)) * 100.0))
                    match_pct_str = f"{match_pct:.2f}%"
                    bar_color = "#F9AB00" if rank_num == 1 else ("#E37400" if rank_num == 3 else "#1A73E8")
                    pct_color = "#B06000" if rank_num == 1 else ("#C25E00" if rank_num == 3 else "#1A73E8")

                    # Special card surface styling for Top 1, 2, 3 (clean, no medal emojis)
                    rank_marker = f"top-rank-{rank_num}" if rank_num in (1, 2, 3) else ""
                    if rank_num == 1:
                        left_badge = f'<span class="gm-chip rank-pill-1">{tr("Peringkat 1", "Rank 1")}</span>'
                        right_badge = f'<span class="gm-chip chip-success" style="font-weight: 600;">{tr("Rekomendasi Utama", "Top Pick")}</span>'
                        btn_type = "primary"
                    elif rank_num == 2:
                        left_badge = f'<span class="gm-chip rank-pill-2">{tr("Peringkat 2", "Rank 2")}</span>'
                        right_badge = f'<span class="gm-chip chip-neutral" style="background: rgba(255,255,255,0.8);">{net_badge}</span>'
                        btn_type = "secondary"
                    elif rank_num == 3:
                        left_badge = f'<span class="gm-chip rank-pill-3">{tr("Peringkat 3", "Rank 3")}</span>'
                        right_badge = f'<span class="gm-chip chip-neutral" style="background: rgba(255,255,255,0.8);">{net_badge}</span>'
                        btn_type = "secondary"
                    else:
                        left_badge = f'<span class="gm-chip chip-neutral" style="font-weight: 700; color: #202124;">{tr("Peringkat", "Rank")} {rank_num}</span>'
                        right_badge = f'<span class="gm-chip chip-neutral">{net_badge}</span>'
                        btn_type = "secondary"

                    st.markdown(f"""
                        <div class="{rank_marker}" style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.45rem;">
                            {left_badge}
                            {right_badge}
                        </div>
                        <div style="display: flex; gap: 0.75rem; align-items: flex-start; margin-bottom: 0.4rem; height: 92px;">
                            {phone_mockup}
                            <div style="flex: 1; min-width: 0;">
                                <div style="font-size: 0.68rem; color: #5F6368; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 0.1rem;">{brand_str}</div>
                                <div style="font-size: 0.96rem; font-weight: 700; color: #202124; line-height: 1.25; margin-bottom: 0.2rem; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; height: 2.4rem;">
                                    {row['model']}
                                </div>
                                <div style="font-size: 1.02rem; font-weight: 700; color: #1A73E8; letter-spacing: -0.01em;">
                                    {price_str}
                                </div>
                            </div>
                        </div>
                        <div style="font-size: 0.76rem; color: #3C4043; height: 2.1rem; line-height: 1.35; margin-bottom: 0.4rem; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;">
                            {highlight}
                        </div>
                        <div style="margin: 0.3rem 0 0.45rem 0;">
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.22rem;">
                                <span style="font-size: 0.71rem; font-weight: 500; color: #5F6368;">{tr("Tingkat Kesesuaian TOPSIS", "TOPSIS Match Score")}</span>
                                <span style="font-size: 0.78rem; font-weight: 700; color: {pct_color};">{match_pct_str}</span>
                            </div>
                            <div style="width: 100%; height: 5px; background: rgba(60, 64, 67, 0.1); border-radius: 999px; overflow: hidden;">
                                <div style="width: {match_pct:.2f}%; height: 100%; background: {bar_color}; border-radius: 999px;"></div>
                            </div>
                        </div>
                        <div class="spec-group" style="display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.32rem; margin: 0.35rem 0 0.6rem 0;">
                            <span class="spec-chip" style="justify-content: flex-start;"><span class="material-symbols-rounded ms-sm">speed</span> {row['clock_speed_ghz']} GHz</span>
                            <span class="spec-chip" style="justify-content: flex-start;"><span class="material-symbols-rounded ms-sm">memory</span> {int(row['ram_gb'])}GB / {int(row['storage_gb'])}GB</span>
                            <span class="spec-chip" style="justify-content: flex-start;"><span class="material-symbols-rounded ms-sm">battery_full</span> {int(row['battery_mah']):,} mAh • {int(row['charging_watt'])}W</span>
                            <span class="spec-chip" style="justify-content: flex-start;"><span class="material-symbols-rounded ms-sm">photo_camera</span> {int(row['rear_camera_main_mp'])} MP</span>
                        </div>
                    """, unsafe_allow_html=True)

                    if st.button(tr("Lihat Detail", "View Details"), icon=":material/open_in_new:", key=f"btn_card_detail_{idx}_{rank_num}", use_container_width=True, type=btn_type):
                        navigate("Detail", row["model"])

            display_count = len(display_df)
            grid_cols = st.columns(3)
            for idx in range(display_count):
                with grid_cols[idx % 3]:
                    render_phone_card(display_df.iloc[idx], idx)

    # =============================================================================
    # SCREEN 4: DETAIL SMARTPHONE
    # =============================================================================
    elif st.session_state.nav_page == "Detail":
        target_model = st.session_state.selected_phone
        results_df = st.session_state.topsis_data

        if results_df is None or len(results_df) == 0:
            results_df = calculate_topsis(DF_SMARTPHONES, WEIGHTS_DICT)
            st.session_state.topsis_data = results_df

        if target_model is None:
            target_model = results_df.iloc[0]["model"]

        if target_model in results_df["model"].values:
            lookup_df = results_df
        else:
            lookup_df = calculate_topsis(DF_SMARTPHONES, WEIGHTS_DICT)
            if target_model not in lookup_df["model"].values:
                target_model = lookup_df.iloc[0]["model"]

        item = lookup_df[lookup_df["model"] == target_model].iloc[0]

        det_pair = [(item["model"], item.get("smartphone_brand", ""))]
        if (str(item["model"]), str(item.get("smartphone_brand", ""))) not in _IMG_MEMORY_CACHE:
            global_load_box.markdown(
                render_loading_overlay_html(
                    title=tr("Memuat Detail Perangkat", "Loading Device Details"),
                    steps=(
                        tr("Mengambil spesifikasi teknis lengkap...", "Fetching full technical specifications..."),
                        tr("Memuat gambar perangkat...", "Loading device image..."),
                        tr("Menyiapkan analisis performa TOPSIS...", "Preparing TOPSIS performance analysis..."),
                    ),
                ),
                unsafe_allow_html=True,
            )
            prefetch_phone_images(det_pair)
            global_load_box.empty()

        rank_num = int(item["ranking"])
        score_val = float(item["nilai_preferensi"])
        d_pos_val = float(item["jarak_positif"])
        d_neg_val = float(item["jarak_negatif"])
        price_fmt = format_rupiah(item["price_idr"])
        cluster_val = int(item.get("cluster", 0))
        cluster_desc = "Kategori Flagship Berperforma Tinggi" if cluster_val == 0 else "Kategori Menengah Berefisiensi Optimal"
        tier_desc = "Flagship Tier" if cluster_val == 0 else "Mid-Range Tier"
        dist_val = f"{float(item.get('dist_centroid', 0.0821)):.4f}"
        brand_title = str(item.get("smartphone_brand", "")).title()

        return_page = st.session_state.get("detail_return_page", "Hasil Rekomendasi")
        if return_page in ["Katalog", "Katalog Hape"]:
            back_target = "Katalog"
            back_label = tr("← Kembali ke Katalog", "← Back to Catalog")
            breadcrumb_parent = tr("Katalog", "Catalog")
        elif return_page == "Beranda":
            back_target = "Beranda"
            back_label = tr("← Kembali ke Beranda", "← Back to Home")
            breadcrumb_parent = tr("Beranda", "Home")
        else:
            back_target = "Hasil Rekomendasi"
            back_label = tr("← Kembali ke Hasil Rekomendasi", "← Back to Results")
            breadcrumb_parent = tr("Hasil Rekomendasi", "Results")

        # Back Navigation Row
        bk_c, _ = st.columns([3, 7])
        with bk_c:
            if st.button(back_label, use_container_width=False, key="back_to_results", type="secondary"):
                navigate(back_target)

        st.markdown(f"""
<div style="font-size: 0.75rem; font-weight: 500; letter-spacing: 0.02em; color: #5F6368; margin: 0.4rem 0 0.8rem 0;">
{breadcrumb_parent} &nbsp;›&nbsp; <span style="color: #202124; font-weight: 600;">{item['model']}</span>
</div>
""", unsafe_allow_html=True)

        # Main Hero Showcase (Unified Google Store Showcase Card)
        has_5g_support = item.get("has_5g", False)
        badge_network = tr("Konektivitas 5G", "5G Connectivity") if has_5g_support else tr("Konektivitas 4G LTE", "4G LTE Connectivity")
        detail_brand_raw = str(item.get("smartphone_brand", ""))
        detail_fb_url = BRAND_PHONE_IMAGES.get(detail_brand_raw.strip().lower(), DEFAULT_PHONE_IMAGE)
        detail_img_url = get_phone_image_url(item['model'], detail_brand_raw)
        match_pct_detail = max(0.0, min(100.0, float(score_val) * 100.0))

        # Highlight text
        detail_highlight = tr("Konfigurasi spesifikasi seimbang untuk kebutuhan komputasi harian", "Balanced specifications for reliable everyday computing")
        if item.get("charging_watt", 0) >= 67:
            detail_highlight = tr("Dukungan pengisian daya ultra cepat dengan efisiensi manajemen daya baterai optimal", "Ultra-fast charging support with optimal battery power management")
        elif item.get("rear_camera_main_mp", 0) >= 64:
            detail_highlight = tr("Sensor kamera resolusi tinggi untuk fotografi dengan ketajaman detail optimal", "High-resolution camera sensor for sharp, detailed photography")
        elif item.get("clock_speed_ghz", 0) >= 3.0:
            detail_highlight = tr("Frekuensi komputasi CPU tinggi untuk kinerja pemrosesan komputasi intensif", "High CPU clock speed for intensive computing workloads")

        st.markdown(f"""
<div class="gm-card" style="padding: 1.8rem; margin-bottom: 1.1rem; border-radius: 16px; border: 1px solid #DADCE0; box-shadow: 0 2px 10px rgba(60,64,67,0.06);">
<div style="display: flex; gap: 2rem; align-items: center; flex-wrap: wrap;">
<div style="flex: 0 0 320px; max-width: 100%; display: flex; flex-direction: column; align-items: center; justify-content: center; background: radial-gradient(circle at 50% 35%, #FFFFFF 0%, #F8F9FA 75%, #F1F3F5 100%); border-radius: 16px; border: 1px solid rgba(0,0,0,0.06); padding: 1.6rem 1rem; position: relative;">
<div style="position: absolute; top: 12px; left: 14px;">
<span class="gm-chip chip-neutral" style="font-size: 0.72rem; padding: 0.18rem 0.55rem; background: #FFFFFF; border: 1px solid #DADCE0;">{badge_network}</span>
</div>
<div style="position: absolute; top: 12px; right: 14px;">
<span class="gm-chip chip-accent" style="font-size: 0.72rem; padding: 0.18rem 0.55rem;">{tier_desc}</span>
</div>
<div style="width: 100%; height: 260px; display: flex; align-items: center; justify-content: center; margin-top: 0.6rem;">
<img src="{detail_img_url}" alt="{item['model']}" loading="lazy" style="max-width: 90%; max-height: 250px; object-fit: contain; filter: drop-shadow(0 14px 22px rgba(0,0,0,0.16));" />
</div>
<div style="width: 65%; height: 8px; background: radial-gradient(ellipse at center, rgba(0,0,0,0.15) 0%, rgba(0,0,0,0) 75%); margin-top: -4px; border-radius: 50%;"></div>
<div style="font-size: 0.74rem; color: #5F6368; font-weight: 500; margin-top: 0.7rem;">
{tr("Produk Resmi", "Official Product")} • {brand_title}
</div>
</div>
<div style="flex: 1; min-width: 300px;">
<div style="display: flex; gap: 0.5rem; align-items: center; margin-bottom: 0.4rem;">
<span class="gm-chip chip-accent" style="font-size: 0.82rem; font-weight: 600; padding: 0.25rem 0.65rem;">{tr(f"Peringkat #{rank_num}", f"Rank #{rank_num}")}</span>
<span class="gm-chip chip-success" style="font-size: 0.82rem; font-weight: 600; padding: 0.25rem 0.65rem;">{tr(f"Kesesuaian {match_pct_detail:.2f}%", f"Match {match_pct_detail:.2f}%")}</span>
</div>
<div style="font-size: 0.78rem; font-weight: 600; color: #5F6368; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.2rem;">
{brand_title}
</div>
<h1 style="font-size: 1.85rem; font-weight: 700; color: #202124; margin: 0 0 0.35rem 0; line-height: 1.25; letter-spacing: -0.015em;">
{item['model']}
</h1>
<div style="font-size: 0.88rem; color: #5F6368; line-height: 1.5; margin-bottom: 0.85rem;">
{detail_highlight}
</div>
<div style="display: flex; align-items: baseline; gap: 0.6rem; margin-bottom: 1.1rem; padding-bottom: 0.9rem; border-bottom: 1px solid #E8EAED;">
<span style="font-size: 0.8rem; color: #5F6368; font-weight: 500;">{tr("Harga Estimasi:", "Estimated Price:")}</span>
<span style="font-size: 1.75rem; font-weight: 700; color: #1A73E8; letter-spacing: -0.02em;">{price_fmt}</span>
</div>
<div style="font-size: 0.78rem; font-weight: 600; color: #202124; margin-bottom: 0.4rem; text-transform: uppercase; letter-spacing: 0.04em;">
{tr("Ringkasan Evaluasi Rekomendasi", "Recommendation Evaluation Summary")}
</div>
<div style="display: flex; gap: 0.6rem; flex-wrap: wrap;">
<span class="spec-chip" style="padding: 0.35rem 0.7rem; font-size: 0.78rem;">{tr("Kesesuaian Anggaran Finansial", "Budget Alignment")}</span>
<span class="spec-chip" style="padding: 0.35rem 0.7rem; font-size: 0.78rem;">{tr(f"Kapasitas RAM {int(item['ram_gb'])} GB", f"RAM Capacity {int(item['ram_gb'])} GB")}</span>
<span class="spec-chip" style="padding: 0.35rem 0.7rem; font-size: 0.78rem;">{tr(f"Frekuensi CPU {item['clock_speed_ghz']} GHz", f"CPU Clock {item['clock_speed_ghz']} GHz")}</span>
<span class="spec-chip" style="padding: 0.35rem 0.7rem; font-size: 0.78rem;">{tr(f"Kapasitas Baterai {int(item['battery_mah']):,} mAh", f"Battery {int(item['battery_mah']):,} mAh")}</span>
</div>
</div>
</div>
</div>
""", unsafe_allow_html=True)

        # 7 Spesifikasi Parameter Grid (Clean 4 + 3 Cards)
        st.markdown(f"""
            <div style="margin-bottom: 0.65rem;">
                <h3 style="font-size: 1.12rem; font-weight: 700; color: #202124; margin: 0 0 0.15rem 0;">
                    {tr("Spesifikasi Teknis Lengkap", "Full Technical Specifications")}
                </h3>
                <p style="font-size: 0.8rem; color: #5F6368; margin: 0;">
                    {tr("Rincian spesifikasi teknis dan analisis metrik komputasi perangkat.", "Detailed technical specifications and device computation metrics.")}
                </p>
            </div>
        """, unsafe_allow_html=True)

        crit_meta_list = [
            ("sell", tr("Harga Perangkat", "Device Price"), price_fmt, tr("Nilai acuan alokasi anggaran", "Budget allocation reference")),
            ("memory", tr("Kapasitas RAM", "RAM Capacity"), f"{int(item['ram_gb'])} GB", tr("Stabilitas komputasi multitasking", "Multitasking stability")),
            ("storage", tr("Penyimpanan Internal", "Internal Storage"), f"{int(item['storage_gb'])} GB", tr("Volume penyimpanan data & berkas", "Data & file storage volume")),
            ("speed", tr("Kecepatan Prosesor", "Processor Speed"), f"{item['clock_speed_ghz']} GHz", tr("Frekuensi komputasi inti CPU", "CPU core clock frequency")),
            ("battery_full", tr("Kapasitas Baterai", "Battery Capacity"), f"{int(item['battery_mah']):,} mAh", tr("Ketahanan daya operasional", "Operational battery endurance")),
            ("photo_camera", tr("Kamera Belakang Utama", "Main Rear Camera"), f"{int(item['rear_camera_main_mp'])} MP", tr("Resolusi sensor optik primer", "Primary optical sensor resolution")),
            ("bolt", tr("Daya Pengisian Cepat", "Fast Charging Power"), f"{int(item['charging_watt'])} Watt", tr("Kapasitas daya transfer energi", "Power transfer capacity")),
        ]

        # Row 1 (4 items)
        dt_c1 = st.columns(4)
        for i in range(4):
            icon_name, name, actual_str, sub_desc = crit_meta_list[i]
            with dt_c1[i]:
                st.markdown(f"""
                    <div class="gm-card" style="padding: 0.85rem 1rem; margin-bottom: 0.6rem; height: 100%;">
                        <div style="margin-bottom: 0.35rem;">
                            <span style="font-size: 0.78rem; font-weight: 600; color: #5F6368;">{name}</span>
                        </div>
                        <div style="font-size: 1.12rem; font-weight: 700; color: #1A73E8; margin-bottom: 0.2rem;">{actual_str}</div>
                        <div style="font-size: 0.72rem; color: #5F6368;">{sub_desc}</div>
                    </div>
                """, unsafe_allow_html=True)

        # Row 2 (3 items)
        dt_c2 = st.columns(3)
        for i in range(4, 7):
            icon_name, name, actual_str, sub_desc = crit_meta_list[i]
            with dt_c2[i - 4]:
                st.markdown(f"""
                    <div class="gm-card" style="padding: 0.85rem 1rem; margin-bottom: 0.6rem; height: 100%;">
                        <div style="margin-bottom: 0.35rem;">
                            <span style="font-size: 0.78rem; font-weight: 600; color: #5F6368;">{name}</span>
                        </div>
                        <div style="font-size: 1.12rem; font-weight: 700; color: #1A73E8; margin-bottom: 0.2rem;">{actual_str}</div>
                        <div style="font-size: 0.72rem; color: #5F6368;">{sub_desc}</div>
                    </div>
                """, unsafe_allow_html=True)

        st.markdown("<div style='margin-bottom: 0.85rem;'></div>", unsafe_allow_html=True)
        _, bottom_center, _ = st.columns([3.5, 3, 3.5])
        with bottom_center:
            if st.button(back_label, key="btn_back_bottom", use_container_width=True, type="primary"):
                navigate(back_target)


# =============================================================================
# FOOTER BRANDING & LANGUAGE SWITCHER DOCK (FULL-WIDTH FROSTED GLASS DOCK)
# =============================================================================
SVG_FLAG_ID = '<svg viewBox="0 0 32 32" width="17" height="17" style="border-radius:50%;display:block;"><clipPath id="cID"><circle cx="16" cy="16" r="16"/></clipPath><g clip-path="url(#cID)"><rect width="32" height="16" fill="#E70011"/><rect y="16" width="32" height="16" fill="#FFFFFF"/></g><circle cx="16" cy="16" r="15.2" fill="none" stroke="rgba(0,0,0,0.15)" stroke-width="1.2"/></svg>'

SVG_FLAG_EN = '<svg viewBox="0 0 60 60" width="17" height="17" style="border-radius:50%;display:block;"><clipPath id="cUK"><circle cx="30" cy="30" r="30"/></clipPath><g clip-path="url(#cUK)"><path d="M0,0 v60 h60 v-60 z" fill="#012169"/><path d="M0,0 L60,60 M60,0 L0,60" stroke="#FFFFFF" stroke-width="10"/><path d="M0,0 L60,60 M60,0 L0,60" stroke="#C8102E" stroke-width="5"/><path d="M30,0 v60 M0,30 h60" stroke="#FFFFFF" stroke-width="14"/><path d="M30,0 v60 M0,30 h60" stroke="#C8102E" stroke-width="8"/></g><circle cx="30" cy="30" r="28.8" fill="none" stroke="rgba(0,0,0,0.15)" stroke-width="1.8"/></svg>'

icon_ft_html = f'<img src="data:image/png;base64,{B64_LOGO_ICON}" style="height: 24px; width: auto; object-fit: contain; border-radius: 5px; filter: drop-shadow(0 1px 2px rgba(255,255,255,0.85));" alt="SmartPick" />' if B64_LOGO_ICON else '📱'

is_id = (st.session_state.app_lang == "ID")
active_cls = "is-id" if is_id else "is-en"

with st.container(key="bottom_dock_container"):
    st.markdown(f"""
<div class="bottom-dock-inner">
    <div class="dock-left">
        {icon_ft_html}
        <span class="dock-brand">SmartPick</span>
    </div>
    <div class="dock-right">
        <div class="lamp-switch-box {active_cls}" title="Translate: Indonesia ↔ English">
            <div class="lamp-switch-slider"></div>
            <div class="lamp-flag-item flag-id">{SVG_FLAG_ID}</div>
            <div class="lamp-flag-item flag-en">{SVG_FLAG_EN}</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)
    if st.button(" ", key="btn_lamp_switch", help="Translate: Indonesia / English"):
        st.session_state.app_lang = "EN" if is_id else "ID"
        toast_msg = "Bahasa diubah ke Bahasa Indonesia 🇮🇩" if st.session_state.app_lang == "ID" else "Translated to English 🇬🇧"
        st.toast(toast_msg, icon="🌐")
        st.rerun()
