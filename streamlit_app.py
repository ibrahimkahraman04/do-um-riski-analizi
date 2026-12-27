import streamlit as st
from app import predict_with_model, MODEL_INFO, FEATURE_NAMES

st.set_page_config(
    page_title="Doğum Riski Analiz Sistemi",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {
    --bg-base: #050505;
    --bg-surface: #0D0D0F;
    --bg-subtle: #141417;
    --border-hairline: #222227;
    --text-primary: #F5F5F7;
    --text-secondary: #9A9AA3;
    --text-muted: #686872;
    --accent-green: #00FF88;
    --accent-green-hover: #00E077;
    --accent-green-tint: rgba(0, 255, 136, 0.08);
    --risk-low: #00FF88;
    --risk-medium: #FFB020;
    --risk-high: #FF4545;
}

html, body, .stApp {
    background-color: var(--bg-base) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

header[data-testid="stHeader"] {
    background-color: var(--bg-base) !important;
    border-bottom: 1px solid var(--border-hairline);
}

.block-container {
    max-width: 860px !important;
    padding-top: 4.5rem !important;
    padding-bottom: 3rem !important;
}

/* ── Header ── */
.clinical-header {
    padding: 0 0 1.5rem 0;
    border-bottom: 1px solid var(--border-hairline);
    margin-bottom: 1.5rem;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background-color: var(--accent-green-tint);
    border: 1px solid rgba(0, 255, 136, 0.24);
    border-radius: 6px;
    padding: 4px 10px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 500;
    color: var(--accent-green);
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 0.9rem;
}

.status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background-color: var(--accent-green);
    display: inline-block;
}

.page-title {
    font-size: 1.85rem;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: -0.025em;
    line-height: 1.2;
    margin: 0 0 0.45rem 0;
}

.page-subtitle {
    font-size: 0.92rem;
    font-weight: 400;
    color: var(--text-secondary);
    line-height: 1.5;
    margin: 0;
}

/* ── Model Metrics Strip ── */
.metrics-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin-bottom: 1.5rem;
}

@media (max-width: 640px) {
    .metrics-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

.metric-cell {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
    padding: 12px 14px;
}

.metric-label {
    font-size: 0.72rem;
    font-weight: 500;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 4px;
}

.metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 1.15rem;
    font-weight: 600;
    color: var(--text-primary);
}

.metric-value.accent {
    color: var(--accent-green);
}

/* ── Form Card ── */
div[data-testid="stForm"] {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 12px !important;
    padding: 1.5rem 1.75rem 1.75rem !important;
}

.form-header {
    margin-bottom: 1.25rem;
    padding-bottom: 0.9rem;
    border-bottom: 1px solid var(--border-hairline);
}

.form-title {
    font-size: 1.02rem;
    font-weight: 600;
    color: var(--text-primary);
    margin: 0 0 4px 0;
}

.form-desc {
    font-size: 0.82rem;
    color: var(--text-secondary);
    margin: 0;
}

.group-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 600;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin: 0 0 0.75rem 0;
}

/* ── Native Slider & Widget Legibility ── */
label[data-testid="stWidgetLabel"] p {
    color: var(--text-primary) !important;
    font-size: 0.86rem !important;
    font-weight: 500 !important;
}

div[data-testid="stSliderTickBarMin"],
div[data-testid="stSliderTickBarMax"] {
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums !important;
    font-size: 0.72rem !important;
    color: var(--text-muted) !important;
}

div[data-testid="stThumbValue"] {
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums !important;
    font-weight: 600 !important;
}

/* ── Primary Submit CTA ── */
div[data-testid="stFormSubmitButton"] {
    margin-top: 0.75rem;
}

div[data-testid="stFormSubmitButton"] button {
    background-color: var(--accent-green) !important;
    color: var(--bg-base) !important;
    border: 1px solid var(--accent-green) !important;
    border-radius: 8px !important;
    padding: 0.65rem 1.25rem !important;
    font-size: 0.94rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.01em !important;
    transition: background-color 0.15s ease, border-color 0.15s ease !important;
}

div[data-testid="stFormSubmitButton"] button p,
div[data-testid="stFormSubmitButton"] button span {
    color: var(--bg-base) !important;
    font-weight: 600 !important;
}

div[data-testid="stFormSubmitButton"] button:hover {
    background-color: var(--accent-green-hover) !important;
    border-color: var(--accent-green-hover) !important;
    color: var(--bg-base) !important;
}

div[data-testid="stFormSubmitButton"] button:focus-visible {
    outline: 2px solid var(--accent-green) !important;
    outline-offset: 2px !important;
}

/* ── Result Panel ── */
.result-panel {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-left: 3px solid var(--risk-color, #00FF88);
    border-radius: 12px;
    padding: 1.5rem 1.75rem;
    margin-top: 1.5rem;
}

.result-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    padding-bottom: 1rem;
    border-bottom: 1px solid var(--border-hairline);
    margin-bottom: 1.25rem;
}

.result-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.risk-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    padding: 4px 10px;
    border-radius: 6px;
    color: var(--risk-color);
    background-color: var(--risk-bg);
    border: 1px solid var(--risk-border);
}

.result-grid {
    display: grid;
    grid-template-columns: 1fr 1.6fr 0.9fr;
    gap: 16px;
    margin-bottom: 1.35rem;
}

@media (max-width: 640px) {
    .result-grid {
        grid-template-columns: 1fr;
    }
}

.result-field-label {
    font-size: 0.74rem;
    font-weight: 500;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 6px;
}

.result-prob {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 2rem;
    font-weight: 700;
    color: var(--risk-color);
    line-height: 1.1;
}

.result-verdict {
    font-size: 1.02rem;
    font-weight: 600;
    color: var(--text-primary);
    line-height: 1.35;
}

.result-threshold {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 1.1rem;
    font-weight: 600;
    color: var(--text-primary);
    line-height: 1.35;
}

.result-subnote {
    font-size: 0.78rem;
    color: var(--text-muted);
    margin-top: 4px;
}

/* ── Linear Risk Bar ── */
.bar-section {
    margin-bottom: 1.25rem;
}

.bar-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
    font-size: 0.78rem;
    color: var(--text-secondary);
}

.bar-header-val {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-weight: 600;
    color: var(--risk-color);
}

.bar-track {
    position: relative;
    height: 8px;
    background-color: var(--bg-subtle);
    border: 1px solid var(--border-hairline);
    border-radius: 4px;
    overflow: visible;
}

.bar-fill {
    height: 100%;
    border-radius: 3px;
    background-color: var(--risk-color);
}

.bar-threshold-marker {
    position: absolute;
    top: -4px;
    bottom: -4px;
    width: 2px;
    background-color: var(--text-primary);
    opacity: 0.75;
}

.bar-scale {
    display: flex;
    justify-content: space-between;
    margin-top: 6px;
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.7rem;
    color: var(--text-muted);
}

/* ── Clinical Guidance Note ── */
.clinical-note {
    background-color: var(--bg-subtle);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    padding: 12px 14px;
    font-size: 0.86rem;
    color: var(--text-secondary);
    line-height: 1.5;
}

.clinical-note strong {
    color: var(--risk-color);
    font-weight: 600;
}

/* ── Footer Disclaimer ── */
.clinical-footer {
    margin-top: 2rem;
    padding-top: 1.25rem;
    border-top: 1px solid var(--border-hairline);
    font-size: 0.78rem;
    color: var(--text-muted);
    line-height: 1.6;
}

.clinical-footer strong {
    color: var(--text-secondary);
    font-weight: 600;
}

.footer-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--text-muted);
    margin-top: 6px;
}
</style>
""",
    unsafe_allow_html=True,
)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown(
    f"""
<div class="clinical-header">
    <div class="status-pill"><span class="status-dot"></span>Klinik Karar Destek · {len(FEATURE_NAMES)} Parametre</div>
    <h1 class="page-title">Doğum Riski Analiz Sistemi</h1>
    <p class="page-subtitle">PyTorch tabanlı {len(MODEL_INFO['hidden_layers'])} katmanlı derin öğrenme modeli ile anne adayı risk olasılığı değerlendirmesi.</p>
</div>
""",
    unsafe_allow_html=True,
)

# ── Model Metrics Strip ───────────────────────────────────────────────────────
acc_pct = MODEL_INFO["accuracy"] * 100
roc_auc = MODEL_INFO["roc_auc"]
f1_score = MODEL_INFO["f1"]
epochs = MODEL_INFO["epochs"]
threshold_pct = MODEL_INFO["best_threshold"] * 100

st.markdown(
    f"""
<div class="metrics-grid">
    <div class="metric-cell">
        <div class="metric-label">Doğruluk</div>
        <div class="metric-value accent">%{acc_pct:.2f}</div>
    </div>
    <div class="metric-cell">
        <div class="metric-label">ROC-AUC</div>
        <div class="metric-value">{roc_auc:.4f}</div>
    </div>
    <div class="metric-cell">
        <div class="metric-label">F1 Skoru</div>
        <div class="metric-value">{f1_score:.4f}</div>
    </div>
    <div class="metric-cell">
        <div class="metric-label">Eğitim</div>
        <div class="metric-value">{epochs} ep</div>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# ── Patient Input Form ────────────────────────────────────────────────────────
with st.form("risk_form"):
    st.markdown(
        """
    <div class="form-header">
        <div class="form-title">Hasta Klinik Parametreleri</div>
        <div class="form-desc">Ölçüm değerlerini girin. Referans aralıkları her parametrenin yardım simgesinde yer alır.</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown('<div class="group-label">Demografi & Vital Bulgular</div>', unsafe_allow_html=True)
        age = st.slider(
            "Yaş (yıl)",
            min_value=10,
            max_value=80,
            value=25,
            step=1,
            help="Hastanın yaşı. Normal gebelik referans aralığı: 18–35 yıl.",
        )
        body_temp = st.slider(
            "Vücut Sıcaklığı (°F)",
            min_value=95.0,
            max_value=105.0,
            value=98.6,
            step=0.1,
            help="Vücut sıcaklığı (Fahrenheit). Normal aralık: 97.8–99.1 °F.",
        )
        heart_rate = st.slider(
            "Kalp Atış Hızı (bpm)",
            min_value=50,
            max_value=150,
            value=75,
            step=1,
            help="Dakikadaki nabız sayısı. Normal dinlenme aralığı: 60–100 bpm.",
        )
        bmi = st.slider(
            "BMI (kg/m²)",
            min_value=15.0,
            max_value=50.0,
            value=25.0,
            step=0.1,
            help="Vücut Kitle İndeksi. Normal aralık: 18.5–24.9 kg/m².",
        )

    with col2:
        st.markdown('<div class="group-label">Kardiyovasküler & Metabolik</div>', unsafe_allow_html=True)
        systolic_bp = st.slider(
            "Sistolik Kan Basıncı (mmHg)",
            min_value=80,
            max_value=180,
            value=120,
            step=1,
            help="Büyük tansiyon. Normal aralık: 90–120 mmHg.",
        )
        diastolic_bp = st.slider(
            "Diastolik Kan Basıncı (mmHg)",
            min_value=50,
            max_value=120,
            value=80,
            step=1,
            help="Küçük tansiyon. Normal aralık: 60–80 mmHg.",
        )
        hba1c = st.slider(
            "HbA1c (%)",
            min_value=4.0,
            max_value=12.0,
            value=5.5,
            step=0.1,
            help="Son 3 aylık ortalama kan şekeri göstergesi. Normal: < %5.7.",
        )
        fasting_glucose = st.slider(
            "Açlık Kan Şekeri (mg/dL)",
            min_value=60,
            max_value=200,
            value=90,
            step=1,
            help="8–12 saat açlık sonrası kan şekeri. Normal aralık: 70–99 mg/dL.",
        )

    submit = st.form_submit_button(
        "Analizi Başlat",
        type="primary",
        use_container_width=True,
    )

# ── Prediction Output ─────────────────────────────────────────────────────────
if submit:
    features = [
        float(age),
        float(body_temp),
        float(heart_rate),
        float(systolic_bp),
        float(diastolic_bp),
        float(bmi),
        float(hba1c),
        float(fasting_glucose),
    ]

    try:
        prob, pred = predict_with_model(features)
        pct = round(prob * 100, 2)

        if prob >= 0.7:
            level_label = "YÜKSEK RİSK"
            risk_color = "#FF4545"
            risk_bg = "rgba(255, 69, 69, 0.10)"
            risk_border = "rgba(255, 69, 69, 0.35)"
            guidance_title = "Yüksek Risk"
            guidance_text = "Parametreler kritik risk bölgesindedir. Gecikmeden bir kadın hastalıkları ve doğum uzmanına başvurulmalıdır."
        elif prob >= 0.4:
            level_label = "ORTA RİSK"
            risk_color = "#FFB020"
            risk_bg = "rgba(255, 176, 32, 0.10)"
            risk_border = "rgba(255, 176, 32, 0.35)"
            guidance_title = "Orta Risk"
            guidance_text = "Değerler sınır bölgededir. Yakın takip ve hekim değerlendirmesi önerilir."
        else:
            level_label = "DÜŞÜK RİSK"
            risk_color = "#00FF88"
            risk_bg = "rgba(0, 255, 136, 0.08)"
            risk_border = "rgba(0, 255, 136, 0.32)"
            guidance_title = "Düşük Risk"
            guidance_text = "Değerler düşük risk aralığındadır. Rutin prenatal kontrollerin sürdürülmesi önerilir."

        verdict = (
            "Yüksek Doğum Riski Tespit Edildi"
            if pred == 1
            else "Normal / Düşük Risk Seviyesi"
        )
        bar_width = max(0.0, min(pct, 100.0))

        st.markdown(
            f"""
<div class="result-panel" style="--risk-color:{risk_color}; --risk-bg:{risk_bg}; --risk-border:{risk_border};">
    <div class="result-top">
        <span class="result-eyebrow">Analiz Sonucu</span>
        <span class="risk-badge">{level_label}</span>
    </div>
    <div class="result-grid">
        <div>
            <div class="result-field-label">Risk Olasılığı</div>
            <div class="result-prob">%{pct:.2f}</div>
        </div>
        <div>
            <div class="result-field-label">Tanı</div>
            <div class="result-verdict">{verdict}</div>
            <div class="result-subnote">Sınıf çıktısı: {pred} ({'Risk Pozitif' if pred == 1 else 'Risk Negatif'})</div>
        </div>
        <div>
            <div class="result-field-label">Karar Eşiği</div>
            <div class="result-threshold">%{threshold_pct:.1f}</div>
            <div class="result-subnote">Optimum F1 eşiği</div>
        </div>
    </div>
    <div class="bar-section">
        <div class="bar-header">
            <span>Olasılık Dağılımı</span>
            <span class="bar-header-val">%{pct:.2f}</span>
        </div>
        <div class="bar-track">
            <div class="bar-fill" style="width:{bar_width}%;"></div>
            <div class="bar-threshold-marker" style="left:{threshold_pct:.2f}%;" title="Karar Eşiği %{threshold_pct:.1f}"></div>
        </div>
        <div class="bar-scale">
            <span>%0</span>
            <span>Eşik %{threshold_pct:.1f}</span>
            <span>%100</span>
        </div>
    </div>
    <div class="clinical-note">
        <strong>{guidance_title}:</strong> {guidance_text}
    </div>
</div>
""",
            unsafe_allow_html=True,
        )

    except Exception as e:
        st.error(f"Tahmin sırasında hata oluştu: {e}")

# ── Clinical Disclaimer Footer ────────────────────────────────────────────────
st.markdown(
    f"""
<div class="clinical-footer">
    <strong>Klinik Uyarı:</strong> Bu sistem yalnızca araştırma ve karar destek amaçlıdır; kesin klinik tanı veya tedavi yerine geçmez.
    <div class="footer-meta">{MODEL_INFO['name']} · {len(MODEL_INFO['hidden_layers'])} Katman ({MODEL_INFO['activation'].upper()} / {MODEL_INFO['optimizer'].upper()}) · {epochs} Epoch</div>
</div>
""",
    unsafe_allow_html=True,
)
