"""Interfaz local CyberShield IA. No entrena ni modifica el modelo guardado."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from src.features import extract, NAMES
from src.model import predict_proba

st.set_page_config(page_title='CyberShield IA', page_icon='🛡️', layout='wide')
R = Path(__file__).resolve().parent / 'results'

st.markdown('''<style>
.stApp {background: radial-gradient(ellipse at 85% 0%, #11313e 0%, #0a1220 42%); color: #e8eef6;}
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1280px; padding-top: 2.8rem; padding-bottom: 2rem;}
.hero {padding: 2rem 2.2rem; border: 1px solid #24505c; border-radius: 20px; background: linear-gradient(120deg,#101f31,#10343c); margin-bottom: 1.5rem;}
.hero .eyebrow {font-size:.75rem; letter-spacing:.19em; color:#75e4d5; font-weight:700;}
.hero h1 {font-size: clamp(2rem,4vw,3.5rem); color:#f1f7fb; margin:.35rem 0; padding:0; line-height:1.12;}
.hero p {color:#b7cbd8; max-width:760px; margin:.65rem 0 0;}
[data-testid="stMetric"] {background:#132235; border:1px solid #283c50; padding:1rem; border-radius:14px;}
[data-testid="stMetricValue"] {color:#eaf6fa;}
[data-testid="stForm"] {background:#101e2e; border:1px solid #2d4354; border-radius:14px; padding:1rem;}
[data-testid="stFormSubmitButton"] button {border:0; background:#0c9385; color:white; font-weight:700;}
[data-testid="stTabs"] button {font-weight:600;}
</style>''', unsafe_allow_html=True)

ready = (R / 'modelo.npz').is_file()
final = None
if (R / 'final.json').is_file():
    try:
        final = json.loads((R / 'final.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        st.warning('No se pudo leer el informe de evaluación final.')

st.markdown('''<div class="hero"><div class="eyebrow">🛡️ CYBERSHIELD IA &nbsp; / &nbsp; LABORATORIO DE CIBERSEGURIDAD</div><h1>Protege tu mundo digital.</h1><p>Analiza enlaces con aprendizaje automático. Explora las señales del modelo y sus resultados científicos sin visitar el sitio analizado.</p></div>''', unsafe_allow_html=True)
cols = st.columns(4)
cols[0].metric('Registros de la fuente UCI', '235.795')
cols[1].metric('Características', '9')
cols[2].metric('Exactitud en prueba', f"{final['propio']['exactitud']:.2%}" if final else 'Pendiente')
cols[3].metric('F1 en prueba', f"{final['propio']['f1']:.2%}" if final else 'Pendiente')
if ready:
    st.caption('● MODELO PROPIO DISPONIBLE  ·  Regresión logística  ·  Análisis local de texto')
else:
    st.warning('Modo preparación: no se encontró results/modelo.npz. No se emitirán predicciones.')

scan, evaluation, method = st.tabs(['🔎 Analizador', '📊 Evaluación científica', '🧠 Modelo y metodología'])
with scan:
    left, right = st.columns([2, 1], gap='large')
    with left:
        st.subheader('Inspecciona un enlace')
        with st.form('scan'):
            url = st.text_input('URL a analizar', value='https://example.com/', help='Se analiza únicamente el texto. No se abre el enlace.')
            submitted = st.form_submit_button('Analizar enlace', type='primary', use_container_width=True)
    with right:
        st.subheader('Análisis sin navegación')
        st.write('No se realizan peticiones al sitio, ni se solicita información personal. La clasificación es orientativa.')
        st.caption('Umbral fijo: 0,5 · Clase 1 = phishing')
    if submitted:
        try:
            x = extract(url)
            if ready:
                with np.load(R / 'modelo.npz', allow_pickle=False) as m:
                    w, b, mu, sigma = m['w'], float(m['b']), m['mu'], m['sigma']
                if np.any(sigma == 0):
                    raise ValueError('El archivo de normalización contiene escalas nulas.')
                z = ((x - mu) / sigma)[:len(w)]
                score = float(predict_proba(z[None, :], w, b)[0])
                if not np.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError('La salida del modelo no es válida.')
                st.divider()
                a, c = st.columns([1, 2], gap='large')
                with a:
                    st.metric('Puntuación de phishing', f'{score:.1%}')
                    st.progress(score)
                    st.caption('Salida sigmoide no calibrada; no es una probabilidad de fraude verificada.')
                with c:
                    if score >= .5:
                        st.warning('Posibles indicios de phishing. No introduzcas credenciales; verifica mediante canales oficiales.')
                    else:
                        st.info('Indicios insuficientes según el modelo. Esto no demuestra que el sitio sea seguro.')
                    if final:
                        st.caption(f"En la prueba reservada, la sensibilidad fue {final['propio']['sensibilidad']:.2%}. El sistema puede omitir amenazas reales.")
                st.subheader('¿Qué influyó en el resultado?')
                st.bar_chart(pd.DataFrame({'Factor': NAMES[:len(w)], 'Contribución': z * w}).set_index('Factor'))
                st.caption('Las contribuciones positivas elevan la puntuación lineal; las negativas la reducen. No prueban causalidad.')
            st.subheader('Características extraídas')
            st.dataframe(pd.DataFrame({'Característica': NAMES, 'Valor': x}), hide_index=True, use_container_width=True)
        except (OSError, ValueError, KeyError, IndexError, NotImplementedError) as exc:
            st.error(f'No se pudo completar el análisis: {exc}')

with evaluation:
    st.subheader('Resultados de prueba reservada')
    if final:
        models = {'propio': 'CyberShield IA', 'baseline': 'Baseline', 'scipy': 'SciPy', 'sklearn': 'Scikit-learn'}
        fields = ['exactitud', 'precision', 'sensibilidad', 'f1']
        table = pd.DataFrame({label: {k: final[key][k] for k in fields} for key, label in models.items() if key in final}).T
        st.dataframe(table.style.format('{:.2%}'), use_container_width=True)
        st.bar_chart(table[['exactitud', 'f1']])
        matrix = np.asarray(final['propio']['matriz'])
        if matrix.shape == (2, 2):
            tn, fp, fn, tp = matrix.ravel()
            a,b,c,d = st.columns(4)
            a.metric('Verdaderos negativos', str(tn)); b.metric('Falsos positivos', str(fp))
            c.metric('Falsos negativos', str(fn)); d.metric('Verdaderos positivos', str(tp))
            st.caption(f'Total de enlaces en prueba: {matrix.sum():,}. Las amenazas omitidas son un riesgo central del prototipo.')
        if (R / 'matriz.png').is_file():
            st.image(str(R / 'matriz.png'), caption='Matriz de confusión de la IA propia')
    else:
        st.info('No hay resultados finales disponibles.')
    st.subheader('Experimentos controlados de validación')
    if (R / 'experimentos.csv').is_file():
        table_v = pd.read_csv(R / 'experimentos.csv')
        st.dataframe(table_v.drop(columns=['matriz'], errors='ignore'), hide_index=True, use_container_width=True)
    for name, caption in [('costos.png','Curvas de costo'), ('experimentos.png','Comparación de F1'), ('balance.png','Balance de clases'), ('correlaciones.png','Correlaciones'), ('distribuciones.png','Distribuciones')]:
        if (R / name).is_file():
            st.image(str(R / name), caption=caption)
    if (R / 'errores_normalizados.csv').is_file():
        with st.expander('Ejemplos de errores (características normalizadas)'):
            st.dataframe(pd.read_csv(R / 'errores_normalizados.csv'), hide_index=True, use_container_width=True)

with method:
    st.subheader('Una IA que aprende de los datos')
    st.write('Extracción de nueve características → normalización → combinación lineal → sigmoide → clasificación.')
    st.latex(r'p=\sigma(Xw+b)=\frac{1}{1+e^{-(Xw+b)}}')
    st.latex(r'J=-\frac{1}{m}\sum_i[y_i\log(p_i)+(1-y_i)\log(1-p_i)]')
    st.latex(r'w\leftarrow w-\alpha\nabla_w J')
    if final and 'config' in final:
        config = final['config']
        a,b,c = st.columns(3)
        a.metric('Tasa de aprendizaje', str(config[1])); b.metric('Épocas', str(config[2])); c.metric('Variables', str(config[4]))
    st.markdown('**Fuente:** Prasad y Chandra (2024), [PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset), UCI, CC BY 4.0.')
    st.markdown('**Método:** separación por host, semilla fija 42, normalización calculada en entrenamiento, selección por F1 de validación y prueba final reservada.')
    st.markdown('**Limitaciones:** no analiza contenido, redirecciones ni reputación en tiempo real. La separación por host no excluye todos los dominios relacionados. El modelo puede equivocarse ante enlaces nuevos y no certifica seguridad.')
    st.markdown('**Uso responsable:** herramienta educativa de apoyo, no sustituto de controles de seguridad ni de una verificación independiente.')

st.divider()
st.caption('CyberShield IA · Ingeniería de Sistemas · Proyecto académico · 2026')
