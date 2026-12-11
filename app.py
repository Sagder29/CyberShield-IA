import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from src.features import extract, NAMES
from src.model import predict_proba

st.set_page_config(page_title='CyberShield IA',page_icon='🛡️',layout='wide')
R=Path(__file__).resolve().parent/'results'
st.title('🛡️ CyberShield IA')
st.caption('LABORATORIO DE CIBERSEGURIDAD  /  CLASIFICACIÓN DE URL')
st.markdown('Analiza la estructura de un enlace sin navegar a él. Prototipo académico, no certifica seguridad.')
a,b,c=st.columns(3); a.metric('Fuente UCI','235.795 registros'); b.metric('Características','9'); c.metric('Motor','Regresión logística')
ready=(R/'modelo.npz').exists()
if not ready: st.info('Modo preparación: aún no existe un modelo entrenado. Puedes inspeccionar las características, no obtener predicciones.')
scan,metrics,about=st.tabs(['Analizador de enlaces','Evaluación del modelo','Metodología'])
with scan:
    with st.form('scan'):
        url=st.text_input('Introduce una URL como texto',value='https://example.com/'); submitted=st.form_submit_button('Analizar estructura',type='primary')
    if submitted:
        try:
            x=extract(url); st.dataframe(pd.DataFrame({'Característica':NAMES,'Valor':x}),hide_index=True,use_container_width=True)
            if ready:
                with np.load(R/'modelo.npz') as m: w,b,mu,sigma=m['w'],float(m['b']),m['mu'],m['sigma']
                z=((x-mu)/sigma)[:len(w)]
                score=float(predict_proba(z[None,:],w,b)[0]); st.metric('Puntuación del modelo para phishing',f'{score:.1%}'); st.progress(float(np.clip(score,0,1)))
                if score>=.5: st.warning('Patrón asociado a phishing. No compartas credenciales; verifica por canales oficiales.')
                else: st.info('El modelo no detecta suficientes indicios. Esto no prueba que el enlace sea seguro.')
                st.caption('Puntuación no calibrada; no equivale a una probabilidad verificada de fraude.')
                st.subheader('Contribuciones a la puntuación lineal')
                st.bar_chart(pd.DataFrame({'Factor':NAMES[:len(w)],'Contribución':z*w}).set_index('Factor'))
                st.caption('Valores positivos elevan el logit de phishing; negativos lo reducen. No implican causalidad.')
        except (ValueError, NotImplementedError) as exc: st.error(str(exc))
with metrics:
    if (R/'experimentos.csv').exists(): st.subheader('Experimentos de validación'); st.dataframe(pd.read_csv(R/'experimentos.csv'))
    for name in ['balance.png','correlaciones.png','distribuciones.png','costos.png','experimentos.png','matriz.png']:
        if (R/name).exists(): st.image(str(R/name),caption=name)
    if (R/'final.json').exists():
        d=json.loads((R/'final.json').read_text(encoding='utf-8')); st.subheader('Resultados finales'); st.dataframe(pd.DataFrame({k:d[k] for k in ['propio','baseline','scipy']}).T.drop(columns='matriz'))
    else: st.info('No hay evaluación final real disponible.')
with about:
    st.markdown('**Fuente:** Prasad y Chandra (2024), PhiUSIIL, UCI, CC BY 4.0.\n\n**Método:** características textuales, separación por host, normalización desde entrenamiento, clasificación binaria.\n\n**Límites:** no analiza contenido, redirecciones ni reputación en tiempo real; nuevos sitios y dominios relacionados pueden afectar la generalización. Los resultados no garantizan seguridad.')
