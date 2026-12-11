# CyberShield IA — laboratorio guiado
Proyecto académico de detección de phishing. Este material inicial no es una IA finalizada: `src/model.py` contiene siete funciones que el equipo debe implementar y verificar, según la consigna docente. No hay métricas inventadas.

## Arranque
1. Abre esta carpeta en VS Code. Python 3.11 o 3.12 recomendado.
2. `python -m venv .venv`
3. Windows PowerShell: ` .\.venv\Scripts\python.exe -m pip install -r requirements.txt` (sin el espacio inicial). Linux/macOS: `.venv/bin/python -m pip install -r requirements.txt`. Si activas el entorno, usa `python` en los comandos siguientes; si no, reemplázalo por la ruta del intérprete.
4. `python -m streamlit run app.py` abre la interfaz en modo preparación.
5. Descarga y extrae el CSV de https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset dentro de `data/` con su nombre original. Nunca abras las URL del conjunto.
6. `python prepare.py` limpia, extrae nueve variables y genera divisiones y gráficas.
7. Lee `docs/TALLER.md`; completa `src/model.py` y ejecuta `python -m unittest discover -s tests -v` hasta que pasen las pruebas. Haz tus cálculos a mano, con fecha real.
8. Escribe hipótesis antes de ejecutar `python experiments.py validacion`. Interpreta `results/experimentos.csv` y las gráficas. La selección usa F1 de validación. No mires la prueba para tomar decisiones.
9. Cuando el modelo y la selección estén congelados, ejecuta **una sola vez** `python experiments.py final`. El archivo flag ayuda a evitar repeticiones accidentales. No borres el flag para mejorar resultados.
10. `python -m streamlit run app.py` muestra las predicciones y resultados reales si existen.
11. Completa informe, cuaderno, declaración y repositorio; añade a la docente como colaboradora. Usa commits honestos y descriptivos. Si la fecha cambió, confirma con ella.

## Datos y límites
Prasad, A., & Chandra, S. (2024). *PhiUSIIL Phishing URL (Website)* [Dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset (CC BY 4.0). La fuente tiene 235.795 registros; sus etiquetas 0=phishing y 1=legítimo se invierten. Se conservan únicamente características extraíbles de una URL nueva. Separación por host exacto (aprox. 70/15/15 de hosts, no necesariamente de filas); subdominios relacionados pueden cruzar particiones. La normalización usa solamente entrenamiento. No se visitan enlaces.
