# Taller del núcleo y defensa
## Fórmulas que debes implementar y explicar
Para n filas y d variables: X (n × d), w (d,), b escalar, y (n,).
1. z = Xw + b; a = 1/(1+exp(-z)). Recorta z antes de exponenciar si es necesario.
2. Costo J = -promedio[y ln(a) + (1-y) ln(1-a)]. Recorta a lejos de 0 y 1 antes de logaritmos.
3. Error e = a-y. Gradiente w = X^T e / n; gradiente b = promedio(e).
4. Inicializa w=0 y b=0. Por época, calcula gradientes con los mismos parámetros, resta tasa × gradiente a cada parámetro y registra costo. Devuelve w,b,historial.
5. Predicción: 1 si a >= 0.5, 0 en otro caso.
6. F1 = 2VP / (2VP+FP+FN), devuelve 0 si denominador es 0. VP: y=1 y pred=1; FP: y=0 y pred=1; FN: y=1 y pred=0.

## Prueba de escritorio: dos muestras
X=[0,2], y=[0,1], w=0, b=0. Ambas salidas son 0.5. Costo inicial ln(2)=0.693147. Errores [0.5,-0.5]. Gradiente w = (0*0.5+2*(-0.5))/2 = -0.5. Gradiente b=0. Con tasa 0.1, nuevo w=0.05 y b=0. Comprueba y explica cada paso. No copies sin entender. Verifica gradientes numéricos en tests/test_model.py.

## Tres hipótesis propuestas (adáptalas antes de ejecutar)
Comparar cada cambio con referencia lr=.1, épocas=200, 100% de entrenamiento.
- Tasa .01: puede converger más despacio en el mismo número de épocas.
- 400 épocas: puede disminuir el costo de entrenamiento; F1 de validación puede no mejorar.
- 50% de entrenamiento: puede reducir tiempo, pero empeorar generalización.
Anota hipótesis antes de ejecutar; después registra F1, costo, diferencias, conclusión y evidencia real. La métrica principal es F1 phishing. Baseline: clase mayoritaria calculada solo en entrenamiento; comparación final sklearn. No inventes resultados.

## Defensa
Explica sigmoide, entropía, descenso del gradiente, normalización, semilla, validación, prueba reservada, falsos negativos y positivos. Revisa ejemplos concretos en errores_normalizados.csv y explica qué se puede y no se puede deducir. Limitaciones: etiquetas históricas, dominios relacionados, contenido no analizado, no calibración, no garantía de seguridad. Pregunta a la docente antes de afirmar aprobación del tema.
