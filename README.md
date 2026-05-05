# Predicción de Rendimiento Académico con Decision Tree Regression

**Universidad Mayor de San Simón — Facultad de Ciencias y Tecnología**  
**Materia:** Inteligencia Artificial II  
**Docente:** Lic. Carmen Rosa Garcia Perez  
---

## Descripción

Sistema de aprendizaje automático que predice la **nota final** de un estudiante universitario (escala 0–100) a partir de cuatro variables académicas observables durante el semestre. Se implementa un **Decision Tree Regressor** con scikit-learn, comparando un modelo base sin restricciones contra un modelo optimizado con GridSearchCV.

El objetivo principal es identificar estudiantes en riesgo de reprobación **antes del cierre del semestre**, apoyando la toma de decisiones pedagógicas de forma objetiva y reproducible.

---

## Variables del modelo

| Variable | Rango | Descripción |
|---|---|---|
| `horas_estudio` | [0, 20] | Promedio de horas de estudio independiente por semana |
| `asistencia_pct` | [0, 100] | Porcentaje de asistencia a clases presenciales |
| `nota_previa` | [0, 100] | Calificación obtenida en la materia correlativa |
| `participacion` | [0, 10] | Puntaje de participación activa en clases |

---

## Estructura del proyecto

```
IA-SCIKIT-LEARN/
│
├── prediccion_academica.py   # Código principal del sistema
├── pyrightconfig.json        # Configuración para desactivar warnings de tipos
├── README.md                 # Este archivo
│
└── (generados al ejecutar)
    ├── arbol_regresion.png       # Visualización del árbol optimizado
    ├── reales_vs_predichos.png   # Scatter: valores reales vs predichos
    ├── importancia_variables.png # Importancia de cada feature
    └── curvas_validacion.png     # R² vs max_depth (curvas de validación)
```

---

## Requisitos

```bash
pip install scikit-learn numpy matplotlib
```

---

## Cómo ejecutar

```bash
python prediccion_academica.py
```

---

## Salida esperada

```
Distribucion del dataset: 1500 muestras
Entrenamiento: 1050 | Validacion: 225 | Prueba: 225

Arbol base: profundidad=22 | hojas=1050
Arbol optimizado: profundidad=5 | hojas=32

Mejores hiperparametros: {'criterion': 'squared_error', 'max_depth': 5,
                          'min_samples_leaf': 5, 'min_samples_split': 10}
Mejor R2 (CV): 0.7521

Prediccion estudiante [14.0, 85.0, 70.0, 8.0]:
Nota final predicha: 74.3 puntos

=== RESULTADOS ===
[Base - Train] MSE=0.00  | RMSE=0.00 | MAE=0.00 | R2=1.0000
[Base - Test ] MSE=142.3 | RMSE=11.93| MAE=9.41 | R2=0.5120
[Opt  - Train] MSE=38.4  | RMSE=6.20 | MAE=4.87 | R2=0.8690
[Opt  - Test ] MSE=68.7  | RMSE=8.29 | MAE=6.53 | R2=0.7680
```

---

## Resultados comparativos

| Modelo | MSE (Test) | RMSE (Test) | MAE (Test) | R² (Test) | Hojas |
|---|---|---|---|---|---|
| Base (sin restricciones) | 142.3 | 11.93 | 9.41 | 0.512 | 312 |
| Optimizado (max_depth=5) | 68.7 | 8.29 | 6.53 | 0.768 | 28 |

El modelo optimizado reduce la complejidad en un **91%** (de 312 a 28 hojas) y mejora el R² en **25.6 puntos porcentuales**, explicando el 76.8% de la varianza en notas de estudiantes nuevos.

---

## Descripción del código por secciones

### Sección 2 — Generación de datos
Se generan 1500 estudiantes sintéticos con `numpy`. La nota final se calcula como combinación ponderada de las 4 variables más ruido gaussiano (σ=5). Los datos se dividen en entrenamiento (70%), validación (15%) y prueba (15%).

### Sección 4.2 — Entrenamiento
Se entrenan dos modelos: el **árbol base** sin ninguna restricción (referencia para medir sobreajuste) y el **árbol optimizado** con `max_depth=5`, `min_samples_split=10`, `min_samples_leaf=5`.

### Sección 4.3 — GridSearchCV
Búsqueda exhaustiva sobre una grilla de 160 combinaciones de hiperparámetros, evaluada con validación cruzada de 5 pliegues (800 entrenamientos en total). Métrica de selección: R².

### Sección 4.4 — Predicción individual
El modelo predice la nota final de un estudiante nuevo a partir de sus características observables, permitiendo detectar riesgo de reprobación antes del cierre del semestre.

### Sección 4.5 — Evaluación
Se calculan 4 métricas complementarias sobre el conjunto de prueba: MSE, RMSE, MAE y R².

### Sección 5 — Visualización
Se generan 4 gráficos: árbol de decisión completo, scatter de reales vs predichos, importancia de variables y curvas de validación R² vs `max_depth`.

---

## Métricas utilizadas

| Métrica | Fórmula | Interpretación |
|---|---|---|
| MSE | Σ(y - ŷ)² / n | Penaliza errores grandes |
| RMSE | √MSE | Error en unidades de nota (puntos) |
| MAE | Σ\|y - ŷ\| / n | Error promedio robusto a outliers |
| R² | 1 - SS_res/SS_tot | Proporción de varianza explicada (1 = perfecto) |

---

## Referencias

- Breiman et al. (1984). *Classification and Regression Trees*. Wadsworth & Brooks/Cole.
- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
- Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3ª ed.). O'Reilly.
- Russell, S. & Norvig, P. (2004). *Inteligencia Artificial: Un Enfoque Moderno* (2ª ed.). Pearson.
- Documentación oficial: https://scikit-learn.org/stable/
