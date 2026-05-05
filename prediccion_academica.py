"""
Prediccion de Rendimiento Academico mediante
Decision Tree Regression con Scikit-learn

Seccion 4: Implementacion del Sistema
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.tree import plot_tree


np.random.seed(42)
N = 1500

horas_estudio  = np.random.uniform(0, 20, N)
asistencia_pct = np.random.uniform(0, 100, N)
nota_previa    = np.random.uniform(0, 100, N)
participacion  = np.random.uniform(0, 10, N)

X = np.column_stack([horas_estudio, asistencia_pct,
                     nota_previa, participacion])

ruido = np.random.normal(0, 5, N)
y = (0.35 * (horas_estudio / 20) * 100 +
     0.30 * asistencia_pct +
     0.25 * nota_previa +
     0.10 * (participacion / 10) * 100 +
     ruido)
y = np.clip(y, 0, 100)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42)

print("Distribucion del dataset:", N, "muestras")
print(f"Entrenamiento: {len(X_train)} | "
      f"Validacion: {len(X_val)} | "
      f"Prueba: {len(X_test)}")

base = DecisionTreeRegressor(random_state=42)
base.fit(X_train, y_train)

y_pred_train_base = base.predict(X_train)
y_pred_test_base  = base.predict(X_test)

print(f"\nArbol base: profundidad={base.get_depth()} | "
      f"hojas={base.get_n_leaves()}")

modelo_opt = DecisionTreeRegressor(
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    criterion="squared_error",
    random_state=42
)

modelo_opt.fit(X_train, y_train)

y_pred_train_opt = modelo_opt.predict(X_train)
y_pred_test_opt  = modelo_opt.predict(X_test)

print(f"Arbol optimizado: profundidad={modelo_opt.get_depth()} | "
      f"hojas={modelo_opt.get_n_leaves()}")


param_grid = {
    "max_depth":         [3, 5, 7, 10, None],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf":  [1, 2, 4, 8],
    "criterion":         ["squared_error", "absolute_error"],
}

grid_search = GridSearchCV(
    DecisionTreeRegressor(random_state=42),
    param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("\nMejores hiperparametros:", grid_search.best_params_)
print("Mejor R2 (CV):", round(grid_search.best_score_, 4))

estudiante_nuevo = np.array([[14.0, 85.0, 70.0, 8.0]])
nota_predicha = modelo_opt.predict(estudiante_nuevo)
print("\nPrediccion estudiante [14.0, 85.0, 70.0, 8.0]:")
print(f"Nota final predicha: {nota_predicha[0]:.1f} puntos")


def evaluar_modelo(nombre, y_real, y_pred):
    mse  = mean_squared_error(y_real, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_real, y_pred)
    r2   = r2_score(y_real, y_pred)
    print(f"[{nombre}] MSE={mse:.2f} | RMSE={rmse:.2f} "
          f"| MAE={mae:.2f} | R2={r2:.4f}")

print("\n=== RESULTADOS ===")
evaluar_modelo("Base - Train", y_train, base.predict(X_train))
evaluar_modelo("Base - Test ", y_test,  base.predict(X_test))
evaluar_modelo("Opt  - Train", y_train, modelo_opt.predict(X_train))
evaluar_modelo("Opt  - Test ", y_test,  modelo_opt.predict(X_test))


nombres_features = ["horas_estudio", "asistencia_pct",
                    "nota_previa", "participacion"]

fig, ax = plt.subplots(figsize=(18, 8))
plot_tree(
    modelo_opt,
    feature_names=nombres_features,
    filled=True,
    rounded=True,
    impurity=True,
    precision=2,
    ax=ax
)
plt.title("Arbol de Regresion Optimizado (max_depth=5)")
plt.tight_layout()
plt.savefig("arbol_regresion.png", dpi=150)
print("\nArbol guardado en: arbol_regresion.png")

plt.figure(figsize=(7, 7))
plt.scatter(y_test, modelo_opt.predict(X_test),
            alpha=0.5, edgecolors="k", linewidth=0.3)
plt.plot([0, 100], [0, 100], "r--", lw=2, label="Prediccion perfecta")
plt.xlabel("Nota real")
plt.ylabel("Nota predicha")
plt.title("Reales vs. Predichos - Modelo Optimizado")
plt.legend()
plt.tight_layout()
plt.savefig("reales_vs_predichos.png", dpi=150)
print("Grafico reales vs predichos guardado en: reales_vs_predichos.png")

importancias = modelo_opt.feature_importances_
indices = np.argsort(importancias)[::-1]

plt.figure(figsize=(7, 4))
plt.bar(range(len(nombres_features)),
        importancias[indices])
plt.xticks(range(len(nombres_features)),
           [nombres_features[i] for i in indices])
plt.title("Importancia de caracteristicas")
plt.ylabel("Reduccion de MSE")
plt.tight_layout()
plt.savefig("importancia_variables.png", dpi=150)
print("Importancia de variables guardada en: importancia_variables.png")

depths = range(1, 25)
train_r2, test_r2 = [], []

for d in depths:
    m = DecisionTreeRegressor(max_depth=d, random_state=42)
    m.fit(X_train, y_train)
    train_r2.append(r2_score(y_train, m.predict(X_train)))
    test_r2.append(r2_score(y_test,  m.predict(X_test)))

plt.figure(figsize=(9, 5))
plt.plot(depths, train_r2, label="R2 Entrenamiento", marker="o")
plt.plot(depths, test_r2,  label="R2 Prueba",        marker="s")
plt.axvline(x=5, color="red", linestyle="--", label="Optimo (depth=5)")
plt.xlabel("max_depth")
plt.ylabel("R2")
plt.title("Curvas de validacion: R2 vs. Profundidad del arbol")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("curvas_validacion.png", dpi=150)
print("Curvas de validacion guardadas en: curvas_validacion.png")