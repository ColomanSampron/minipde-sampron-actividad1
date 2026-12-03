# MiniPDE — Difusión estacionaria con conductividad variable

## 1. Descripción

Este proyecto implementa un solver numérico para problemas unidimensionales de difusión estacionaria con conductividad variable y condiciones de contorno mixtas.

Forma parte de la **Actividad 1** de la asignatura *Métodos Numéricos en Ecuaciones Diferenciales*, correspondiente al curso 2026–2027.

La implementación utiliza diferencias finitas conservativas, con aproximaciones del flujo en las interfaces de una malla uniforme.

El proyecto incluye:

- Ensamblaje del sistema lineal.
- Condiciones de contorno Dirichlet y Robin.
- Resolución mediante NumPy y Gauss-Seidel.
- Verificación mediante una solución manufacturada.
- Simulación de un caso físico de conducción térmica.
- Estudios de convergencia y balances globales.
- Tests automatizados.
- Generación de gráficas y archivos CSV.

## 2. Estructura del proyecto

```text
.
├── src/
│   └── minipde/
│       ├── mesh.py
│       ├── boundary_conditions.py
│       ├── operators.py
│       ├── linear_solvers.py
│       └── models/
│           └── diffusion_stationary.py
├── examples/
│   └── activity1_diffusion.py
├── tests/
│   └── test_diffusion_stationary.py
├── figures/
├── reports/
├── requirements.txt
├── README.md
└── .gitignore
```

### Responsabilidades de los módulos

`mesh.py`: generación de mallas uniformes.

`diffusion_stationary.py`: definición y validación de los parámetros del problema.

`operators.py`: ensamblaje del sistema lineal.

`boundary_conditions.py`: imposición de las condiciones Dirichlet y Robin.

`linear_solvers.py`: resolución mediante NumPy y Gauss-Seidel.

`activity1_diffusion.py`: ejecución de los experimentos, cálculo de errores, estudios de convergencia y generación de resultados.

`test_diffusion_stationary.py`: pruebas automatizadas del ensamblaje, las condiciones de contorno y los métodos numéricos.

## 3. Instalación


En linux se necesita Python 3 con las dependencias indicadas en `requirements.txt`.

Desde la raíz del repositorio, crear un entorno virtual:

```bash
python3 -m venv .venv
```

Activarlo en Linux:

```bash
source .venv/bin/activate
```

Instalar las dependencias:

```bash
pip install -r requirements.txt
```

## 4. Ejecución

Desde la raíz del repositorio:

```bash
PYTHONPATH=src python examples/activity1_diffusion.py
```

Este comando ejecuta los experimentos numéricos y genera las figuras y los archivos CSV correspondientes.


## 5. Resultados generados

Las figuras se almacenan en `figures/`:

```text
convergence.png
physical_case.png
physical_convergence.png
```

Los resultados tabulados se almacenan en `reports/`:

```text
convergence.csv
physical_convergence.csv
```

Los archivos de convergencia incluyen errores, órdenes observados, residuos y defectos del balance.

Las gráficas de convergencia utilizan escalas logarítmicas en ambos ejes e incluyen una referencia de segundo orden.

## 6. Tests

Los tests pueden ejecutarse desde la raíz del proyecto mediante:

```bash
PYTHONPATH=src:. python -m pytest -q
```

Se incluyen comprobaciones de:

- Ensamblaje del operador interior.
- Imposición de condiciones de contorno.
- Solución de un caso de referencia.
- Comparación entre NumPy y Gauss-Seidel.
- Verificación con solución manufacturada.
- Conservación mediante el balance global de energía.


## 7. Reproducibilidad

Los parámetros de ambos experimentos se encuentran definidos en el script de ejemplo.

La ejecución reproduce los estudios de convergencia, las gráficas y los archivos de resultados sin necesidad de modificar manualmente los datos.

El repositorio contiene el código fuente, las dependencias y las pruebas necesarias para comprobar la implementación.