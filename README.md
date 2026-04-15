# Motor de Inferencia Bayesiana: Terremotos, Robos y Alarmas

Implementación del problema de Judea Pearl usando inferencia bayesiana por marginalización.

## Modelo

El sistema consta de tres variables binarias:
- **B (Burglary/Robo)**: Ocurre un robo
- **E (Earthquake/Terremoto)**: Ocurre un terremoto
- **A (Alarm/Alarma)**: La alarma suena

### Parámetros

- $P(B = 1) = 0.01$
- $P(E = 1) = 0.01$
- $P(A = 1 | B, E) = [A = (B \vee E)]$ (determinista: alarma = robo OR terremoto)

## Uso

```bash
python motor_inferencia.py
```

## Funciones Principales

### `prob_conjunta(b, e, a)`
Calcula la probabilidad conjunta $P(B=b, E=e, A=a)$ usando la regla de la cadena para redes bayesianas:
$$P(B, E, A) = P(B) \cdot P(E) \cdot P(A | B, E)$$

### `inferencia_marginal(query, evidencia)`
Calcula probabilidades condicionales por marginalización:
$$P(\text{query} | \text{evidencia}) = \frac{P(\text{query, evidencia})}{P(\text{evidencia})}$$

Enumera todas las combinaciones de variables y suma sobre las ocultas.

## Resultados

El script demuestra el efecto **Explain Away**:
- Al observar solo que la alarma sonó, la probabilidad de robo es alta (**0.5025**).
- Al observar además que hubo un terremoto, la probabilidad de robo se reduce drásticamente (**0.0100**).

Esta reducción ocurre aunque robo y terremoto sean independientes a priori, demostrando que una causa explicada reduce la necesidad de atribuir la alarma a otra causa.
