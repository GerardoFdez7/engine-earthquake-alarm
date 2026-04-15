"""Motor de inferencia para el problema de Judea Pearl: Terremotos, Robos y Alarmas.

El modelo usa tres variables binarias:
- B: Burglary / Robo
- E: Earthquake / Terremoto
- A: Alarm / Alarma

Supuestos del laboratorio:
- P(B = 1) = epsilon
- P(E = 1) = epsilon
- P(A = 1 | B, E) = [A = (B OR E)]

Es decir, la alarma es determinista: suena si y solo si hay un robo o un terremoto.
"""

from itertools import product

EPSILON = 0.01


def prob_b(b: int) -> float:
    """Prior de Robo: P(B=b)."""
    return EPSILON if b == 1 else 1.0 - EPSILON


def prob_e(e: int) -> float:
    """Prior de Terremoto: P(E=e)."""
    return EPSILON if e == 1 else 1.0 - EPSILON


def prob_a_given_b_e(a: int, b: int, e: int) -> float:
    """Modelo determinista de la alarma: P(A=a | B=b, E=e).

    Según la red bayesiana del enunciado, la alarma vale exactamente el OR lógico
    de Robo y Terremoto. Esto implementa la distribución condicional de la diapositiva:
    P(A = 1 | B, E) = [A = (B OR E)].
    """
    alarma = 1 if (b == 1 or e == 1) else 0
    return 1.0 if a == alarma else 0.0


def prob_conjunta(b: int, e: int, a: int) -> float:
    """Retorna la probabilidad conjunta P(B=b, E=e, A=a).

    Usamos la regla de la cadena para redes bayesianas:
    P(B, E, A) = P(B) * P(E) * P(A | B, E)
    """
    return prob_b(b) * prob_e(e) * prob_a_given_b_e(a, b, e)


def _variables_en_query_y_evidencia(query: dict, evidencia: dict) -> list[str]:
    variables = sorted(set(query) | set(evidencia))
    for variable in ("B", "E", "A"):
        if variable not in variables:
            variables.append(variable)
    return variables


def inferencia_marginal(query: dict, evidencia: dict) -> float:
    """Calcula P(query | evidencia) por marginalización completa.

    La idea es aplicar la definición:
    P(query | evidencia) = P(query, evidencia) / P(evidencia)

    y obtener cada término sumando sobre las variables ocultas:
    - Numerador: se fija query + evidencia y se suman los estados faltantes.
    - Denominador: se fija solo evidencia y se suman los demás estados posibles.

    Parámetros
    ----------
    query : dict
        Estado deseado, por ejemplo {"B": 1}.
    evidencia : dict
        Observaciones conocidas, por ejemplo {"A": 1}.
    """
    variables = _variables_en_query_y_evidencia(query, evidencia)

    def consistente(asignacion: dict, evidencia_fija: dict) -> bool:
        for variable, valor in evidencia_fija.items():
            if asignacion[variable] != valor:
                return False
        return True

    def sumar_probabilidad(condiciones_fijas: dict) -> float:
        total = 0.0
        for valores in product([0, 1], repeat=len(variables)):
            asignacion = dict(zip(variables, valores))
            if consistente(asignacion, condiciones_fijas):
                total += prob_conjunta(asignacion["B"], asignacion["E"], asignacion["A"])
        return total

    evidencia_total = {**evidencia}
    joint_total = {**evidencia, **query}

    prob_evidencia = sumar_probabilidad(evidencia_total)
    if prob_evidencia == 0.0:
        raise ValueError("La evidencia tiene probabilidad cero bajo este modelo.")

    prob_joint = sumar_probabilidad(joint_total)
    return prob_joint / prob_evidencia


def formatear_probabilidad(valor: float) -> str:
    return f"{valor:.4f}"


if __name__ == "__main__":
    # Task 2.2: prior del efecto. Se marginaliza sobre B y E:
    # P(A=1) = sum_b sum_e P(B=b, E=e, A=1)
    prior_alarma = inferencia_marginal({"A": 1}, {})

    # Task 2.3: diagnóstico simple.
    # P(B=1 | A=1) = P(B=1, A=1) / P(A=1)
    p_b_dado_a = inferencia_marginal({"B": 1}, {"A": 1})

    # Task 2.3: explain away.
    # P(B=1 | A=1, E=1) = P(B=1, A=1, E=1) / P(A=1, E=1)
    p_b_dado_a_y_e = inferencia_marginal({"B": 1}, {"A": 1, "E": 1})

    print(f"P(A = 1) = {formatear_probabilidad(prior_alarma)}")
    print(f"P(B = 1 | A = 1) = {formatear_probabilidad(p_b_dado_a)}")
    print(f"P(B = 1 | A = 1, E = 1) = {formatear_probabilidad(p_b_dado_a_y_e)}")
    print()
    print(
        "Comentario: al observar solo la alarma, la probabilidad de robo sube a "
        f"{formatear_probabilidad(p_b_dado_a)}. Pero al además observar un terremoto, "
        f"esa probabilidad baja a {formatear_probabilidad(p_b_dado_a_y_e)}. "
        "Esto demuestra Explain Away: una causa explicada (terremoto) reduce la "
        "necesidad de atribuir la alarma a la otra causa (robo), aunque B y E sean independientes a priori."
    )
