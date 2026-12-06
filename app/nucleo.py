"""app.nucleo: as contas do modelo de Samuelson (1969).

Cada funcao aqui e uma equacao do projeto do TCC e nao guarda nada de uma
chamada para a outra, entao da pra testar uma de cada vez (F6 a F11). E o lado
de calculo da divisao que o NF5 pede.

Uma convencao importante: R e rf sao fatores de retorno BRUTO (1.02, 1.008) e
nao a variacao. O retorno bruto da carteira fica

    R_p = rf + alpha * (R - rf)        e o excesso e (R - rf).

Quem chama estas funcoes faz a conversao antes: pega os retornos liquidos do
mercado, soma 1 e corta em zero (a acao nao pode valer menos que nada). Isso
acontece no app.agente, para achar a carteira, e no app.graficos, nas figuras
que refazem a otimizacao. A simulacao pra frente, no app.principal, sorteia
dos mesmos cenarios em que a carteira foi escolhida.

O modelo so esta definido com R_p > 0 em todos os cenarios, porque e isso que
mantem a riqueza positiva. As funcoes que usam o R_p levantam ValueError fora
disso, em vez de corrigir o valor.
"""

import numpy as np
from scipy import optimize

# margens do R_p do pior cenario onde o brentq comeca a procurar a raiz (1 ativo so).
# A busca comeca com o R_p a 1e-2 de zero e so chega mais perto se o G ainda nao
# trocou de sinal. Para em 1e-12, que ainda fica bem acima do erro de
# arredondamento na conta do R_p.
_MARGENS_R_P = 10.0 ** -np.arange(2, 13)


def _retorno_carteira(alpha, excesso, rf):
    """R_p = rf + alpha^T(R - rf*1) em cada cenario.

    Com R_p <= 0 a riqueza do periodo seguinte nao seria positiva, e o modelo so
    esta definido com riqueza positiva. Por isso levanta ValueError em vez de
    seguir a conta com esse valor.
    """
    R_p = rf + excesso @ alpha
    if R_p.min() <= 0.0:
        raise ValueError(
            f"R_p <= 0 em {int(np.sum(R_p <= 0.0))} cenario(s) com alpha = {alpha}: a riqueza "
            "do periodo seguinte nao seria positiva, e o modelo so esta definido com riqueza positiva."
        )
    return R_p


def funcao_foc(alpha, R, rf, gamma):
    """G(alpha) = E[(R - rf*1) / R_p^gamma], com R_p = rf + alpha^T(R - rf*1). Um valor por ativo. (F6)"""
    alpha = np.asarray(alpha, dtype=float)
    excesso = R - rf                                    # (n, N)
    R_p = _retorno_carteira(alpha, excesso, rf)          # (n,)
    pesos = R_p ** (-gamma)
    return (excesso.T @ pesos) / R.shape[0]


def _objetivo_J(alpha, R, rf, gamma):
    """J(alpha) = E[u(R_p)]. E esta a funcao que o otimizador maximiza; a derivada dela e o G."""
    excesso = R - rf
    R_p = _retorno_carteira(alpha, excesso, rf)
    if np.isclose(gamma, 1.0):
        u = np.log(R_p)
    else:
        u = R_p ** (1.0 - gamma) / (1.0 - gamma)
    return float(u.mean())


def _foc_um_ativo(a, R, rf, gamma):
    """O G de um ativo so, como numero, que e o que o brentq pede."""
    return float(funcao_foc(np.array([a]), R, rf, gamma)[0])


def resolver_alpha_otimo(R, rf, gamma, tol=1e-10, maxiter=200, alpha0=None):
    """Acha o alpha que zera a condicao de primeira ordem, G()=0. (F6)

    Como no projeto, o alpha pode ficar negativo (venda a descoberto) e pode
    passar de 1 (alavancagem). O unico limite e o da solvencia, R_p > 0 em
    todos os cenarios, senao a riqueza do periodo seguinte nao seria positiva.

    Com 1 ativo so, esse limite e o intervalo aberto
        -rf/(R_max - rf) < alpha < -rf/(R_min - rf),
    que so depende do maior e do menor R da amostra. O G vai a +infinito na
    ponta de baixo e a -infinito na de cima e e decrescente, entao a raiz
    existe, e unica e fica dentro do intervalo. O brentq procura entre dois
    pontos do intervalo em que o R_p do pior cenario ainda e positivo.

    Com 2 ativos ou mais usa o SLSQP, que nao tem essa garantia: se ele passar
    por uma carteira com R_p <= 0 em algum cenario, levanta RuntimeError.

    Tambem levanta RuntimeError quando nao existe alpha* finito e quando a raiz
    fica mais perto do limite do que a conta em ponto flutuante consegue separar.
    """
    R = np.asarray(R, dtype=float)
    N = R.shape[1]
    if alpha0 is None:
        alpha0 = np.full(N, 1.0 / N)

    if N >= 2:
        try:
            res = optimize.minimize(
                lambda a: -_objetivo_J(a, R, rf, gamma), np.asarray(alpha0, float),
                jac=lambda a: -funcao_foc(a, R, rf, gamma),
                method="SLSQP",
                options={"ftol": tol, "maxiter": int(maxiter), "disp": False})
            _retorno_carteira(res.x, R - rf, rf)  # confere tambem o ponto final
        except ValueError as erro:
            raise RuntimeError(
                f"com {N} ativos o SLSQP passou por uma carteira com R_p <= 0 em algum "
                "cenario; a busca restrita ao intervalo de solvencia so esta feita para 1 ativo."
            ) from erro
        if not res.success:
            raise RuntimeError(
                f"SLSQP nao convergiu em {N} ativos: {res.message} "
                f"(nit={res.nit}). Tente outro alpha0 ou mais iteracoes."
            )
        return res.x.copy()

    # 1 ativo so. Com alpha < 0 o primeiro R_p a chegar em zero e o do maior R;
    # com alpha > 0, o do menor R.
    R_min, R_max = float(R[:, 0].min()), float(R[:, 0].max())
    if not R_min < rf < R_max:
        raise RuntimeError(
            f"nao existe alpha* finito: os cenarios de R vao de {R_min:.6f} a {R_max:.6f} "
            f"e o rf e {rf:.6f}. A amostra precisa ter cenarios acima e abaixo de rf."
        )
    sem_troca = (f"do intervalo de solvencia, nem com o R_p do pior cenario a {_MARGENS_R_P[-1]:.0e} "
                 "de zero: a raiz fica mais perto do limite do que a conta em ponto flutuante "
                 "consegue separar. Costuma acontecer com gamma abaixo de 1 e retornos muito dispersos.")
    args = (R, rf, gamma)
    for margem in _MARGENS_R_P:
        lo = (margem - rf) / (R_max - rf)  # alpha em que o R_p do maior R vale a margem
        if _foc_um_ativo(lo, *args) > 0:
            break
    else:
        raise RuntimeError("G sem troca de sinal na ponta de baixo " + sem_troca)
    for margem in _MARGENS_R_P:
        hi = (margem - rf) / (R_min - rf)  # alpha em que o R_p do menor R vale a margem
        if _foc_um_ativo(hi, *args) < 0:
            break
    else:
        raise RuntimeError("G sem troca de sinal na ponta de cima " + sem_troca)
    return np.array([optimize.brentq(_foc_um_ativo, lo, hi, args=args, xtol=tol)])


def phi_chapeu(alpha, R, rf, gamma):
    """Phi_chapeu = E[R_p^(1-gamma)] da carteira otima (ou E[ln R_p] se gamma=1). (F7)"""
    alpha = np.asarray(alpha, dtype=float)
    R_p = _retorno_carteira(alpha, R - rf, rf)
    if np.isclose(gamma, 1.0):
        return float(np.mean(np.log(R_p)))
    return float(np.mean(R_p ** (1.0 - gamma)))


def recorrencia_A(phi, beta, gamma, T):
    """A_T=1; A_t=[1 + (beta*A_{t+1}*Phi_chapeu)^(1/gamma)]^gamma, t=T-1..0. Sao T+1 valores. (F8)"""
    A = np.empty(T + 1)
    if np.isclose(gamma, 1.0):
        # caso gamma=1 (utilidade log): A_t = (1-beta^(T-t+1))/(1-beta), nao usa o phi
        for t in range(T + 1):
            A[t] = (1 - beta ** (T - t + 1)) / (1 - beta)
        return A
    A[T] = 1.0
    inv_g = 1.0 / gamma
    for t in range(T - 1, -1, -1):
        inner = beta * A[t + 1] * phi
        A[t] = (1.0 + inner ** inv_g) ** gamma if inner > 0 else 1.0
    return A


def fracoes_consumo(A, gamma):
    """theta_t = A_t^(-1/gamma) (ou 1/A_t se gamma=1). (F8)"""
    A = np.asarray(A, dtype=float)
    if np.isclose(gamma, 1.0):
        return 1.0 / A
    return A ** (-1.0 / gamma)


def recorrencia_B(A, phi, beta):
    """B_T=0; B_t = -A_t*ln(A_t) + beta*A_{t+1}*ln(beta*A_{t+1}) + beta*A_{t+1}*Phi + beta*B_{t+1}. (F11)

    So existe no caso gamma=1, em que V_t(W) = A_t*ln(W) + B_t. O B_t junta o
    que nao depende de W e sai de colocar na equacao de Bellman o consumo
    otimo W_t/A_t e a poupanca beta*A_{t+1}*W_t/A_t. O Phi aqui e o do caso
    log, Phi_chapeu = E[ln R_p]. Sao T+1 valores, como os do A.
    """
    A = np.asarray(A, dtype=float)
    T = A.shape[0] - 1
    B = np.zeros(T + 1)
    for t in range(T - 1, -1, -1):
        B[t] = (-A[t] * np.log(A[t]) + beta * A[t + 1] * np.log(beta * A[t + 1])
                + beta * A[t + 1] * phi + beta * B[t + 1])
    return B


def funcao_valor(A, W, gamma, B=None):
    """V_t(W) = A_t*W^(1-gamma)/(1-gamma) (gamma diferente de 1) ou A_t*ln(W) + B_t (gamma=1). (F11)

    Com gamma=1 a funcao valor tem o termo B_t da recorrencia_B, e sem ele o
    resultado so valeria em t=T; por isso o B e obrigatorio nesse caso. Com
    gamma diferente de 1 esse termo nao existe e o B e ignorado.
    """
    A = np.asarray(A, dtype=float)
    if np.isclose(gamma, 1.0):
        if B is None:
            raise ValueError(
                "com gamma=1 a funcao valor precisa do termo B_t "
                "(nucleo.recorrencia_B); sem ele o valor so vale em t=T."
            )
        return A * np.log(W) + np.asarray(B, dtype=float)
    return A * W ** (1.0 - gamma) / (1.0 - gamma)


def propagar_riqueza(w0, theta, alpha, R, rf):
    """Simula pra frente (Etapas 5 e 6). Em cada periodo consome theta*W,
    investe o que sobrou no alpha otimo e calcula a riqueza do periodo seguinte,
    W = poupanca * R_p. (F9, F10)

    Recebe: w0 (riqueza inicial), theta (as fracoes de consumo, T+1 valores),
    alpha (a carteira otima), R (os retornos brutos sorteados, um por periodo
    e por caminho) e rf (o fator livre de risco bruto).

    Os retornos tem que vir dos cenarios em que o alpha foi escolhido (o
    app.principal sorteia deles). Assim o R_p e positivo em todo periodo e a
    riqueza tambem. Se algum R_p sair <= 0, levanta ValueError em vez de
    seguir com riqueza negativa.

    Devolve um dicionario com W (riqueza), c (consumo) e S (poupanca), cada um
    com uma linha por caminho e uma coluna por periodo.
    """
    R = np.asarray(R, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    theta = np.asarray(theta, dtype=float)
    n_paths, T, _ = R.shape
    W = np.empty((n_paths, T + 1))
    c = np.empty((n_paths, T + 1))
    S = np.empty((n_paths, T + 1))
    W[:, 0] = w0
    for t in range(T):
        c[:, t] = theta[t] * W[:, t]
        S[:, t] = W[:, t] - c[:, t]
        R_p = _retorno_carteira(alpha, R[:, t, :] - rf, rf)
        W[:, t + 1] = S[:, t] * R_p
    # Condicao terminal: consome toda a riqueza (theta_T = 1).
    c[:, T] = theta[T] * W[:, T]
    S[:, T] = W[:, T] - c[:, T]
    return {"W": W, "c": c, "S": S}
