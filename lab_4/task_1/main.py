"""
Замена: z = y'  ->  y' = z,
                     z' = [x(2x+1) z - (2x+1) y] / [x^2 (x+1)]
"""
import math

A, B = 1.0, 2.0
Y0, Z0 = 2.0, 4.0 # y(1), y'(1)
H_DEFAULT = 0.1


def f(x, y, z):
    """y' = z."""
    return z


def g(x, y, z):
    """z' = y''."""
    return ((2 * x + 1) * (x * z - y)) / (x * x * (x + 1))


def exact(x):
    return x * x + x + x * math.log(x)


def F(x, u):
    """Правая часть векторной системы u' = F(x, u), u = (y, z)."""
    return (f(x, u[0], u[1]), g(x, u[0], u[1]))


def make_grid(h):
    n = round((B - A) / h)
    return n, [A + k * h for k in range(n + 1)]


def euler(h):
    """Явный метод Эйлера"""
    n, xs = make_grid(h)
    y, z = [Y0], [Z0]
    for k in range(n):
        fk, gk = F(xs[k], (y[k], z[k]))
        y.append(y[k] + h * fk)
        z.append(z[k] + h * gk)
    return xs, y


def rk4_step(x, u, h):
    """Один шаг метода Рунге-Кутты 4-го порядка"""
    k1 = [h * v for v in F(x, u)]
    k2 = [h * v for v in F(x + h / 2, (u[0] + k1[0] / 2, u[1] + k1[1] / 2))]
    k3 = [h * v for v in F(x + h / 2, (u[0] + k2[0] / 2, u[1] + k2[1] / 2))]
    k4 = [h * v for v in F(x + h, (u[0] + k3[0], u[1] + k3[1]))]
    return tuple(u[i] + (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6 for i in range(2))


def runge_kutta4(h):
    n, xs = make_grid(h)
    u = (Y0, Z0)
    y = [u[0]]
    for k in range(n):
        u = rk4_step(xs[k], u, h)
        y.append(u[0])
    return xs, y


def adams4(h):
    """Явный метод Адамса 4-го порядка. Первые три узла считаются методом Рунге-Кутты 4-го порядка."""
    n, xs = make_grid(h)
    u = [(Y0, Z0)]
    for k in range(min(3, n)):
        u.append(rk4_step(xs[k], u[k], h))
    fv = [F(xs[k], u[k]) for k in range(len(u))]       # (f_k, g_k)
    for k in range(3, n):
        new = tuple(
            u[k][i] + h / 24 * (55 * fv[k][i] - 59 * fv[k - 1][i]
                                + 37 * fv[k - 2][i] - 9 * fv[k - 3][i])
            for i in range(2)
        )
        u.append(new)
        fv.append(F(xs[k + 1], new))
    return xs, [p[0] for p in u]


METHODS = [
    ("Метод Эйлера", euler, 1),
    ("Метод Рунге-Кутты 4-го порядка", runge_kutta4, 4),
    ("Метод Адамса 4-го порядка", adams4, 4),
]


# Вывод
def analyse(name, method, p, h):
    xs, yh = method(h)
    _, yh2 = method(h / 2)
    n = len(xs) - 1

    print("=" * 96)
    print(f"{name}  (p = {p}),  h = {h},  N = {n}")
    print("=" * 96)
    print(f"{'k':>3} {'x_k':>7} {'y_h':>14} {'y_h/2':>14} {'y точное':>14} "
          f"{'|y_h - y*|':>11} {'|y_h/2 - y*|':>12} {'R (Р-Р)':>11}")

    max_exact_h = max_exact_h2 = max_rr = 0.0
    for k in range(n + 1):
        yh_k = yh[k]
        yh2_k = yh2[2 * k] # совпадающий узел сетки h/2
        ye = exact(xs[k])
        e_h = abs(yh_k - ye)
        e_h2 = abs(yh2_k - ye)
        # оценка погрешности решения с шагом h/2 по Рунге-Ромбергу
        r = abs(yh2_k - yh_k) / (2 ** p - 1)
        max_exact_h = max(max_exact_h, e_h)
        max_exact_h2 = max(max_exact_h2, e_h2)
        max_rr = max(max_rr, r)
        print(f"{k:>3} {xs[k]:>7.3f} {yh_k:>14.9f} {yh2_k:>14.9f} {ye:>14.9f} "
              f"{e_h:>11.3e} {e_h2:>12.3e} {r:>11.3e}")

    print("-" * 96)
    print(f"max |y_h   - y_точн|              = {max_exact_h:.3e}")
    print(f"max |y_h/2 - y_точн|              = {max_exact_h2:.3e}")
    print(f"max оценка Рунге-Ромберга (h/2)   = {max_rr:.3e}   "
          f"[R = |y_h/2 - y_h| / (2^{p} - 1)]")
    if max_exact_h2 > 0:
        print(f"Фактическое отношение погрешностей при h и h/2 = "
              f"{max_exact_h / max_exact_h2:.2f}  (ожидается ~ 2^{p} = {2 ** p})")
    print()
    return xs, yh, max_exact_h


def main():
    h = 0.25

    summary = []
    for name, method, p in METHODS:
        _, _, err = analyse(name, method, p, h)
        summary.append((name, err))

    print("=" * 96)
    print("Итог: максимальная погрешность относительно точного решения (шаг h)")
    for name, err in summary:
        print(f"  {name:<36} {err:.3e}")

    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 5))
    xe = [A + i * (B - A) / 200 for i in range(201)]
    plt.plot(xe, [exact(x) for x in xe], "k-", label="точное")
    for (name, method, _), st in zip(METHODS, ["o--", "s--", "^--"]):
        xs, ys = method(h)
        plt.plot(xs, ys, st, markersize=4, label=name)
    plt.grid(True)
    plt.legend()
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"h = {h}")
    plt.show()


if __name__ == "__main__":
    main()