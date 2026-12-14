"""
Задание 4.2, вариант 30.

Краевая задача:
    (x^2 + 1) y'' - 2 y = 0,  x in [0, 2]
    y'(0) = 0                 (условие 2-го рода слева)
    y(2) - y'(2) = 1          (условие 3-го рода справа)
Точное решение: y = x^2 + 1.

Реализованы (по методичке, п. 4.2):
  1) метод стрельбы (4.32)-(4.34): задача Коши решается методом Рунге-Кутты
     4-го порядка, неизвестный параметр eta = y(0), корень уравнения
     Phi(eta) = y(2; eta) - y'(2; eta) - 1 = 0 ищется методом секущих (4.34);
  2) конечно-разностный метод (4.35)-(4.41), прогонка:
        a) граничные условия аппроксимируются односторонними разностями
           1-го порядка (4.40)  -> трёхдиагональная система, порядок 1;
        b) граничные условия аппроксимируются разностями 2-го порядка (4.41)
           -> первая и последняя строки приводятся к трёхдиагональному виду
           исключением y_2 и y_{N-2}, порядок 2.
Оценка погрешности: метод Рунге-Ромберга (расчёт с шагами h и h/2)
и сравнение с точным решением.

Запуск:  python boundary_variant30.py          (шаг спросит)
         python boundary_variant30.py 0.05
"""
A, B = 0.0, 2.0
H_DEFAULT = 0.1
EPS = 1e-10


def exact(x):
    return x * x + 1


# Уравнение в виде y'' + p(x) y' + q(x) y = f(x)
def p_(x):
    return 0.0


def q_(x):
    return -2.0 / (x * x + 1)


def f_(x):
    return 0.0


# Граничные условия:  левое  alpha*y(A) + beta*y'(A) = gamma_l
#                     правое delta*y(B) + kappa*y'(B) = gamma_r
AL, BE, GL = 0.0, 1.0, 0.0      # y'(0) = 0
DE, KA, GR = 1.0, -1.0, 1.0     # y(2) - y'(2) = 1


def make_grid(h):
    n = round((B - A) / h)
    return n, [A + k * h for k in range(n + 1)]


# Метод стрельбы
def rhs(x, y, z):
    """y' = z,  z' = f - p z - q y."""
    return z, f_(x) - p_(x) * z - q_(x) * y


def rk4(y0, z0, h):
    n, xs = make_grid(h)
    ys, zs = [y0], [z0]
    y, z = y0, z0
    for k in range(n):
        x = xs[k]
        k1 = rhs(x, y, z)
        k2 = rhs(x + h / 2, y + h / 2 * k1[0], z + h / 2 * k1[1])
        k3 = rhs(x + h / 2, y + h / 2 * k2[0], z + h / 2 * k2[1])
        k4 = rhs(x + h, y + h * k3[0], z + h * k3[1])
        y += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        z += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        ys.append(y)
        zs.append(z)
    return xs, ys, zs


def shooting(h, verbose=False):
    """Метод стрельбы. Неизвестный параметр eta = y(A) (т.к. y'(A) задано).
    Левое условие: BE*y'(A) = GL - AL*y(A)  ->  y'(A) = (GL - AL*eta)/BE = 0."""
    def solve(eta):
        z0 = (GL - AL * eta) / BE
        return rk4(eta, z0, h)

    def Phi(eta):
        _, ys, zs = solve(eta)
        return DE * ys[-1] + KA * zs[-1] - GR

    e0, e1 = 0.0, 1.0
    p0, p1 = Phi(e0), Phi(e1)
    if verbose:
        print(f"{'j':>3} {'eta_j':>16} {'Phi(eta_j)':>16}")
        print(f"{0:>3} {e0:>16.10f} {p0:>16.4e}")
        print(f"{1:>3} {e1:>16.10f} {p1:>16.4e}")
    j = 1
    while abs(p1) > EPS and j < 50:
        e2 = e1 - (e1 - e0) / (p1 - p0) * p1
        e0, p0 = e1, p1
        e1, p1 = e2, Phi(e2)
        j += 1
        if verbose:
            print(f"{j:>3} {e1:>16.10f} {p1:>16.4e}")
    xs, ys, _ = solve(e1)
    return xs, ys


# Конечно-разностный метод
def thomas(a, b, c, d):
    """Прогонка для a_i y_{i-1} + b_i y_i + c_i y_{i+1} = d_i."""
    n = len(d)
    P, Q = [0.0] * n, [0.0] * n
    P[0] = -c[0] / b[0]
    Q[0] = d[0] / b[0]
    for i in range(1, n):
        den = b[i] + a[i] * P[i - 1]
        P[i] = -c[i] / den
        Q[i] = (d[i] - a[i] * Q[i - 1]) / den
    y = [0.0] * n
    y[-1] = Q[-1]
    for i in range(n - 2, -1, -1):
        y[i] = P[i] * y[i + 1] + Q[i]
    return y


def finite_difference(h, order=1):
    n, xs = make_grid(h)
    a = [0.0] * (n + 1)
    b = [0.0] * (n + 1)
    c = [0.0] * (n + 1)
    d = [0.0] * (n + 1)

    # внутренние узлы: центральные разности O(h^2)
    for k in range(1, n):
        x = xs[k]
        a[k] = 1 / h ** 2 - p_(x) / (2 * h)
        b[k] = -2 / h ** 2 + q_(x)
        c[k] = 1 / h ** 2 + p_(x) / (2 * h)
        d[k] = f_(x)

    if order == 1:
        # y'_0 = (y1-y0)/h,  y'_N = (yN-y_{N-1})/h
        b[0] = AL - BE / h
        c[0] = BE / h
        d[0] = GL
        a[n] = -KA / h
        b[n] = DE + KA / h
        d[n] = GR
    else:
        # y'_0 = (-3y0+4y1-y2)/(2h),  y'_N = (3yN-4y_{N-1}+y_{N-2})/(2h)
        # левая строка: (AL - 3BE/(2h)) y0 + (4BE/(2h)) y1 - (BE/(2h)) y2 = GL
        l0, l1, l2 = AL - 3 * BE / (2 * h), 4 * BE / (2 * h), -BE / (2 * h)
        # исключаем y2 с помощью уравнения k=1:  y2 = (d1 - a1 y0 - b1 y1)/c1
        b[0] = l0 - l2 * a[1] / c[1]
        c[0] = l1 - l2 * b[1] / c[1]
        d[0] = GL - l2 * d[1] / c[1]
        # правая строка: r0 y_{N-2} + r1 y_{N-1} + r2 y_N = GR
        r0, r1, r2 = KA / (2 * h), -4 * KA / (2 * h), DE + 3 * KA / (2 * h)
        # исключаем y_{N-2} с помощью уравнения k=N-1
        m = n - 1
        a[n] = r1 - r0 * b[m] / a[m]
        b[n] = r2 - r0 * c[m] / a[m]
        d[n] = GR - r0 * d[m] / a[m]

    y = thomas(a, b, c, d)
    return xs, y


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
    m_h = m_h2 = m_r = 0.0
    for k in range(n + 1):
        ye = exact(xs[k])
        e_h = abs(yh[k] - ye)
        e_h2 = abs(yh2[2 * k] - ye)
        r = abs(yh2[2 * k] - yh[k]) / (2 ** p - 1)
        m_h, m_h2, m_r = max(m_h, e_h), max(m_h2, e_h2), max(m_r, r)
        print(f"{k:>3} {xs[k]:>7.3f} {yh[k]:>14.9f} {yh2[2 * k]:>14.9f} {ye:>14.9f} "
              f"{e_h:>11.3e} {e_h2:>12.3e} {r:>11.3e}")
    print("-" * 96)
    print(f"max |y_h   - y_точн|              = {m_h:.3e}")
    print(f"max |y_h/2 - y_точн|              = {m_h2:.3e}")
    print(f"max оценка Рунге-Ромберга (h/2)   = {m_r:.3e}   "
          f"[R = |y_h/2 - y_h| / (2^{p} - 1)]")
    if m_h2 > 0:
        print(f"Отношение погрешностей при h и h/2 = {m_h / m_h2:.2f}  "
              f"(ожидается ~ 2^{p} = {2 ** p})")
    print()
    return m_h


def main():
    h = 0.5

    print("Вариант 30: (x^2+1) y'' - 2y = 0,  y'(0) = 0,  y(2) - y'(2) = 1,  x in [0,2]")
    print("Точное решение: y = x^2 + 1\n")

    print(f"Итерации метода стрельбы (метод секущих, eps = {EPS:.0e}), h = {h:g}")
    shooting(h, verbose=True)
    print()

    res = []
    res.append(("Метод стрельбы (РК4 + секущие)",
                analyse("Метод стрельбы", shooting, 4, h)))
    res.append(("Конечные разности, ГУ 1-го порядка (4.40)",
                analyse("Конечно-разностный метод, ГУ 1-го порядка (4.40)",
                        lambda hh: finite_difference(hh, 1), 1, h)))
    res.append(("Конечные разности, ГУ 2-го порядка (4.41)",
                analyse("Конечно-разностный метод, ГУ 2-го порядка (4.41)",
                        lambda hh: finite_difference(hh, 2), 2, h)))

    print("=" * 96)
    print("Итог: максимальная погрешность относительно точного решения (шаг h)")
    for name, err in res:
        print(f"  {name:<46} {err:.3e}")

    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 5))
    xe = [A + i * (B - A) / 200 for i in range(201)]
    plt.plot(xe, [exact(x) for x in xe], "k-", label="точное")
    xs, ys = shooting(h)
    plt.plot(xs, ys, "o--", ms=4, label="стрельба")
    xs, ys = finite_difference(h, 1)
    plt.plot(xs, ys, "s--", ms=4, label="разностный, 1-й порядок ГУ")
    xs, ys = finite_difference(h, 2)
    plt.plot(xs, ys, "^--", ms=4, label="разностный, 2-й порядок ГУ")
    plt.grid(True)
    plt.legend()
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"h = {h}")
    plt.show()


if __name__ == "__main__":
    main()