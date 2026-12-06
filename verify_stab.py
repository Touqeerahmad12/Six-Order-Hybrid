import sympy as sp
z, x, s = sp.symbols('z x s'); u = sp.symbols('u', positive=True); y = sp.symbols('y', positive=True)
al = [sp.Rational(125, 384)*c for c in (-3, -1, 18, -18, 1, 3)]
ga = [sp.Rational(25, 768)*c for c in (145, -387, 402, -238, 93, -15)]
# Lemma 1
h, k = 1, 5
Ea = lambda g: g.subs(s, k)-g.subs(s, 0)-k*sp.diff(g, s).subs(s, sp.Rational(k, 2))-sum(al[j]*g.subs(s, j) for j in range(6))
Eb = lambda g: g.subs(s, sp.Rational(k, 2))-g.subs(s, 0)-sp.Rational(k, 2)*sp.diff(g, s).subs(s, 0)-sum(ga[j]*g.subs(s, j) for j in range(6))
print('Ea', [Ea(s**r) for r in range(8)])
print('Eb', [Eb(s**r) for r in range(7)])
for q in (2, 3, 4):
    Q = sum(x**j/sp.factorial(j) for j in range(q+1))
    Qz = Q.subs(x, z/5)
    A = sum(al[j]*Qz**j for j in range(6)); B = sum(ga[j]*Qz**j for j in range(6))
    R = sp.Poly(sp.expand(1+A+z*(1+z/2+B)), z)
    co = R.all_coeffs()[::-1]
    dev = [co[j]-sp.Rational(1, sp.factorial(j)) for j in range(len(co))]
    first = next(j for j in range(len(co)) if dev[j] != 0)
    print('q', q, 'deg', R.degree(), 'first deviation z^%d' % first, dev[first])
    print('  coeffs', co)
    P = sp.Poly(sp.expand(R.as_expr().subs(z, -x)**2-1), x)
    Pq = sp.Poly(sp.cancel(P.as_expr()/x), x)
    roots = [r for r in Pq.real_roots() if r > 0]
    print('  all positive roots:', [sp.N(r,8) for r in roots], ' in (0,12]:', sum(1 for r in roots if r <= 12), ' first:', sp.N(roots[0], 12) if roots else None)
    # imaginary axis
    Ri = sp.expand(R.as_expr().subs(z, sp.I*y))
    re_, im_ = Ri.as_real_imag(); N = sp.Poly(sp.expand((re_**2+im_**2-1).subs(y, sp.sqrt(u))), u)
    lowest = min(m[0] for m in N.monoms())
    Nq = sp.Poly(sp.cancel(N.as_expr()/u**lowest), u)
    pr = [r for r in Nq.real_roots() if r > 0]
    print('  |R(iy)|^2-1 = u^%d*(%s + ...); positive roots of cofactor:' % (lowest, Nq.eval(0)), [sp.N(sp.sqrt(r), 6) for r in pr])
