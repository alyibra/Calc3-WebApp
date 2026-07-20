from flask import Flask, render_template, request
import sympy as sp

app = Flask(__name__)

class Calc3WebApp:
    def __init__(self):
        self.x, self.y, self.z = sp.symbols('x y z', real=True)
        self.vars_3d = (self.x, self.y, self.z)

    @staticmethod
    def dot(u, v):
        return sum(ui * vi for ui, vi in zip(u, v))

    @staticmethod
    def cross(u, v):
        ux, uy, uz = u
        vx, vy, vz = v
        return (uy*vz - uz*vy, uz*vx - ux*vz, ux*vy - uy*vx)

    @staticmethod
    def magnitude(v):
        return sp.sqrt(sum(vi**2 for vi in v))

    def gradient(self, f):
        return tuple(sp.diff(f, var) for var in self.vars_3d)

    def divergence(self, F):
        Fx, Fy, Fz = F
        return sp.diff(Fx, self.x) + sp.diff(Fy, self.y) + sp.diff(Fz, self.z)

    def curl(self, F):
        Fx, Fy, Fz = F
        curl_x = sp.diff(Fz, self.y) - sp.diff(Fy, self.z)
        curl_y = sp.diff(Fx, self.z) - sp.diff(Fz, self.x)
        curl_z = sp.diff(Fy, self.x) - sp.diff(Fx, self.y)
        return (curl_x, curl_y, curl_z)

    def is_conservative(self, F):
        curl_F = self.curl(F)
        return all(sp.simplify(c) == 0 for c in curl_F)

    def scalar_potential(self, F):
        if not self.is_conservative(F):
            return None
        Fx, Fy, Fz = F
        phi = sp.integrate(Fx, self.x)
        phi += sp.integrate(Fy - sp.diff(phi, self.y), self.y)
        phi += sp.integrate(Fz - sp.diff(phi, self.z), self.z)
        return sp.simplify(phi)

    def line_integral_conservative(self, F, pointA, pointB):
        phi = self.scalar_potential(F)
        if phi is None:
            return None, None
        valA = phi.subs(dict(zip(self.vars_3d, pointA)))
        valB = phi.subs(dict(zip(self.vars_3d, pointB)))
        return phi, sp.simplify(valB - valA)

    def critical_points_2d(self, f):
        fx = sp.diff(f, self.x)
        fy = sp.diff(f, self.y)
        sols = sp.solve([fx, fy], (self.x, self.y), dict=True)
        real_sols = []
        for sol in sols:
            xv = sol.get(self.x)
            yv = sol.get(self.y)
            if xv is not None and yv is not None and xv.is_real and yv.is_real:
                real_sols.append((xv, yv))
        return real_sols

    def second_derivative_test(self, f, point):
        x0, y0 = point
        f_xx = sp.diff(f, self.x, 2)
        f_yy = sp.diff(f, self.y, 2)
        f_xy = sp.diff(f, self.x, self.y)
        D = f_xx * f_yy - f_xy**2
        D0 = D.subs({self.x: x0, self.y: y0})
        f_xx0 = f_xx.subs({self.x: x0, self.y: y0})
        disc_val = sp.simplify(D0)
        fxx_val = sp.simplify(f_xx0)
        if disc_val > 0:
            kind = "local minimum" if fxx_val > 0 else "local maximum"
        elif disc_val < 0:
            kind = "saddle point"
        else:
            kind = "inconclusive"
        return kind, disc_val, fxx_val

    def double_integral_rectangular(self, f, x_lim, y_lim):
        inner = sp.integrate(f, (self.y, y_lim[0], y_lim[1]))
        result = sp.integrate(inner, (self.x, x_lim[0], x_lim[1]))
        return sp.simplify(result), sp.simplify(inner)

    def double_integral_between_curves(self, f, x_lim, y_lower_func, y_upper_func):
        inner = sp.integrate(f, (self.y, y_lower_func, y_upper_func))
        result = sp.integrate(inner, (self.x, x_lim[0], x_lim[1]))
        return sp.simplify(result), sp.simplify(inner)


calc = Calc3WebApp()


_REAL_SYMS = {'x': sp.Symbol('x', real=True),
              'y': sp.Symbol('y', real=True),
              'z': sp.Symbol('z', real=True)}

def safe_sympify(s):
    """Parse expression using real-valued x, y, z symbols."""
    return sp.sympify(s, locals=_REAL_SYMS)


def to_latex(expr):
    try:
        return sp.latex(expr)
    except Exception:
        return str(expr)


def tuple_to_latex(t):
    parts = [sp.latex(c) for c in t]
    return r"\langle " + ", ".join(parts) + r" \rangle"


@app.route('/', methods=['GET', 'POST'])
def index():
    ctx = {}

    if request.method == 'POST':
        action = request.form.get('action')

        if action == 'cross':
            try:
                A = tuple(safe_sympify(request.form[k]) for k in ['a1','a2','a3'])
                B = tuple(safe_sympify(request.form[k]) for k in ['b1','b2','b3'])
                res = calc.cross(A, B)
                mag = calc.magnitude(res)
                ctx['cross'] = {
                    'result_latex': tuple_to_latex(res),
                    'result_str': str(res),
                    'mag_latex': to_latex(sp.simplify(mag)),
                    'steps': [
                        r"\mathbf{A} \times \mathbf{B} = \begin{vmatrix} \mathbf{i} & \mathbf{j} & \mathbf{k} \\ "
                        + f"{sp.latex(A[0])} & {sp.latex(A[1])} & {sp.latex(A[2])} \\\\ "
                        + f"{sp.latex(B[0])} & {sp.latex(B[1])} & {sp.latex(B[2])} "
                        + r"\end{vmatrix}",
                        r"= \left(" + sp.latex(res[0]) + r",\;" + sp.latex(res[1]) + r",\;" + sp.latex(res[2]) + r"\right)",
                    ]
                }
            except Exception as e:
                ctx['cross'] = {'error': str(e)}

        elif action == 'dot':
            try:
                A = tuple(safe_sympify(request.form[k]) for k in ['a1','a2','a3'])
                B = tuple(safe_sympify(request.form[k]) for k in ['b1','b2','b3'])
                dot_val = calc.dot(A, B)
                magA = calc.magnitude(A)
                magB = calc.magnitude(B)
                cos_theta = sp.simplify(dot_val / (magA * magB))
                angle = sp.acos(cos_theta)
                ctx['dot'] = {
                    'dot_latex': to_latex(dot_val),
                    'magA_latex': to_latex(sp.simplify(magA)),
                    'magB_latex': to_latex(sp.simplify(magB)),
                    'cos_latex': to_latex(cos_theta),
                    'angle_latex': to_latex(angle),
                    'steps': [
                        r"\mathbf{A} \cdot \mathbf{B} = " + sp.latex(A[0]) + r"\cdot" + sp.latex(B[0])
                        + r" + " + sp.latex(A[1]) + r"\cdot" + sp.latex(B[1])
                        + r" + " + sp.latex(A[2]) + r"\cdot" + sp.latex(B[2])
                        + r" = " + sp.latex(dot_val),
                        r"\cos\theta = \frac{\mathbf{A}\cdot\mathbf{B}}{|\mathbf{A}||\mathbf{B}|} = " + sp.latex(cos_theta),
                        r"\theta = \arccos\left(" + sp.latex(cos_theta) + r"\right) = " + sp.latex(angle),
                    ]
                }
            except Exception as e:
                ctx['dot'] = {'error': str(e)}

        elif action == 'grad':
            try:
                f_expr = safe_sympify(request.form['f'])
                grad = calc.gradient(f_expr)
                ctx['grad'] = {
                    'f_latex': to_latex(f_expr),
                    'result_latex': tuple_to_latex(grad),
                    'steps': [
                        r"\nabla f = \left\langle \frac{\partial f}{\partial x},\; \frac{\partial f}{\partial y},\; \frac{\partial f}{\partial z} \right\rangle",
                        r"\frac{\partial f}{\partial x} = " + sp.latex(grad[0]),
                        r"\frac{\partial f}{\partial y} = " + sp.latex(grad[1]),
                        r"\frac{\partial f}{\partial z} = " + sp.latex(grad[2]),
                    ]
                }
            except Exception as e:
                ctx['grad'] = {'error': str(e)}

        elif action == 'curl':
            try:
                P = safe_sympify(request.form['P'])
                Q = safe_sympify(request.form['Q'])
                R = safe_sympify(request.form['R'])
                F = (P, Q, R)
                div = calc.divergence(F)
                curl = calc.curl(F)
                ctx['curl'] = {
                    'div_latex': to_latex(sp.simplify(div)),
                    'curl_latex': tuple_to_latex([sp.simplify(c) for c in curl]),
                    'steps': [
                        r"\nabla \cdot \mathbf{F} = \frac{\partial P}{\partial x} + \frac{\partial Q}{\partial y} + \frac{\partial R}{\partial z} = " + sp.latex(sp.simplify(div)),
                        r"\nabla \times \mathbf{F} = \begin{vmatrix}\mathbf{i}&\mathbf{j}&\mathbf{k}\\\partial_x&\partial_y&\partial_z\\"
                        + sp.latex(P) + r"&" + sp.latex(Q) + r"&" + sp.latex(R) + r"\end{vmatrix}",
                    ]
                }
            except Exception as e:
                ctx['curl'] = {'error': str(e)}

        elif action == 'conservative':
            try:
                P = safe_sympify(request.form['P'])
                Q = safe_sympify(request.form['Q'])
                R = safe_sympify(request.form['R'])
                F = (P, Q, R)
                is_cons = calc.is_conservative(F)
                pot = calc.scalar_potential(F) if is_cons else None
                ctx['conservative'] = {
                    'is_cons': is_cons,
                    'potential_latex': to_latex(pot) if pot else None,
                    'steps': [
                        r"\mathbf{F} \text{ is conservative} \iff \nabla \times \mathbf{F} = \mathbf{0}",
                        ("✓ Curl is zero — field is conservative." if is_cons else "✗ Curl ≠ 0 — field is not conservative."),
                    ] + ([r"\varphi = " + sp.latex(pot) + r"\quad (\nabla\varphi = \mathbf{F})"] if pot else [])
                }
            except Exception as e:
                ctx['conservative'] = {'error': str(e)}

        elif action == 'lineint':
            try:
                P = safe_sympify(request.form['P'])
                Q = safe_sympify(request.form['Q'])
                R = safe_sympify(request.form['R'])
                F = (P, Q, R)
                A = tuple(safe_sympify(request.form[k]) for k in ['ax','ay','az'])
                B = tuple(safe_sympify(request.form[k]) for k in ['bx','by','bz'])
                phi, work = calc.line_integral_conservative(F, A, B)
                if work is None:
                    ctx['lineint'] = {'error': 'Field is not conservative — cannot use FTC for line integrals.'}
                else:
                    valA = phi.subs(dict(zip(calc.vars_3d, A)))
                    valB = phi.subs(dict(zip(calc.vars_3d, B)))
                    ctx['lineint'] = {
                        'phi_latex': to_latex(phi),
                        'work_latex': to_latex(work),
                        'steps': [
                            r"W = \int_C \mathbf{F}\cdot d\mathbf{r} = \varphi(B) - \varphi(A) \quad \text{(FTC for line integrals)}",
                            r"\varphi(x,y,z) = " + sp.latex(phi),
                            r"\varphi(B) = " + sp.latex(sp.simplify(valB)),
                            r"\varphi(A) = " + sp.latex(sp.simplify(valA)),
                            r"W = " + sp.latex(sp.simplify(valB)) + " - " + sp.latex(sp.simplify(valA)) + " = " + sp.latex(work),
                        ]
                    }
            except Exception as e:
                ctx['lineint'] = {'error': str(e)}

        elif action == 'critical':
            try:
                f_expr = safe_sympify(request.form['f'])
                points = calc.critical_points_2d(f_expr)
                classified = []
                fx = sp.diff(f_expr, calc.x)
                fy = sp.diff(f_expr, calc.y)
                for (x0, y0) in points:
                    kind, disc, fxx = calc.second_derivative_test(f_expr, (x0, y0))
                    fval = f_expr.subs({calc.x: x0, calc.y: y0})
                    classified.append({
                        'point': f"({sp.latex(x0)},\\; {sp.latex(y0)})",
                        'fval': sp.latex(sp.simplify(fval)),
                        'kind': kind,
                        'disc': sp.latex(disc),
                        'fxx': sp.latex(fxx),
                    })
                ctx['critical'] = {
                    'fx_latex': to_latex(fx),
                    'fy_latex': to_latex(fy),
                    'points': classified,
                    'steps': [
                        r"f_x = " + sp.latex(fx) + r" = 0",
                        r"f_y = " + sp.latex(fy) + r" = 0",
                        r"D = f_{xx}f_{yy} - (f_{xy})^2",
                        r"D > 0,\; f_{xx} > 0 \Rightarrow \text{local min};\quad D > 0,\; f_{xx} < 0 \Rightarrow \text{local max};\quad D < 0 \Rightarrow \text{saddle}",
                    ]
                }
            except Exception as e:
                ctx['critical'] = {'error': str(e)}

        elif action == 'doublerect':
            try:
                f_expr = safe_sympify(request.form['f'])
                x1 = safe_sympify(request.form['x1'])
                x2 = safe_sympify(request.form['x2'])
                y1 = safe_sympify(request.form['y1'])
                y2 = safe_sympify(request.form['y2'])
                result, inner = calc.double_integral_rectangular(f_expr, (x1, x2), (y1, y2))
                ctx['doublerect'] = {
                    'result_latex': to_latex(result),
                    'inner_latex': to_latex(inner),
                    'steps': [
                        r"\iint_R f\,dA = \int_{" + sp.latex(x1) + r"}^{" + sp.latex(x2) + r"} \int_{" + sp.latex(y1) + r"}^{" + sp.latex(y2) + r"} " + sp.latex(f_expr) + r"\; dy\; dx",
                        r"\text{Inner integral (over } y\text{)}: " + sp.latex(inner),
                        r"\text{Outer integral (over } x\text{)}: " + sp.latex(result),
                    ]
                }
            except Exception as e:
                ctx['doublerect'] = {'error': str(e)}

        elif action == 'doublecurve':
            try:
                f_expr = safe_sympify(request.form['f'])
                x1 = safe_sympify(request.form['x1'])
                x2 = safe_sympify(request.form['x2'])
                g1 = safe_sympify(request.form['g1'])
                g2 = safe_sympify(request.form['g2'])
                result, inner = calc.double_integral_between_curves(f_expr, (x1, x2), g1, g2)
                ctx['doublecurve'] = {
                    'result_latex': to_latex(result),
                    'inner_latex': to_latex(inner),
                    'steps': [
                        r"\iint_D f\,dA = \int_{" + sp.latex(x1) + r"}^{" + sp.latex(x2) + r"} \int_{" + sp.latex(g1) + r"}^{" + sp.latex(g2) + r"} " + sp.latex(f_expr) + r"\; dy\; dx",
                        r"\text{Inner integral}: " + sp.latex(inner),
                        r"\text{Result}: " + sp.latex(result),
                    ]
                }
            except Exception as e:
                ctx['doublecurve'] = {'error': str(e)}

    return render_template('index.html', **ctx)


if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)