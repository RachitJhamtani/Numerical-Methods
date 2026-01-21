import streamlit as st
import numpy as np
import math
import pandas as pd

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Numerical Methods Toolkit",
    page_icon="📐",
    layout="wide"
)

# =====================================================
# DARK MODE TOGGLE
# =====================================================
dark = st.sidebar.toggle("🌙 Dark Mode")

if dark:
    st.markdown("""
    <style>
    body { background-color: #0e1117; color: #fafafa; }
    .block-container { padding-top: 2rem; }
    </style>
    """, unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================
st.title("📐 Numerical Methods Toolkit")
st.caption("Advanced Numerical Analysis Tool with Visualization & Export")

st.divider()

# =====================================================
# UTILITIES
# =====================================================
def parse_function(expr):
    return lambda x: eval(expr, {
        "x": x,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "exp": math.exp
    })

def parse_matrix(txt):
    return np.array([list(map(float, r.split(","))) for r in txt.split(";")])

def parse_vector(txt):
    return np.array(list(map(float, txt.split(","))))

def export_buttons(df, name):
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "⬇ Download CSV",
            df.to_csv(index=False),
            file_name=f"{name}.csv",
            mime="text/csv"
        )
    with col2:
        st.download_button(
            "⬇ Download Excel",
            df.to_excel(index=False),
            file_name=f"{name}.xlsx"
        )

# =====================================================
# METHOD SELECTION
# =====================================================
method = st.selectbox(
    "Select Method",
    [
        "Secant Method",
        "False Position Method",
        "Newton Method",
        "Gauss-Seidel Method",
        "Jacobi Method",
        "Newton Divided Difference",
        "Newton Finite Difference (Derivative)"

    ]
)

left, right = st.columns([1, 1.4])

# =====================================================
# SECANT METHOD
# =====================================================
if method == "Secant Method":
    with left:
        st.subheader("Inputs")
        fx = st.text_input("f(x)", "x**3 - x - 2")
        x0 = st.number_input("x₀", value=1.0)
        x1 = st.number_input("x₁", value=2.0)
        tol = st.number_input("Tolerance", value=1e-6)
        it = st.number_input("Max Iterations", value=50)

        with st.expander("📘 Theory"):
            st.latex(r"x_{k+1} = x_k - f(x_k)\frac{x_k - x_{k-1}}{f(x_k)-f(x_{k-1})}")

    if st.button("▶ Run Secant"):
        f = parse_function(fx)
        rows, errors = [], []

        for k in range(1, int(it)+1):
            fx0, fx1 = f(x0), f(x1)
            if abs(fx1 - fx0) < 1e-12:
                break
            x2 = x1 - fx1 * (x1 - x0) / (fx1 - fx0)
            err = abs(x2 - x1)
            rows.append([k, x0, x1, x2, err])
            errors.append(err)
            if err < tol:
                break
            x0, x1 = x1, x2

        df = pd.DataFrame(rows, columns=["Iter", "x₀", "x₁", "x₂", "Error"])

        with right:
            st.subheader("Results")
            st.dataframe(df, use_container_width=True)
            export_buttons(df, "secant")

            st.subheader("Root Convergence")
            st.line_chart(errors)

# =====================================================
# FALSE POSITION
# =====================================================
if method == "False Position Method":
    with left:
        st.subheader("Inputs")
        fx = st.text_input("f(x)", "x - cos(x)")
        a = st.number_input("a", value=0.0)
        b = st.number_input("b", value=1.5)
        tol = st.number_input("Tolerance", value=1e-6)
        it = st.number_input("Max Iterations", value=50)

        with st.expander("📘 Theory"):
            st.latex(r"c = \frac{af(b) - bf(a)}{f(b)-f(a)}")

    if st.button("▶ Run False Position"):
        f = parse_function(fx)
        rows, errors = [], []

        fa, fb = f(a), f(b)
        if fa * fb >= 0:
            st.error("f(a) and f(b) must have opposite signs")
        else:
            c_prev = a
            for k in range(1, int(it)+1):
                c = (a*fb - b*fa)/(fb-fa)
                fc = f(c)
                err = abs(c - c_prev)
                rows.append([k, a, b, c, fc, err])
                errors.append(err)
                if abs(fc) < tol or err < tol:
                    break
                if fa * fc < 0:
                    b = c
                else:
                    a = c
                c_prev = c

            df = pd.DataFrame(rows, columns=["Iter","a","b","c","f(c)","Error"])

            with right:
                st.subheader("Results")
                st.dataframe(df, use_container_width=True)
                export_buttons(df, "false_position")
                st.subheader("Root Convergence")
                st.line_chart(errors)

# =====================================================
# GAUSS-SEIDEL
# =====================================================
if method == "Gauss-Seidel Method":
    with left:
        st.subheader("Inputs")
        A_txt = st.text_area("Matrix A", "4,1,-1,1;1,4,-1,-1;1,-1,5,1;1,-1,1,3")
        b_txt = st.text_area("Vector b", "-2,-1,0,1")
        tol = st.number_input("Tolerance", value=0.001)
        it = st.number_input("Max Iterations", value=20)

        with st.expander("📘 Theory"):
            st.latex(r"x_i^{(k)} = \frac{1}{a_{ii}}\left(b_i - \sum a_{ij}x_j^{(k)}\right)")

    if st.button("▶ Run Gauss-Seidel"):
        A = parse_matrix(A_txt)
        b = parse_vector(b_txt)
        x = np.zeros(len(b))
        rows, errors = [[0]+list(x)+["-"]], []

        for k in range(1, int(it)+1):
            x_old = x.copy()
            for i in range(len(b)):
                s1 = sum(A[i][j]*x[j] for j in range(i))
                s2 = sum(A[i][j]*x_old[j] for j in range(i+1,len(b)))
                x[i] = (b[i]-s1-s2)/A[i][i]
            err = abs((x[0]-x_old[0])/x[1]) if abs(x[1])>1e-12 else abs(x[0]-x_old[0])
            rows.append([k]+list(x)+[err])
            errors.append(err)
            if err < tol:
                break

        df = pd.DataFrame(rows, columns=["Iter","x1","x2","x3","x4","Error"])
        with right:
            st.subheader("Results")
            st.dataframe(df, use_container_width=True)
            export_buttons(df, "gauss_seidel")
            st.subheader("Error Convergence")
            st.line_chart(errors)

# =====================================================
# JACOBI
# =====================================================
if method == "Jacobi Method":
    with left:
        st.subheader("Inputs")
        A_txt = st.text_area("Matrix A", "4,1,-1,1;1,4,-1,-1;1,-1,5,1;1,-1,1,3")
        b_txt = st.text_area("Vector b", "-2,-1,0,1")
        tol = st.number_input("Tolerance", value=0.001)
        it = st.number_input("Max Iterations", value=20)

    if st.button("▶ Run Jacobi"):
        A = parse_matrix(A_txt)
        b = parse_vector(b_txt)
        x = np.zeros(len(b))
        rows, errors = [[0]+list(x)+["-"]], []

        for k in range(1, int(it)+1):
            x_new = np.zeros_like(x)
            for i in range(len(b)):
                s = sum(A[i][j]*x[j] for j in range(len(b)) if j!=i)
                x_new[i] = (b[i]-s)/A[i][i]
            err = np.linalg.norm(x_new-x,np.inf)
            rows.append([k]+list(x_new)+[err])
            errors.append(err)
            if err < tol:
                break
            x = x_new

        df = pd.DataFrame(rows, columns=["Iter","x1","x2","x3","x4","Error"])
        with right:
            st.subheader("Results")
            st.dataframe(df, use_container_width=True)
            export_buttons(df, "jacobi")
            st.subheader("Error Convergence")
            st.line_chart(errors)

# =====================================================
# NEWTON DIVIDED DIFFERENCE
# =====================================================
if method == "Newton Divided Difference":
    with left:
        st.subheader("Inputs")
        xs = st.text_input("x values", "-1,-0.5,0,0.5")
        ys = st.text_input("y values", "0.5403,0.8776,1,0.8776")
        x_eval = st.number_input("Evaluate at x", value=-0.3333333)

    if st.button("▶ Interpolate"):
        x = parse_vector(xs)
        y = parse_vector(ys)
        n = len(x)
        table = np.zeros((n,n))
        table[:,0] = y

        for j in range(1,n):
            for i in range(n-j):
                table[i][j] = (table[i+1][j-1]-table[i][j-1])/(x[i+j]-x[i])

        coeff = table[0]
        def poly(val):
            r = coeff[-1]
            for i in range(n-2,-1,-1):
                r = r*(val-x[i])+coeff[i]
            return r

        df = pd.DataFrame(table)
        with right:
            st.subheader("Divided Difference Table")
            st.dataframe(df, use_container_width=True)
            export_buttons(df, "divided_difference")
            st.success(f"P({x_eval}) = {poly(x_eval)}")


# ========================= NEWTON FINITE DIFFERENCE (DERIVATIVE) =========================

def newton_forward_derivative(x_points, y_points, order, at_point=0):
    n = len(x_points)
    h = x_points[1] - x_points[0]

    for i in range(n - 1):
        if abs((x_points[i+1] - x_points[i]) - h) > 1e-6:
            return {"success": False, "message": "x values must be equally spaced"}

    diff = [y_points.copy()]
    for k in range(1, n):
        diff.append([diff[k-1][i+1] - diff[k-1][i] for i in range(n-k)])

    if order >= n:
        return {"success": False, "message": "Order too high"}

    derivative = diff[order][0] / (h ** order)

    return {
        "success": True,
        "message": "Forward difference derivative computed",
        "derivative": derivative,
        "formula_used": r"\frac{\Delta^n y_0}{h^n}",
        "terms_used": [{"Δ^n y₀": diff[order][0]}],
        "difference_table": diff
    }


def newton_backward_derivative(x_points, y_points, order, at_point=0):
    n = len(x_points)
    h = x_points[1] - x_points[0]

    for i in range(n - 1):
        if abs((x_points[i+1] - x_points[i]) - h) > 1e-6:
            return {"success": False, "message": "x values must be equally spaced"}

    diff = [y_points.copy()]
    for k in range(1, n):
        diff.append([diff[k-1][i+1] - diff[k-1][i] for i in range(n-k)])

    if order >= n:
        return {"success": False, "message": "Order too high"}

    derivative = diff[order][-1] / (h ** order)

    return {
        "success": True,
        "message": "Backward difference derivative computed",
        "derivative": derivative,
        "formula_used": r"\frac{\nabla^n y_n}{h^n}",
        "terms_used": [{"∇^n yₙ": diff[order][-1]}],
        "difference_table": diff
    }


if method == "Newton Finite Difference (Derivative)":

    st.subheader("Newton Finite Difference – Numerical Differentiation")

    col1, col2 = st.columns(2)

    with col1:
        xs_txt = st.text_input("x values (comma separated)", "0,0.1,0.2,0.3,0.4")
        ys_txt = st.text_input("y values (comma separated)", "1,1.1052,1.2214,1.3499,1.4918")
        order = st.number_input("Derivative Order", min_value=1, max_value=5, value=1)
        method_type = st.selectbox("Method", ["Forward Difference", "Backward Difference"])
        at_point = st.number_input("Differentiate at x (optional)", value=0.0)

    with col2:
        with st.expander("📘 Theory"):
            st.latex(r"\text{Newton Finite Difference Differentiation}")
            st.latex(r"\frac{d^n y}{dx^n} = \frac{1}{h^n} \sum C_{k,n} \Delta^k y")

    if st.button("▶ Compute Derivative"):

        try:
            x_points = list(map(float, xs_txt.split(",")))
            y_points = list(map(float, ys_txt.split(",")))

            if method_type == "Forward Difference":
                result = newton_forward_derivative(
                    x_points=x_points,
                    y_points=y_points,
                    order=order,
                    at_point=at_point
                )
            else:
                result = newton_backward_derivative(
                    x_points=x_points,
                    y_points=y_points,
                    order=order,
                    at_point=at_point
                )

            if not result["success"]:
                st.error(result["message"])
            else:
                st.success(result["message"])

                # ===== RESULT =====
                st.metric(
                    label=f"{order} Order Derivative",
                    value=f"{result['derivative']:.10f}"
                )

                # ===== FORMULA =====
                st.subheader("Formula Used")
                st.latex(result["formula_used"])

                # ===== TERMS USED =====
                st.subheader("Terms Used in Calculation")
                terms_df = pd.DataFrame(result["terms_used"])
                st.dataframe(terms_df, use_container_width=True)

                # ===== DIFFERENCE TABLE =====
                st.subheader("Difference Table")
                diff_df = pd.DataFrame(result["difference_table"])
                st.dataframe(diff_df, use_container_width=True)

                # ===== EXPORT =====
                st.subheader("Export Results")
                export_buttons(terms_df, "newton_derivative_terms")

        except Exception as e:
            st.error(f"Error: {str(e)}")
