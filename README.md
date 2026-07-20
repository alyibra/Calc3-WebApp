# Calc3 WebApp

A symbolic computation web app for Multivariable Calculus, built with **Flask** and **SymPy**.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Flask](https://img.shields.io/badge/Flask-web-black)
![SymPy](https://img.shields.io/badge/SymPy-symbolic--math-orange)

## Table of Contents

- [Features](#features)
- [Input Syntax](#input-syntax)
- [How to Run](#how-to-run)
- [Project Structure](#project-structure)
- [Notes](#notes)
- [Known Limitations](#known-limitations)

## Features

| Tab | What it does |
|-----|-------------|
| **Cross Product** | Computes **A** × **B**, magnitude, and shows the determinant setup |
| **Dot / Angle** | Dot product, vector magnitudes, and angle θ between vectors |
| **Gradient** | ∇f for any scalar field f(x,y,z), showing each partial derivative |
| **Curl & Divergence** | ∇·**F** and ∇×**F** for a 3D vector field |
| **Conservative Field** | Checks if curl = 0 and computes scalar potential φ |
| **Line Integral** | Work done by a conservative field via FTC: W = φ(B) − φ(A) |
| **Critical Points** | Solves ∇f = 0 and classifies via second derivative test |
| **Double Integral (rect)** | ∬f dA over a rectangular region, iterated integration shown |
| **Double Integral (curves)** | ∬f dA where y runs between two functions of x |

## Input Syntax

All inputs use Python/SymPy expression syntax:

```
x**2        → x²
x*y         → xy
sqrt(x)     → √x
exp(x)      → eˣ
sin(x)      → sin(x)
pi          → π
```

## How to Run

### Requirements

```bash
pip install flask sympy
```

### Start the server

```bash
python app.py
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

## Project Structure

```
app.py
templates/
  └── index.html
README.md
```

## Notes

- All results are rendered as proper LaTeX math via MathJax
- Step-by-step derivations are shown for every computation
- The `Calc3WebApp` class in `app.py` is fully independent of Flask — it can be imported and used in scripts or tests
- SymPy's `solve()` for critical points returns only real solutions; complex critical points are filtered out
- `is_conservative()` checks all three curl components individually via `sympy.simplify`

## Known Limitations

- `critical_points_2d` may be slow on polynomials of degree > 4
- Scalar potential integration assumes the field is conservative — always check first
- Input uses Python syntax, not standard math notation (use `**` not `^` for powers)
