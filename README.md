# PUF Modelling

Machine learning-based modelling and cryptanalysis of **Arbiter Physically Unclonable Functions (PUFs)**. This project implements a custom kernel for response prediction via Kernel Ridge Regression and an inverse modelling technique to recover internal delay parameters from learned model weights.

## Background

A **Physically Unclonable Function (PUF)** is a hardware security primitive that exploits manufacturing process variations to produce unique, device-specific challenge–response pairs. **Arbiter PUFs** consist of parallel delay paths with configurable switch stages — the response bit is determined by which path signal arrives first.

This project tackles two key problems:

| Task | Description |
|------|-------------|
| **Response Prediction** | Given a set of challenge–response pairs, train a model that accurately predicts PUF responses to unseen challenges |
| **Delay Recovery** | Given a trained linear model of the PUF, reverse-engineer the internal stage delay parameters |

## Repository Structure

```
PUF_Modelling/
├── submit.py          # Core implementation (kernel + decode functions)
├── Final Report.pdf   # Detailed report with methodology, analysis, and results
└── README.md
```

## Method Overview

### 1. Custom Kernel for Response Prediction (`my_kernel`)

A composite kernel designed for Kernel Ridge Regression that captures the non-linear relationship between PUF challenges and responses:

$$K(x_1, z_1, x_2, z_2) = (x_1 \cdot x_2^T) \odot \text{poly}(z_1, z_2) + 1$$

where:
- $x_1, x_2$ — transformed feature matrices capturing challenge structure
- $z_1, z_2$ — auxiliary challenge representations
- $\text{poly}(\cdot)$ — degree-3 polynomial kernel with $\text{coef}_0 = 1$
- $\odot$ — element-wise (Hadamard) product

This kernel combines **linear interactions** in the challenge feature space with **polynomial non-linearities** in the auxiliary space, effectively modelling the multiplicative delay interactions in Arbiter PUFs.

### 2. Delay Parameter Recovery (`my_decode`)

Recovers the eight 32-dimensional internal delay vectors from a 1089-dimensional weight vector of a trained PUF linear model:

1. **Reshape** the weight vector into a 33×33 matrix
2. **Rank-1 factorization** via SVD to extract the two primary delay-difference vectors
3. **Pseudo-inverse solve** using a structured constraint matrix `A` to map delay-difference vectors back to individual stage delays
4. **Non-negativity projection** to enforce physically meaningful (non-negative) delay values
5. **Split** each delay vector into four 32-dimensional component vectors, yielding eight vectors total $(a, b, c, d, p, q, r, s)$

## Dependencies

- **Python 3.x**
- **NumPy** — matrix operations, SVD, linear algebra
- **scikit-learn** — polynomial kernel computation (`sklearn.metrics.pairwise.polynomial_kernel`)

Install dependencies:

```bash
pip install numpy scikit-learn
```

## Usage

The two core functions are designed to be invoked by an external evaluation harness:

```python
from submit import my_kernel, my_decode

# Response prediction: compute Gram matrix for Kernel Ridge Regression
K = my_kernel(X1, Z1, X2, Z2)

# Delay recovery: extract 8 delay vectors from a 1089-dim weight vector
a, b, c, d, p, q, r, s = my_decode(w)
```

### Parameters

**`my_kernel(X1, Z1, X2, Z2)`**
| Parameter | Shape | Description |
|-----------|-------|-------------|
| `X1` | `(n, d)` | Feature matrix for first set of challenges |
| `Z1` | `(n, d')` | Auxiliary representation for first set |
| `X2` | `(m, d)` | Feature matrix for second set of challenges |
| `Z2` | `(m, d')` | Auxiliary representation for second set |
| **Returns** | `(n, m)` | Kernel Gram matrix |

**`my_decode(w)`**
| Parameter | Shape | Description |
|-----------|-------|-------------|
| `w` | `(1089,)` | Learned weight vector (1088 weights + 1 bias) |
| **Returns** | 8 × `(32,)` | Eight delay vectors `(a, b, c, d, p, q, r, s)` |

## Report

See [`Final Report.pdf`](Final%20Report.pdf) for the complete writeup including:
- Theoretical foundation of Arbiter PUF modelling
- Kernel design rationale and derivation
- Delay recovery methodology
- Experimental results and performance analysis

## License

This project is for academic/research purposes.
