# Question 7 - Application (Medium)

## Question Details
- **Question Number:** 7
- **Difficulty Level:** Medium
- **Question Type:** Multi-step Problem Solving
- **Learning Objective:** Apply matrix operations to understand linear transformations and their geometric interpretations
- **Estimated Time:** 7 minutes

## Question

In computer graphics and computer vision, linear transformations are used extensively for operations like rotation, scaling, and translation of objects. You are working on a 2D graphics application.

**Given transformation matrices:**

**Rotation matrix** (90° counterclockwise): $\mathbf{R} = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}$

**Scaling matrix** (scale x by 2, y by 0.5): $\mathbf{S} = \begin{bmatrix} 2 & 0 \\ 0 & 0.5 \end{bmatrix}$

**Original points**: $\mathbf{P} = \begin{bmatrix} 1 & 3 & -2 \\ 2 & 1 & -1 \end{bmatrix}$ (3 points as columns)

**Your tasks:**

1. **Apply rotation first, then scaling**: Calculate the final positions of the three points after applying rotation followed by scaling. What is the combined transformation matrix?

2. **Apply scaling first, then rotation**: Calculate the final positions after scaling followed by rotation. What is this combined transformation matrix?

3. **Compare the results**: Are the final positions the same in both cases? Explain why or why not using matrix multiplication properties.

4. **Geometric interpretation**: Describe what happens geometrically in each case. Draw or describe the transformation of the point (1, 2).

5. **General principle**: If you have multiple transformation matrices $\mathbf{T}_1, \mathbf{T}_2, ..., \mathbf{T}_n$, what is the correct way to apply them in sequence to a set of points?

## Correct Answer

### 1. Rotation First, Then Scaling

**Step 1**: Apply rotation $\mathbf{R}$ to points $\mathbf{P}$
$$\mathbf{P}_{rotated} = \mathbf{R} \mathbf{P} = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix} \begin{bmatrix} 1 & 3 & -2 \\ 2 & 1 & -1 \end{bmatrix} = \begin{bmatrix} -2 & -1 & 1 \\ 1 & 3 & -2 \end{bmatrix}$$

**Step 2**: Apply scaling $\mathbf{S}$ to rotated points
$$\mathbf{P}_{final1} = \mathbf{S} \mathbf{P}_{rotated} = \begin{bmatrix} 2 & 0 \\ 0 & 0.5 \end{bmatrix} \begin{bmatrix} -2 & -1 & 1 \\ 1 & 3 & -2 \end{bmatrix} = \begin{bmatrix} -4 & -2 & 2 \\ 0.5 & 1.5 & -1 \end{bmatrix}$$

**Combined transformation matrix**:
$$\mathbf{T}_1 = \mathbf{S} \mathbf{R} = \begin{bmatrix} 2 & 0 \\ 0 & 0.5 \end{bmatrix} \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix} = \begin{bmatrix} 0 & -2 \\ 0.5 & 0 \end{bmatrix}$$

**Final points**: $(-4, 0.5)$, $(-2, 1.5)$, $(2, -1)$

### 2. Scaling First, Then Rotation

**Step 1**: Apply scaling $\mathbf{S}$ to points $\mathbf{P}$
$$\mathbf{P}_{scaled} = \mathbf{S} \mathbf{P} = \begin{bmatrix} 2 & 0 \\ 0 & 0.5 \end{bmatrix} \begin{bmatrix} 1 & 3 & -2 \\ 2 & 1 & -1 \end{bmatrix} = \begin{bmatrix} 2 & 6 & -4 \\ 1 & 0.5 & -0.5 \end{bmatrix}$$

**Step 2**: Apply rotation $\mathbf{R}$ to scaled points
$$\mathbf{P}_{final2} = \mathbf{R} \mathbf{P}_{scaled} = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix} \begin{bmatrix} 2 & 6 & -4 \\ 1 & 0.5 & -0.5 \end{bmatrix} = \begin{bmatrix} -1 & -0.5 & 0.5 \\ 2 & 6 & -4 \end{bmatrix}$$

**Combined transformation matrix**:
$$\mathbf{T}_2 = \mathbf{R} \mathbf{S} = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix} \begin{bmatrix} 2 & 0 \\ 0 & 0.5 \end{bmatrix} = \begin{bmatrix} 0 & -0.5 \\ 2 & 0 \end{bmatrix}$$

**Final points**: $(-1, 2)$, $(-0.5, 6)$, $(0.5, -4)$

### 3. Comparison of Results

**Results are NOT the same!**

**Case 1 (Rotate → Scale)**: $(-4, 0.5)$, $(-2, 1.5)$, $(2, -1)$
**Case 2 (Scale → Rotate)**: $(-1, 2)$, $(-0.5, 6)$, $(0.5, -4)$

**Why they differ**: Matrix multiplication is **not commutative**
- $\mathbf{S} \mathbf{R} \neq \mathbf{R} \mathbf{S}$ in general
- $\mathbf{T}_1 = \begin{bmatrix} 0 & -2 \\ 0.5 & 0 \end{bmatrix} \neq \mathbf{T}_2 = \begin{bmatrix} 0 & -0.5 \\ 2 & 0 \end{bmatrix}$

**Mathematical explanation**: 
Different operations affect the coordinate system differently:
- **Rotate then scale**: Rotation changes coordinate axes, then scaling affects the rotated axes
- **Scale then rotate**: Scaling affects original axes, then rotation rotates the scaled shape

### 4. Geometric Interpretation

**Point (1, 2) transformation example:**

**Case 1: Rotate → Scale**
1. **Rotation**: $(1, 2) \rightarrow (-2, 1)$ (90° counterclockwise)
2. **Scaling**: $(-2, 1) \rightarrow (-4, 0.5)$ (x×2, y×0.5)

**Case 2: Scale → Rotate**
1. **Scaling**: $(1, 2) \rightarrow (2, 1)$ (x×2, y×0.5)
2. **Rotation**: $(2, 1) \rightarrow (-1, 2)$ (90° counterclockwise)

**Visual interpretation**:
- **Case 1**: Rotate the original shape, then stretch/compress the rotated shape
- **Case 2**: Stretch/compress the original shape, then rotate the modified shape

**Effect on shape**:
- **Case 1**: The shape becomes wider in the x-direction after rotation (what was originally vertical becomes horizontal and gets stretched)
- **Case 2**: The original horizontal stretching gets rotated, creating a different final orientation

### 5. General Principle for Multiple Transformations

**Correct application**: For transformations $\mathbf{T}_1, \mathbf{T}_2, ..., \mathbf{T}_n$ applied in sequence:

$$\mathbf{P}_{final} = \mathbf{T}_n \mathbf{T}_{n-1} ... \mathbf{T}_2 \mathbf{T}_1 \mathbf{P}_{original}$$

**Key points**:
1. **Right-to-left order**: Last transformation applied goes leftmost in multiplication
2. **Matrix multiplication**: $(\mathbf{T}_n ... \mathbf{T}_1) \mathbf{P}$ - compute combined matrix first
3. **Efficiency**: Better to compute $\mathbf{T}_{combined} = \mathbf{T}_n ... \mathbf{T}_1$ once, then apply to all points

**Example with 3 transformations**:
```python
# Apply translate, then rotate, then scale
T_combined = T_scale @ T_rotate @ T_translate
points_final = T_combined @ points_original
```

**Why this order**:
- Matrix multiplication is associative: $\mathbf{A}(\mathbf{B}\mathbf{C}) = (\mathbf{A}\mathbf{B})\mathbf{C}$
- But not commutative: $\mathbf{A}\mathbf{B} \neq \mathbf{B}\mathbf{A}$
- Order matters for the geometric result!

## Related Concepts
- **Homogeneous coordinates**: Adding translation to linear transformations
- **Inverse transformations**: $\mathbf{T}^{-1}$ to undo transformations
- **Eigenvalues/eigenvectors**: Understanding transformation effects
- **3D transformations**: Extension to rotation matrices in 3D space
- **Computer graphics pipeline**: Model → View → Projection transformations
- **Neural networks**: Linear layers as learned transformations