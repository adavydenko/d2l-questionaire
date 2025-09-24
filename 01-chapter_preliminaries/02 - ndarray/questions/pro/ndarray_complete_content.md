# 2.1. Data Manipulation - N-dimensional Arrays (Tensors)

## Introduction

In order to get anything done, we need some way to store and manipulate data. Generally, there are two important things we need to do with data: (i) acquire them; and (ii) process them once they are inside the computer. There is no point in acquiring data without some way to store it, so to start, let's get our hands dirty with n-dimensional arrays, which we also call **tensors**. 

If you already know the NumPy scientific computing package, this will be a breeze. For all modern deep learning frameworks, the **tensor class** (`ndarray` in MXNet, `Tensor` in PyTorch and TensorFlow) resembles NumPy's `ndarray`, with a few killer features added:

1. **Automatic differentiation support** - enabling gradient computation for neural networks
2. **GPU acceleration** - leveraging GPUs for numerical computation, whereas NumPy only runs on CPUs

These properties make neural networks both easy to code and fast to run.

## 2.1.1. Getting Started

A tensor represents a (possibly multidimensional) array of numerical values:
- **1-dimensional case**: A tensor is called a **vector**
- **2 dimensions**: A tensor is called a **matrix**
- **k > 2 dimensions**: We refer to the object as a kth-**order tensor**

### Framework Setup

Each framework has its own import structure:

**PyTorch:**
```python
import torch
```

**MXNet:**
```python
from mxnet import np, npx
npx.set_np()
```

**JAX:**
```python
import jax
from jax import numpy as jnp
```

**TensorFlow:**
```python
import tensorflow as tf
```

### Creating Tensors

#### 1. Creating Vectors with `arange(n)`

**PyTorch:**
```python
x = torch.arange(12, dtype=torch.float32)
x
# Output: tensor([ 0.,  1.,  2.,  3.,  4.,  5.,  6.,  7.,  8.,  9., 10., 11.])
```

**MXNet:**
```python
x = np.arange(12)
x
# Output: array([ 0.,  1.,  2.,  3.,  4.,  5.,  6.,  7.,  8.,  9., 10., 11.])
```

**JAX:**
```python
x = jnp.arange(12)
x
# Output: Array([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11], dtype=int32)
```

**TensorFlow:**
```python
x = tf.range(12, dtype=tf.float32)
x
# Output: <tf.Tensor: shape=(12,), dtype=float32, numpy=
#         array([ 0.,  1.,  2.,  3.,  4.,  5.,  6.,  7.,  8.,  9., 10., 11.],
#               dtype=float32)>
```

#### 2. Inspecting Tensor Properties

**Total number of elements:**

- PyTorch: `x.numel()` → `12`
- MXNet: `x.size` → `12`
- JAX: `x.size` → `12`
- TensorFlow: `tf.size(x)` → `<tf.Tensor: shape=(), dtype=int32, numpy=12>`

**Tensor shape:**

- PyTorch: `x.shape` → `torch.Size([12])`
- MXNet: `x.shape` → `(12,)`
- JAX: `x.shape` → `(12,)`
- TensorFlow: `x.shape` → `TensorShape([12])`

#### 3. Reshaping Tensors

Transform from (12,) to (3, 4):

**PyTorch:**
```python
X = x.reshape(3, 4)
X
# Output: tensor([[ 0.,  1.,  2.,  3.],
#                [ 4.,  5.,  6.,  7.],
#                [ 8.,  9., 10., 11.]])
```

**MXNet:**
```python
X = x.reshape(3, 4)
X
# Output: array([[ 0.,  1.,  2.,  3.],
#                [ 4.,  5.,  6.,  7.],
#                [ 8.,  9., 10., 11.]])
```

**JAX:**
```python
X = x.reshape(3, 4)
X
# Output: Array([[ 0,  1,  2,  3],
#                [ 4,  5,  6,  7],
#                [ 8,  9, 10, 11]], dtype=int32)
```

**TensorFlow:**
```python
X = tf.reshape(x, (3, 4))
X
# Output: <tf.Tensor: shape=(3, 4), dtype=float32, numpy=
#         array([[ 0.,  1.,  2.,  3.],
#                [ 4.,  5.,  6.,  7.],
#                [ 8.,  9., 10., 11.]], dtype=float32)>
```

**Note:** Use `-1` to automatically infer a dimension. For example: `x.reshape(-1, 4)` or `x.reshape(3, -1)`.

#### 4. Creating Special Tensors

**All Zeros:**

```python
# PyTorch
torch.zeros((2, 3, 4))

# MXNet
np.zeros((2, 3, 4))

# JAX
jnp.zeros((2, 3, 4))

# TensorFlow
tf.zeros((2, 3, 4))
```

All produce a 2×3×4 tensor filled with zeros.

**All Ones:**

```python
# PyTorch
torch.ones((2, 3, 4))

# MXNet
np.ones((2, 3, 4))

# JAX
jnp.ones((2, 3, 4))

# TensorFlow
tf.ones((2, 3, 4))
```

All produce a 2×3×4 tensor filled with ones.

**Random Values (Standard Gaussian Distribution):**

**PyTorch:**
```python
torch.randn(3, 4)
# Output: tensor([[ 0.1351, -0.9099, -0.2028,  2.1937],
#                [-0.3200, -0.7545,  0.8086, -1.8730],
#                [ 0.3929,  0.4931,  0.9114, -0.7072]])
```

**MXNet:**
```python
np.random.normal(0, 1, size=(3, 4))
```

**JAX:**
```python
# JAX random functions require a key to be specified
# Feeding the same key to a random function will always result in the same sample
jax.random.normal(jax.random.PRNGKey(0), (3, 4))
```

**TensorFlow:**
```python
tf.random.normal(shape=[3, 4])
```

#### 5. Creating from Lists

Construct tensor by supplying exact values:

**PyTorch:**
```python
torch.tensor([[2, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
```

**MXNet:**
```python
np.array([[2, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
```

**JAX:**
```python
jnp.array([[2, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
```

**TensorFlow:**
```python
tf.constant([[2, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
```

## 2.1.2. Indexing and Slicing

As with Python lists, we can access tensor elements by indexing (starting with 0). We can use negative indexing to access elements relative to the end of the list. We can access whole ranges of indices via slicing (e.g., `X[start:stop]`), where the returned value includes the first index (`start`) **but not the last** (`stop`).

When only one index (or slice) is specified for a kth-order tensor, it is applied along axis 0:
- `[-1]` selects the last row
- `[1:3]` selects the second and third rows

### Basic Indexing Examples

```python
X[-1], X[1:3]
# Returns: (last row, rows 1-2)
```

### Writing Elements

**PyTorch/MXNet (Mutable):**
```python
X[1, 2] = 17  # Modify element at position (1, 2)
X[:2, :] = 12  # Set first two rows to 12
```

**JAX (Immutable Arrays):**
```python
# JAX arrays are immutable, use .at for modifications
X_new_1 = X.at[1, 2].set(17)  # Create new array with modification
X_new_2 = X_new_1.at[:2, :].set(12)  # Set multiple elements
```

**TensorFlow (Variables for Mutability):**
```python
# Tensors are immutable, Variables are mutable containers
X_var = tf.Variable(X)
X_var[1, 2].assign(9)  # Assign single element
X_var[:2, :].assign(tf.ones(X_var[:2,:].shape, dtype=tf.float32) * 12)  # Assign multiple elements
```

**Important:** Gradients in TensorFlow do not flow backwards through `Variable` assignments.

## 2.1.3. Operations

Now we can begin to manipulate tensors with various mathematical operations. Among the most useful are **elementwise** operations.

### Elementwise Operations

#### Unary Operations

Elementwise operations apply a standard scalar operation to each element of a tensor.

**Example - Elementwise Exponentiation:**

```python
# PyTorch
torch.exp(x)

# MXNet
np.exp(x)

# JAX
jnp.exp(x)

# TensorFlow
tf.exp(x)
```

#### Binary Operations

Binary operations apply standard binary operators on each pair of corresponding elements from two tensors of the same shape.

**Standard Arithmetic Operations:**

```python
x = [1.0, 2, 4, 8]  # Example values
y = [2, 2, 2, 2]    # Example values

# Addition, subtraction, multiplication, division, exponentiation
x + y, x - y, x * y, x / y, x ** y
```

Results:
- Addition: `[3., 4., 6., 10.]`
- Subtraction: `[-1., 0., 2., 6.]`
- Multiplication: `[2., 4., 8., 16.]`
- Division: `[0.5, 1.0, 2.0, 4.0]`
- Exponentiation: `[1., 4., 16., 64.]`

All frameworks (PyTorch, MXNet, JAX, TensorFlow) support these operations with similar syntax.

### Concatenation

We can concatenate multiple tensors, stacking them end-to-end to form a larger one. We specify which axis to concatenate along:

**Examples:**

```python
X = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]  # 3×4 matrix
Y = [[2, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]]    # 3×4 matrix

# Concatenate along axis 0 (rows): results in 6×4 matrix
# Concatenate along axis 1 (columns): results in 3×8 matrix
```

**Framework-specific syntax:**

- **PyTorch:** `torch.cat((X, Y), dim=0)` or `torch.cat((X, Y), dim=1)`
- **MXNet:** `np.concatenate([X, Y], axis=0)` or `np.concatenate([X, Y], axis=1)`
- **JAX:** `jnp.concatenate((X, Y), axis=0)` or `jnp.concatenate((X, Y), axis=1)`
- **TensorFlow:** `tf.concat([X, Y], axis=0)` or `tf.concat([X, Y], axis=1)`

### Logical Operations

Logical operations create boolean tensors:

```python
X == Y  # Elementwise equality comparison
```

### Broadcasting

The **broadcasting mechanism** allows elementwise operations on tensors of different shapes by implicitly expanding dimensions. This enables operations between tensors that wouldn't normally be compatible due to shape differences.

## 2.1.4. Memory Management

Memory management is crucial in deep learning applications. In-place operations help avoid unnecessary memory allocation.

### In-place Operations

**PyTorch:**
```python
Y[:] = X + Y  # In-place assignment
X += Y        # In-place addition
```

**MXNet:**
```python
Y[:] = X + Y  # In-place assignment
X += Y        # In-place addition
```

**JAX:**
JAX arrays are immutable, so true in-place operations are not possible. All operations create new arrays.

**TensorFlow:**
Use `Variables` for mutable state and `tf.function` for optimization:
```python
X_var = tf.Variable(X)
X_var.assign_add(Y)  # In-place addition
```

### Memory Sharing Considerations

- **PyTorch:** Converting to/from NumPy typically shares memory
- **MXNet:** Similar memory sharing behavior to PyTorch
- **JAX:** Arrays are immutable; conversions typically create copies
- **TensorFlow:** Memory behavior depends on execution mode and variable types

## 2.1.5. Conversion Between Frameworks

### Converting to NumPy

All frameworks provide ways to convert tensors to NumPy arrays:

**PyTorch:**
```python
A = X.numpy()  # Shares memory (CPU tensors)
```

**MXNet:**
```python
A = X.asnumpy()  # Typically shares memory
```

**JAX:**
```python
A = np.asarray(X)  # Creates copy due to immutability
```

**TensorFlow:**
```python
A = X.numpy()  # Conversion to NumPy
```

### Converting from NumPy

**PyTorch:**
```python
B = torch.from_numpy(A)  # Often shares memory
```

**MXNet:**
```python
B = np.array(A)  # MXNet's NumPy-like interface
```

**JAX:**
```python
B = jnp.array(A)  # Creates JAX array
```

**TensorFlow:**
```python
B = tf.constant(A)  # Creates TensorFlow tensor
```

### Converting Scalars

Single-element tensors can be converted to Python scalars:

```python
a = torch.tensor([3.5])
a.item()    # Returns: 3.5
float(a)    # Returns: 3.5
int(a)      # Returns: 3
```

## Key Takeaways

1. **Tensors are fundamental** - n-dimensional arrays are the primary data structure for deep learning
2. **Framework similarities** - All major frameworks provide similar tensor operations with slight syntax differences
3. **Memory efficiency matters** - Use in-place operations when possible to optimize memory usage
4. **Mutability varies** - PyTorch and MXNet tensors are mutable, JAX arrays are immutable, TensorFlow uses Variables for mutable state
5. **Broadcasting enables flexible operations** - Operations between different-shaped tensors are possible through broadcasting
6. **Easy conversion** - Converting between frameworks and NumPy is straightforward
7. **GPU acceleration** - Unlike NumPy, tensor libraries support GPU computation for faster processing

## Additional Resources

- **Interactive Notebooks:** Available for all frameworks on Google Colab and SageMaker Studio Lab
- **Next Chapter:** [Linear Algebra](https://d2l.ai/chapter_preliminaries/linear-algebra.html)
- **Discussions:** Community discussions available on the D2L forum
- **Practice:** [Pandas data processing chapter](https://d2l.ai/chapter_preliminaries/pandas.html) for real-world data manipulation

This comprehensive coverage of n-dimensional arrays/tensors provides the foundation needed for effective data manipulation in deep learning applications.