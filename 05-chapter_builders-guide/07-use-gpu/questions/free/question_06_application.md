# Question 6: Application (Medium)

## Question Type: Multiple Choice with Analysis
**Difficulty Level:** Medium  
**Learning Objective:** Apply knowledge of framework-specific GPU management approaches

## Question Text:
You need to create a tensor of shape (5, 3) filled with zeros on the first available GPU across different frameworks. Match each framework with its correct approach:

**Frameworks:** PyTorch, MXNet, JAX, TensorFlow

**Code Options:**
A) `torch.zeros(5, 3, device=try_gpu())`
B) `mx.nd.zeros((5, 3), ctx=try_gpu())`
C) `jax.device_put(jnp.zeros((5, 3)), try_gpu())`
D) `with tf.device(try_gpu()): X = tf.zeros((5, 3))`

Select the correct framework-code pairs:

1. PyTorch - A, MXNet - B, JAX - C, TensorFlow - D
2. PyTorch - B, MXNet - A, JAX - D, TensorFlow - C
3. PyTorch - A, MXNet - C, JAX - B, TensorFlow - D
4. PyTorch - D, MXNet - B, JAX - C, TensorFlow - A

## Correct Answer:
1. PyTorch - A, MXNet - B, JAX - C, TensorFlow - D

## Detailed Explanation:

**Correct Matching:**
- **PyTorch (A)**: `torch.zeros(5, 3, device=try_gpu())` - Uses the `device` parameter during tensor creation
- **MXNet (B)**: `mx.nd.zeros((5, 3), ctx=try_gpu())` - Uses MXNet's NDArray API with the `ctx` (context) parameter to specify device
- **JAX (C)**: `jax.device_put(jnp.zeros((5, 3)), try_gpu())` - Creates tensor then explicitly places it on device
- **TensorFlow (D)**: `with tf.device(try_gpu()): X = tf.zeros((5, 3))` - Uses `tf.device()` context manager with the device string returned by `try_gpu()` for tensor creation

**Why other options are incorrect:**
- Each framework has its own specific syntax for device management
- PyTorch uses `device=`, MXNet's NDArray API uses `ctx=`, JAX uses `device_put()`, TensorFlow uses context managers
- Mixing these approaches will result in syntax errors or unexpected behavior

**Key Framework Differences:**
- **PyTorch**: Direct device specification during creation
- **MXNet**: Context-based device management via `mx.nd` NDArray API
- **JAX**: Functional approach with explicit device placement
- **TensorFlow**: `tf.device()` context manager approach for device scoping, where `try_gpu()` returns a device string

## Estimated Time to Answer: 6-8 minutes

## Related Concepts/Topics:
- Framework-specific APIs
- Device specification methods
- Tensor creation patterns
- Cross-framework compatibility
- Device context management
