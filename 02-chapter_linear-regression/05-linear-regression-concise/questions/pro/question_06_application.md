# Question 6: Application (Medium)

## Question Type
**Comparative Analysis Problem**

## Difficulty Level
**Medium**

## Learning Objective
Students will be able to compare different framework implementations and understand the trade-offs between various deep learning frameworks.

## Estimated Time
**12-15 minutes**

## Question Text
Your team is deciding which deep learning framework to use for a large-scale linear regression project. You have implementations ready in PyTorch, TensorFlow, and JAX. Analyze the following code snippets and answer the questions below.

**PyTorch Implementation:**
```python
class LinearRegression(nn.Module):
    def __init__(self, lr):
        super().__init__()
        self.lr = lr
        self.net = nn.LazyLinear(1)
        
    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), self.lr)
```

**TensorFlow Implementation:**
```python
class LinearRegression(tf.keras.Model):
    def __init__(self, lr):
        super().__init__()
        self.lr = lr
        initializer = tf.initializers.RandomNormal(stddev=0.01)
        self.net = tf.keras.layers.Dense(1, kernel_initializer=initializer)
        
    def configure_optimizers(self):
        return tf.keras.optimizers.SGD(self.lr)
```

**JAX Implementation:**
```python
class LinearRegression(nn.Module):
    lr: float
    def setup(self):
        self.net = nn.Dense(1, kernel_init=nn.initializers.normal(0.01))
        
    def configure_optimizers(self):
        return optax.sgd(self.lr)
```

**Part A (5 points):** Compare the initialization approaches across the three frameworks. What are the key differences and why might they matter for reproducibility?

**Part B (4 points):** For a project requiring deployment on both CPUs and GPUs with potential for distributed training, rank these three frameworks **solely on the following two criteria** (weight them equally): (1) maturity and breadth of built-in distributed training support (e.g., data-parallel and model-parallel APIs), and (2) availability of production deployment tooling (e.g., model serving, edge export). Justify each ranking position with one concrete feature or tool from the framework that supports your score on these two criteria.

**Part C (3 points):** If you needed to modify the loss function to use a custom weighted MSE (where different samples have different importance weights), which framework would be easiest to work with and why?

## Expected Answer

### Part A (5 points)

**Initialization Comparison:**

**PyTorch (`nn.LazyLinear`):**
- **Lazy initialization:** Parameters created only when first data passes through
- **Default initialization:** Uses PyTorch's default initialization (typically Xavier/Kaiming)
- **Explicit control:** No explicit initialization shown, relies on framework defaults
- **Reproducibility:** Requires setting random seeds before model creation and first forward pass

**TensorFlow (`tf.keras.layers.Dense`):**
- **Explicit initialization:** Uses `tf.initializers.RandomNormal(stddev=0.01)` 
- **Immediate creation:** Parameters initialized at layer creation time
- **Standardized approach:** Follows Keras conventions
- **Reproducibility:** Controlled by `tf.random.set_seed()` and explicit initializer parameters

**JAX (`nn.Dense` with Flax):**
- **Functional approach:** Uses `kernel_init=nn.initializers.normal(0.01)`
- **Immutable parameters:** Parameters are managed functionally, not as mutable state
- **Explicit specification:** Clear initialization strategy defined
- **Reproducibility:** Controlled via JAX's PRNG keys system

**Key Differences for Reproducibility:**
1. **Control level:** TensorFlow and JAX provide explicit initialization, PyTorch uses defaults
2. **Timing:** PyTorch lazy init depends on first forward pass timing
3. **Random seed management:** Each framework has different seeding mechanisms
4. **Parameter management:** JAX functional approach vs. imperative approaches

### Part B (4 points)

**Ranking on the two specified criteria (distributed-training maturity and production deployment tooling):**

**1st Place: PyTorch**
- **Distributed training:** `torch.nn.parallel.DistributedDataParallel` (DDP) and `FullyShardedDataParallel` (FSDP) are well-documented, widely adopted, and battle-tested in large-scale production; the ecosystem includes Horovod and DeepSpeed integration.
- **Deployment tooling:** TorchServe, TorchScript, and ONNX export provide a direct path from training to CPU/GPU serving.

**2nd Place: TensorFlow**
- **Distributed training:** `tf.distribute.MirroredStrategy`, `MultiWorkerMirroredStrategy`, and `ParameterServerStrategy` cover the main distributed patterns and are stable.
- **Deployment tooling:** TensorFlow Serving and TensorFlow Lite offer mature server-side and edge deployment, respectively.

**3rd Place: JAX**
- **Distributed training:** `jax.pmap` and `jax.experimental.mesh_utils` exist but are lower-level and require more manual orchestration; the ecosystem of high-level distributed wrappers (e.g., Orbax, T5X) is less mature than PyTorch/TF equivalents.
- **Deployment tooling:** No canonical serving framework equivalent to TorchServe or TF Serving; deployment typically requires exporting via XLA compilation or wrapping in a custom server.

**Scoring note:** Answers that provide a different ranking must cite concrete features from the two stated criteria to receive full credit; general impressions or overall ecosystem reputation are not sufficient.

### Part C (3 points)

**Easiest Framework: PyTorch**

**Reasoning:**

**PyTorch Advantages:**
```python
class WeightedMSELoss(nn.Module):
    def forward(self, y_hat, y, weights):
        squared_diff = (y_hat - y) ** 2
        weighted_loss = squared_diff * weights
        return torch.mean(weighted_loss)

# Easy to integrate
def loss(self, y_hat, y, sample_weights):
    fn = WeightedMSELoss()
    return fn(y_hat, y, sample_weights)
```

**Why PyTorch is easiest:**
1. **Imperative execution:** Can modify loss computation dynamically
2. **Simple tensor operations:** Direct manipulation of tensors in loss function
3. **Flexible forward pass:** Easy to pass additional parameters like weights
4. **Debugging friendly:** Can print intermediate values and inspect gradients

**TensorFlow considerations:**
- Requires understanding of Keras custom loss functions
- Graph execution can make debugging harder
- More boilerplate for custom implementations

**JAX considerations:**
- Functional approach requires more careful state management
- Loss function needs to be compatible with JAX transformations
- Less intuitive for developers familiar with imperative programming

## Grading Rubric

**Part A (5 points):**
- 2 points: Accurate comparison of initialization approaches
- 2 points: Understanding of reproducibility implications
- 1 point: Framework-specific details

**Part B (4 points):**
- 1 point each for reasonable ranking with justification
- 1 point: Understanding of deployment considerations

**Part C (3 points):**
- 1 point: Framework selection
- 2 points: Clear justification with technical reasoning

## Related Concepts
- Deep learning framework comparison
- Model initialization strategies  
- Distributed training architectures
- Custom loss function implementation
- Production deployment considerations

## Reference to Material
Based on the multi-framework implementations shown in sections 3.5.1-3.5.3 covering PyTorch, MXNet, JAX, and TensorFlow.
