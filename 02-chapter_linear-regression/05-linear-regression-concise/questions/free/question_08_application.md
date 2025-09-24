# Question 8: Parameter Evaluation

**Question Type:** Calculation Problem  
**Difficulty Level:** Medium  
**Learning Objective:** Apply knowledge of parameter comparison and evaluation methods

## Question Text

After training a linear regression model, you need to evaluate how well it learned the true parameters. Given:

- True parameters: w = [2.0, -3.4], b = 4.2
- Learned parameters: w_learned = [1.99, -3.38], b_learned = 4.23

1. Calculate the parameter errors (true - learned) for both weights and bias
2. Interpret these results - is this considered good parameter estimation?
3. Explain how you would access these learned parameters in PyTorch

## Correct Answer

**1. Parameter Errors:**
- Weight errors: w_error = [2.0 - 1.99, -3.4 - (-3.38)] = [0.01, -0.02]
- Bias error: b_error = 4.2 - 4.23 = -0.03

**2. Interpretation:**
These results indicate **excellent parameter estimation**:
- Weight errors are very small (0.01 and -0.02)
- Bias error is minimal (-0.03)
- All errors are much smaller than the parameter magnitudes
- Relative errors: ~0.5% for w[0], ~0.6% for w[1], ~0.7% for bias

**3. Parameter Access in PyTorch:**
```python
@d2l.add_to_class(LinearRegression)
def get_w_b(self):
    return (self.net.weight.data, self.net.bias.data)

w_learned, b_learned = model.get_w_b()
print(f'Weight error: {true_w - w_learned.reshape(true_w.shape)}')
print(f'Bias error: {true_b - b_learned}')
```

## Detailed Explanation

**Parameter Error Analysis:**
- **Absolute errors** show direct difference between true and learned values
- **Relative errors** (error/true_value) give better sense of accuracy
- Small relative errors (<5%) typically indicate good learning

**Why These Results Are Good:**
- Linear regression with sufficient data should recover true parameters closely
- Small errors suggest proper convergence and appropriate hyperparameters
- No systematic bias in errors (some positive, some negative)

**Framework-Specific Parameter Access:**
- **PyTorch:** `.weight.data` and `.bias.data` attributes
- **TensorFlow:** `.get_weights()` method returns list [weights, bias]
- **MXNet:** `.weight.data()` and `.bias.data()` methods
- **JAX:** Access through state.params dictionary structure

**Quality Assessment Guidelines:**
- Excellent: <1% relative error
- Good: 1-5% relative error  
- Acceptable: 5-10% relative error
- Poor: >10% relative error

## Estimated Time to Answer
5-6 minutes

## Related Concepts/Topics
- Model evaluation metrics
- Parameter recovery in linear models
- Framework-specific parameter access
- Numerical precision in optimization
- Model validation techniques
