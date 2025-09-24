# Question 15: Fairness and Feedback Loops

**Type:** Scenario Analysis  
**Difficulty:** Medium  
**Learning Objective:** Understand ethical implications and feedback loops in ML systems  
**Estimated Time:** 6 minutes

## Question

A predictive policing system allocates patrol officers based on crime forecasts. The system exhibits the following pattern:
1. Areas with high crime predictions get more patrols
2. More patrols discover more crimes in these areas
3. Additional discovered crimes reinforce high crime predictions
4. The cycle continues, intensifying focus on the same neighborhoods

Analyze this scenario:
1. What type of problematic pattern is this?
2. How does this relate to distribution shift?
3. What are the ethical concerns?
4. Suggest mitigation strategies

## Answer

**Correct Answer:**

**1. Problematic Pattern: Runaway Feedback Loop**
- The model's predictions directly influence the data collection process
- Creates self-reinforcing bias that amplifies initial patterns
- System becomes increasingly confident about potentially flawed assumptions

**2. Relation to Distribution Shift:**
- **Initial state:** Model trained on historical crime data
- **Deployment effect:** Model's decisions change the environment
- **Result:** Future data distribution differs from training distribution
- This violates the assumption that training and deployment distributions are similar

**3. Ethical Concerns:**
- **Bias amplification:** Historical biases become increasingly entrenched
- **Community impact:** Over-policing of certain neighborhoods
- **Fairness:** Unequal treatment of different communities
- **Self-fulfilling prophecy:** Predictions create the reality they predict

**4. Mitigation Strategies:**
- **Randomized deployment:** Allocate some patrols randomly to break the loop
- **Bias monitoring:** Track deployment patterns and community impact
- **External validation:** Use independent crime reporting sources
- **Temporal analysis:** Monitor how predictions change patrol patterns
- **Community feedback:** Include community input in system evaluation

## Explanation

This example demonstrates how ML systems can create their own distribution shift through deployment effects. It highlights the importance of considering the broader socio-technical system, not just the predictive model.

## Related Concepts
- Algorithmic Fairness
- Feedback Systems
- Bias Amplification
- Socio-technical Systems