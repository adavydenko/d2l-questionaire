# Use Gpu - Question 10

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

### Question 10: Multi-GPU Strategy Analysis
**Question Type:** Case Study Analysis  
**Difficulty Level:** Hard  
**Learning Objective:** Evaluate and design complex multi-GPU training strategies  
**Estimated Time:** 25 minutes  

**Scope note:** Advanced synthesis question drawing on material beyond a single chapter (distributed systems, interconnect topology, production ML infrastructure). Intended as a bonus or project question rather than a standard timed exam item. Assume NVLink within each server node and 100 Gb/s Ethernet between nodes unless stated otherwise; both pipeline-parallel and tensor-parallel hybrid answers are accepted (see Correct Answer).

**Question Text:**
A research team wants to train a 10B parameter language model using 8 GPUs (each with 24GB memory). The GPUs are connected via NVLink within each server node; nodes communicate over 100 Gb/s Ethernet. They're considering three approaches: (1) Data Parallel with gradient synchronization, (2) Model Parallel splitting layers across GPUs, (3) Hybrid approach combining both. Analyze each approach considering memory efficiency, communication overhead, and implementation complexity. Recommend the optimal strategy and justify your choice.

**Correct Answer:**
**Analysis of approaches:**

**Data Parallel:**
- Memory: Each GPU holds full model (requires ~40GB with optimizer states - won't fit)
- Communication: All-reduce gradients after each backward pass
- Complexity: Simple implementation, built-in PyTorch support
- Verdict: Infeasible due to memory constraints

**Model Parallel:**
- Memory: Distributes model across GPUs (~5GB per GPU), feasible
- Communication: Forward/backward activations between adjacent layers
- Complexity: High implementation complexity, requires careful layer placement
- Issues: Sequential execution limits GPU utilization, load balancing challenges

**Hybrid (Pipeline + Data Parallel):**
- Memory: Pipeline stages (2-4 GPUs) with data parallel replicas
- Communication: Both gradient synchronization and activation passing
- Complexity: Very high, requires sophisticated scheduling
- Benefits: Better GPU utilization through micro-batching

**Recommendation: Hybrid approach (two equally valid variants)**

*Variant A — Pipeline + Data Parallel (e.g., DeepSpeed / FairScale):*
- Use 2 pipeline stages across 4 GPUs each, with data-parallel replicas between the two stage groups, and micro-batching within each pipeline
- Better for bandwidth-limited inter-node setups (PCIe or slower NVLink)

*Variant B — Tensor + Data Parallel (e.g., Megatron-LM):*
- Split attention heads and MLP columns within each node (tensor parallelism), then replicate across nodes with data parallelism
- Better for high-bandwidth NVLink within a node, reduces pipeline-bubble overhead

Both variants enable the 10B model to fit in memory across 8 × 24 GB GPUs and are used in production. A correct answer recommending either variant, with sound justification, should receive full credit.

**Detailed Explanation:**
With 10B parameters, pure data parallel is impossible due to memory constraints (each GPU would need ~40 GB for weights + optimizer states). Naive model parallel enables training but sequential execution limits GPU utilization. The hybrid approach offers the best balance. Pipeline parallelism (Variant A) overlaps computation and communication via micro-batching and suits lower-bandwidth interconnects. Tensor parallelism (Variant B) splits individual weight matrices across GPUs within a node, eliminating pipeline bubbles at the cost of requiring high-bandwidth all-reduce within the node (NVLink). In practice, both strategies are used and the choice depends on interconnect topology; either answer is acceptable here.

**Related Concepts:** Distributed training, pipeline parallelism, gradient synchronization, memory scaling, communication patterns
