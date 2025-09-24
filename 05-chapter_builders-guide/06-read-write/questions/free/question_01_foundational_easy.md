# Question 1: Foundational (Easy)

**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Test basic understanding of the fundamental purpose of file I/O in deep learning  
**Estimated Time:** 2 minutes

## Question:
What is the primary motivation for implementing file I/O operations in deep learning workflows?

A) To reduce memory consumption during model training  
B) To save trained models for deployment and create checkpoints during training  
C) To improve model accuracy through data persistence  
D) To enable parallel processing across multiple GPUs  

## Correct Answer:
B) To save trained models for deployment and create checkpoints during training

## Detailed Explanation:
**Correct Answer (B):** File I/O in deep learning serves two critical purposes:
1. **Model Deployment**: Saving trained models allows them to be deployed in production environments without retraining
2. **Checkpointing**: Periodically saving intermediate results during long training processes prevents data loss if training is interrupted

**Why other options are incorrect:**
- **A)** File I/O doesn't directly reduce memory consumption; it's about persistence, not memory management
- **C)** File I/O doesn't improve model accuracy; it preserves existing model state
- **D)** While file I/O may be used in distributed training, this isn't the primary motivation

## Related Concepts/Topics:
- Model persistence
- Checkpointing strategies
- Production deployment
- Training interruption recovery

## Reference to Material:
As stated in the chapter: "The main motivation highlighted is the need to save trained models for later deployment and to periodically save intermediate results (checkpointing) during long training processes to prevent data loss."