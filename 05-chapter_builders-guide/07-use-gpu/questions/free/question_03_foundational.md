# Question 3: Foundational (Easy)

## Question Type: Fill-in-the-blank
**Difficulty Level:** Easy  
**Learning Objective:** Recall basic hardware and software requirements for GPU usage

## Question Text:
To use GPUs for deep learning, you need at least _______ NVIDIA GPU(s) and must install the _______ driver along with _______ software. The command _______ can be used to verify your graphics card information.

## Correct Answer:
To use GPUs for deep learning, you need at least **one** NVIDIA GPU(s) and must install the **NVIDIA** driver along with **CUDA** software. The command **nvidia-smi** can be used to verify your graphics card information.

## Detailed Explanation:
The basic requirements for GPU-accelerated deep learning are:
1. **Hardware**: At least one NVIDIA GPU (minimum requirement)
2. **Software**: 
   - NVIDIA driver (enables communication with the GPU)
   - CUDA (parallel computing platform and API)
3. **Verification**: The `nvidia-smi` command displays GPU information including driver version, CUDA version, memory usage, and temperature

Additionally, framework-specific GPU versions may need to be installed (e.g., `mxnet-cu100` for CUDA 10.0 compatibility).

## Estimated Time to Answer: 3 minutes

## Related Concepts/Topics:
- GPU hardware requirements
- Software dependencies
- System verification commands
- CUDA installation
