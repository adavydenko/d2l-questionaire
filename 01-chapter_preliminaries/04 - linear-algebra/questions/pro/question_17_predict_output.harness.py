# HARNESS for: question_17_predict_output.md (same folder)
# QUESTION-SHA256: f0ade8a8e58fdcacf196434bf061391e7d0b408b1af191881f9259548395e9ce
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness to verify claims in question_17_predict_output.md (pro, linear-algebra chapter).
Runs the question's code exactly and checks each claimed output value.
"""

import torch

# Set random seed as in the question (no randomness in this question, but keep it)
torch.manual_seed(123)

# Define tensors (exactly as in the question)
A = torch.tensor([[2.0, 1.0],
                  [0.0, 3.0]])

B = torch.tensor([[1.0, -1.0],
                  [2.0,  0.0]])

x = torch.tensor([1.0, 2.0])
y = torch.tensor([3.0, -1.0])

print(f"Initial shapes: A={A.shape}, B={B.shape}, x={x.shape}, y={y.shape}")

# Operation 1: Dot product
result_1 = torch.dot(x, y)
print(f"Operation 1 - torch.dot(x, y): {result_1}")

# Operation 2: Matrix multiplication
result_2 = torch.mm(A, B)
print(f"Operation 2 - torch.mm(A, B): {result_2}")

# Operation 3: Broadcasting addition
result_3 = A + x
print(f"Operation 3 - A + x: {result_3}")

# Operation 4: Matrix-vector multiplication
result_4 = torch.mv(A, x)
print(f"Operation 4 - torch.mv(A, x): {result_4}")

# Operation 5: Element-wise multiplication with broadcasting
result_5 = B * y.unsqueeze(0)
print(f"Operation 5 - B * y.unsqueeze(0): {result_5}")

# Operation 6: Frobenius norm
result_6 = torch.norm(A, p='fro')
print(f"Operation 6 - torch.norm(A, p='fro'): {result_6}")

# Operation 7: Sum with keepdims
result_7 = torch.sum(A, dim=1, keepdim=True)
print(f"Operation 7 - torch.sum(A, dim=1, keepdim=True): {result_7}")

# Operation 8: Cumulative sum
result_8 = torch.cumsum(A, dim=0)
print(f"Operation 8 - torch.cumsum(A, dim=0): {result_8}")

# Operation 9: Complex operation
temp = torch.mm(A, B)
result_9 = torch.norm(temp, p=1)
print(f"Operation 9 - torch.norm(torch.mm(A, B), p=1): {result_9}")

# Operation 10: Broadcasting with different shapes
result_10 = A * x.unsqueeze(1)
print(f"Operation 10 - A * x.unsqueeze(1): {result_10}")

# ---- Claim Verification ----
print("\n" + "="*60)
print("CLAIM VERIFICATION")
print("="*60)

mismatches = 0

# Claim 1: dot product = 1.0
claimed_1 = 1.0
actual_1 = result_1.item()
ok = abs(actual_1 - claimed_1) < 1e-4
print(f"Claim 1 - dot(x,y)=1.0: actual={actual_1:.4f} -> {'PASS' if ok else 'FAIL'}")
if not ok: mismatches += 1

# Claim 2: mm(A,B) = [[4,-2],[6,0]]
claimed_2 = torch.tensor([[4.0, -2.0], [6.0, 0.0]])
ok = torch.allclose(result_2, claimed_2, atol=1e-4)
print(f"Claim 2 - mm(A,B)=[[4,-2],[6,0]]: actual={result_2.tolist()} -> {'PASS' if ok else 'FAIL'}")
if not ok: mismatches += 1

# Claim 3: A + x = [[3,3],[1,5]]
claimed_3 = torch.tensor([[3.0, 3.0], [1.0, 5.0]])
ok = torch.allclose(result_3, claimed_3, atol=1e-4)
print(f"Claim 3 - A+x=[[3,3],[1,5]]: actual={result_3.tolist()} -> {'PASS' if ok else 'FAIL'}")
if not ok: mismatches += 1

# Claim 4: mv(A,x) = [4, 6]
claimed_4 = torch.tensor([4.0, 6.0])
ok = torch.allclose(result_4, claimed_4, atol=1e-4)
print(f"Claim 4 - mv(A,x)=[4,6]: actual={result_4.tolist()} -> {'PASS' if ok else 'FAIL'}")
if not ok: mismatches += 1

# Claim 5: B * y.unsqueeze(0) = [[3,1],[6,-0]]
claimed_5 = torch.tensor([[3.0, 1.0], [6.0, -0.0]])
ok = torch.allclose(result_5, claimed_5, atol=1e-4)
print(f"Claim 5 - B*y.unsqueeze(0)=[[3,1],[6,-0]]: actual={result_5.tolist()} -> {'PASS' if ok else 'FAIL'}")
if not ok: mismatches += 1

# Claim 6: norm(A, 'fro') = 3.7417
claimed_6 = 3.7417
actual_6 = result_6.item()
ok = abs(actual_6 - claimed_6) < 1e-3
print(f"Claim 6 - norm(A,'fro')=3.7417: actual={actual_6:.4f} -> {'PASS' if ok else 'FAIL'}")
if not ok: mismatches += 1

# Claim 7: sum(A, dim=1, keepdim=True) = [[3],[3]]
claimed_7 = torch.tensor([[3.0], [3.0]])
ok = torch.allclose(result_7, claimed_7, atol=1e-4)
print(f"Claim 7 - sum(A,dim=1,keepdim)=[[3],[3]]: actual={result_7.tolist()} -> {'PASS' if ok else 'FAIL'}")
if not ok: mismatches += 1

# Claim 8: cumsum(A, dim=0) = [[2,1],[2,4]]
claimed_8 = torch.tensor([[2.0, 1.0], [2.0, 4.0]])
ok = torch.allclose(result_8, claimed_8, atol=1e-4)
print(f"Claim 8 - cumsum(A,dim=0)=[[2,1],[2,4]]: actual={result_8.tolist()} -> {'PASS' if ok else 'FAIL'}")
if not ok: mismatches += 1

# Claim 9: norm(mm(A,B), p=1) = 12.0
claimed_9 = 12.0
actual_9 = result_9.item()
ok = abs(actual_9 - claimed_9) < 1e-4
print(f"Claim 9 - norm(mm(A,B),p=1)=12.0: actual={actual_9:.4f} -> {'PASS' if ok else 'FAIL'}")
if not ok: mismatches += 1

# Claim 10: A * x.unsqueeze(1) = [[2,1],[0,6]]
claimed_10 = torch.tensor([[2.0, 1.0], [0.0, 6.0]])
ok = torch.allclose(result_10, claimed_10, atol=1e-4)
print(f"Claim 10 - A*x.unsqueeze(1)=[[2,1],[0,6]]: actual={result_10.tolist()} -> {'PASS' if ok else 'FAIL'}")
if not ok: mismatches += 1

print("="*60)
print(f"Total mismatches: {mismatches} / 10")
if mismatches == 0:
    print("ALL CLAIMS VERIFIED")
else:
    print("SOME CLAIMS FAILED - review above")
