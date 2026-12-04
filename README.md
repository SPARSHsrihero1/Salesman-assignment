# Travelling Salesman Problem (TSP) using Dynamic Programming
### DAA End-Semester Assignment — UPES, School of Computer Science
> **Student:** Sparsh Srivastava | **SAP ID:** 590022251 | **Batch:** B17 | **Course:** CSEG3053

---

## Animation Preview
Interactive step-by-step visualization of the **Held-Karp Bitmask Dynamic Programming** algorithm for the Travelling Salesman Problem.

| Frame 1 — Initial State | Frame 2 — Base Cases |
|:---:|:---:|
| ![Frame 1](figures/frame1.png) | ![Frame 2](figures/frame2.png) |

| Frame 3 — Subset Computation | Frame 4 — Optimal Tour |
|:---:|:---:|
| ![Frame 3](figures/frame3.png) | ![Frame 4](figures/frame4.png) |

## How to Run
```bash
git clone https://github.com/SPARSHsrihero1/Salesman-assignment.git
cd Salesman-assignment
pip install -r requirements.txt
python animation.py
```

## Controls
- **Next / Prev / Reset**: Step forward, backward, or restart the DP table construction.
- **4-City (Classic) / 5-City (Extended)**: Switch between sample graphs.
