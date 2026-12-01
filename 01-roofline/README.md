# Research Paper — Roofline: An Insightful Visual Performance Model for Multicore Architectures

> **Paper:** *Roofline: An Insightful Visual Performance Model for Multicore Architectures*
> **Authors:** Samuel Williams, Andrew Waterman, David Patterson (University of California, Berkeley)
> **Published in:** *Communications of the ACM*, Vol. 52, No. 4, April 2009
> **DOI:** [10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785)
> **Series:** Paper 01 of [paper-notes](../README.md)

**Read time:** about 1 hour for the paper, 2 hours with these notes and the code.
**Why read it first:** every GPU, CUDA, accelerator or VLSI performance discussion uses this picture. Most of the later papers in this series (FlashAttention, TPU, Eyeriss, FP8) only make sense once you can place a kernel on a roofline.

---

## Summary

### The one-line idea

A program can't run faster than the slower of two limits:

1. how fast the chip can **compute** (peak FLOP/s), and
2. how fast it can be **fed data** from memory (bandwidth × how much work you do per byte).

```
attainable FLOP/s = min( peak FLOP/s ,  peak memory bandwidth × operational intensity )
```

Plotted on log-log axes, this looks like a **roof**: a slanted line (memory-bound region) that meets a flat line (compute-bound region). Put your kernel on the x-axis by its operational intensity, look up, and you know its speed limit and which resource you're up against.

![A100 roofline](figures/a100-roofline.png)

### Why the paper was written

Around 2005 the computer industry hit the "power wall": clock speeds stopped rising because faster clocks made chips too hot. Instead of one faster core, vendors started putting **many cores** on a chip, and they did it in very different ways. Intel and AMD used a few large out-of-order x86 cores with big caches. Sun's Niagara used many simple cores, each running many threads to hide memory latency. IBM's Cell used small "SPE" cores with software-managed local stores instead of caches.

This left programmers, compiler writers and chip architects with a hard problem. The same piece of code could be fast on one machine and slow on another, and there was no simple way to know **why**, or what to try next. Cycle-accurate simulators give precise answers but are slow and hide the reasoning. Statistical performance models need a lot of data and don't explain anything. The authors wanted something in between: a model **simple enough to draw on a whiteboard** but **accurate enough to guide real optimisation**.

### The model in plain words

The authors noticed that, for most scientific and engineering programs of the time, **off-chip memory bandwidth** was the resource most likely to run out. So the model tracks just two numbers for the machine and one for the program:

- **Machine:** peak floating-point performance (GFLOP/s) and peak sustainable **DRAM bandwidth** (GB/s, measured with a STREAM-style benchmark, not taken from the datasheet).
- **Program (kernel):** its **operational intensity**, the number of floating-point operations it performs for each byte of DRAM traffic.

The attainable performance is the minimum of "compute peak" and "bandwidth × intensity". That's the whole model. Its strength is that it's **visual**: every machine becomes one roofline graph, and every kernel becomes one vertical line on it.

### Operational intensity is the key concept

The paper deliberately says **operational** intensity, not *arithmetic* intensity. The bytes counted are those that actually travel between the caches and main memory, **after** the caches have done their job. That makes the number depend on both the algorithm and how well it uses the memory hierarchy:

- Some kernels have fixed, low intensity (vector add, sparse matrix-vector multiply). No trick will make them compute-bound on most machines.
- Some kernels can be pushed to high intensity by reorganising loops (dense matrix multiply with cache or shared-memory tiling).
- Some kernels' intensity grows with problem size (FFT grows roughly with the log of the size).

Because the bytes are counted after the caches, **cache blocking, array padding and avoiding unnecessary write traffic all move a kernel to the right** on the graph, even though the code does the same arithmetic.

### The ridge point: a measure of how hard a machine is to use

The point where the slanted roof meets the flat roof is the **ridge point**. It's the minimum operational intensity a kernel needs to reach the machine's peak compute speed.

- If the ridge point is **far to the left**, even low-intensity kernels can get close to peak: the machine is **easy to program well**.
- If the ridge point is **far to the right**, only a few kernels with very high data reuse can ever reach peak, and most code will be memory-bound: the machine is **hard to program well**, however impressive its peak FLOP/s looks.

The paper uses the ridge point to compare the four multicore designs and argues that architects should care about it as much as peak performance. This lesson is even more important today: GPU tensor cores have pushed ridge points to hundreds of FLOPs per byte.

### Ceilings: turning a graph into an optimisation guide

The roof is only reached by perfectly optimised code. The paper adds **ceilings**, lower lines under the roof, each showing the limit you're stuck at if you skip one optimisation:

- **Compute ceilings** (horizontal): not using all cores (thread-level parallelism), not keeping the pipeline full (instruction-level parallelism), not using SIMD units, not balancing multiplies and adds / not using fused multiply-add.
- **Bandwidth ceilings** (diagonal): no software prefetching, poor memory affinity on NUMA systems, non-unit-stride access patterns.
- **Intensity improvements** (moving right): reducing conflict and capacity cache misses so less data goes to DRAM.

To use it: find where your kernel sits, see which ceiling is directly above it, and do that optimisation first. Ceilings for optimisations that don't apply to your position can be ignored, which saves effort. The authors suggest ordering ceilings so the easiest or most likely optimisations sit lowest.

### How they tested it

The authors drew rooflines for four very different 2008-era multicore systems: **Intel Xeon (Clovertown)**, **AMD Opteron X4 (Barcelona)**, **Sun UltraSPARC T2+ (Niagara 2)** and the **IBM Cell blade (QS20)**. They then took four important scientific kernels, each heavily auto-tuned for every machine: **sparse matrix-vector multiply (SpMV)**, the **LBMHD** lattice-Boltzmann magnetohydrodynamics code, a **3-D stencil**, and a **3-D FFT**. These cover a range of operational intensities, from well below 0.25 FLOP/byte for SpMV up to between 1 and 2 for FFT.

Plotting the measured performance of these tuned kernels on each machine's roofline showed that:

- tuned performance landed **close to the roof or to a ceiling**, so the model's bound was realistic and the gap was explained by specific missing optimisations;
- the **same kernel** was memory-bound on one machine and closer to compute-bound on another, and the roofline made the reason obvious at a glance;
- machines with **high bandwidth relative to compute** (ridge point to the left) gave the best results on low-intensity kernels such as SpMV.

### Fallacies the paper answers

The paper ends by addressing common objections, such as that the model ignores caches (it doesn't: caches are captured through operational intensity), that it only applies to floating-point code (any "work" unit and any "traffic" level can be used), and that it's only for multicore CPUs. These answers explain why the model has outlived the machines it was first tested on.

### Why it still matters in 2026

The roofline is now built into everyday tools: **NVIDIA Nsight Compute** and **Intel Advisor** draw rooflines automatically, and the idea has been extended to **hierarchical rooflines** (L1, L2, HBM) and **instruction rooflines** for GPUs. AI hardware made it more relevant, not less:

- **Tensor cores** raise the compute roof enormously, but memory bandwidth grows much more slowly, so the ridge point keeps moving right and more of a model becomes memory-bound.
- **FlashAttention** is a roofline optimisation: it fuses attention so the big intermediate matrix never goes to memory, raising operational intensity.
- **Quantisation** (FP8, INT4) helps LLM inference mainly by cutting bytes per weight, which moves the kernel right.
- **Batching** in LLM serving turns matrix-vector products into matrix-matrix products, raising intensity.
- For **chip designers**, the ridge point answers a design question: how much on-chip memory and bandwidth must an accelerator have so its compute units aren't left idle?

### Key takeaways

1. Performance is bounded by **compute** or by **memory traffic**: always know which one applies.
2. **Operational intensity** (FLOPs per DRAM byte) decides which bound you hit, and good code can raise it.
3. The **ridge point** tells you how hard a machine is to use; lower is friendlier.
4. **Ceilings** turn the graph into a prioritised list of optimisations.
5. The model gives an **upper bound and a bottleneck**, not an exact prediction, and that's exactly why it's useful.

---

## 1. The problem the paper solves

In 2009, multicore chips were very different from one another: x86 with big caches, Sun's Niagara with many simple threads, IBM's Cell with software-managed local memory. Programmers and compiler writers had no simple way to answer:

- *How fast should my kernel run on this machine?*
- *Is it slow because of computation or memory?*
- *Which optimisation should I try next?*

Detailed simulators are accurate but slow and opaque. The authors wanted a model that is **bound-and-bottleneck**: it doesn't predict exact time, it gives an **upper bound** and points at the **bottleneck**.

## 2. Key idea: operational intensity

> **Operational intensity (OI)** = floating-point operations ÷ bytes of **DRAM** traffic.
> Unit: FLOP/byte.

Important detail: the bytes are the ones that cross between the caches and DRAM, *after* the caches have filtered the accesses. This is why the paper says *operational* intensity instead of *arithmetic* intensity (which usually counts every load the program issues). A good cache-blocking scheme raises OI without changing the FLOP count.

Worked examples (fp32, 4 bytes per number, perfect caching, from [`code/kernels.py`](code/kernels.py)):

| Kernel | FLOPs per element | Bytes per element | OI (FLOP/B) |
|---|---|---|---|
| Vector add `c = a + b` | 1 | 12 (read 2, write 1) | 0.083 |
| SAXPY `y = a·x + y` | 2 | 12 | 0.167 |
| Dot product | 2 | 8 | 0.25 |
| 7-point 3-D stencil | ~8 | ~8 | ~1 |
| GEMM, no reuse at all | 2 per FMA | 8 per FMA | 0.25 |
| GEMM, 16×16 tiles on chip | | | ≈ 4 |
| GEMM, 64×64 tiles | | | ≈ 16 |
| GEMM, perfect reuse, n = 4096 | 2n³ total | 12n² total | n/6 ≈ 683 |

The GEMM rows are the whole story of CUDA optimisation in one table: the **same maths** goes from OI 0.25 to OI ~683 depending only on how well you reuse data on-chip. Tiling with tile size *t* gives OI ≈ *t*/4 for fp32.

## 3. Drawing the roof

- **x-axis:** operational intensity (FLOP/byte), log scale.
- **y-axis:** attainable performance (GFLOP/s), log scale.
- **Slanted part:** `bandwidth × OI`. A line with slope 1 on log-log axes; its height is set by the memory bandwidth (measured with a STREAM-like benchmark, not the datasheet number).
- **Flat part:** peak FLOP/s.
- **Ridge point:** where they meet, at `OI = peak FLOP/s ÷ bandwidth`.

The **ridge point** is the single most useful number in the paper:

- A kernel with OI **left of the ridge** is **memory-bound**. Adding more ALUs, tensor cores or clock speed won't help. Reduce bytes moved.
- A kernel **right of the ridge** is **compute-bound**. Better vectorisation, FMAs and tensor cores help. Further reducing memory traffic doesn't.
- A machine with a ridge point far to the right is **hard to use well**: only kernels with very high OI reach its peak. The paper uses this to argue that a lower ridge point means an easier-to-program machine.

## 4. Ceilings: why you usually sit below the roof

The roof is the best case. The paper adds **ceilings**, lower lines that show the limit if you skip an optimisation. You can't break through a ceiling without doing the optimisation it represents.

**Compute ceilings** (flat lines below peak), for example:
- no thread-level parallelism (using only one core),
- no instruction-level parallelism (dependent instructions stall the pipeline),
- no SIMD / vector instructions,
- an unbalanced mix of multiplies and adds (no fused multiply-add).

**Memory ceilings** (slanted lines below the bandwidth roof), for example:
- no software prefetching,
- poor memory affinity on NUMA machines (threads reading memory attached to another socket),
- non-unit-stride access.

**Moving right along the x-axis** is the third kind of optimisation: raising OI itself by removing conflict and capacity cache misses (cache blocking, array padding) so fewer bytes reach DRAM.

So the model turns into a to-do list: find the ceiling directly above your kernel and apply that optimisation.

## 5. What the paper evaluates

**Four machines** with very different designs: Intel Xeon (Clovertown), AMD Opteron X4 (Barcelona), Sun UltraSPARC T2+ (Niagara 2), and the IBM Cell blade (QS20).

**Four kernels** from scientific computing (from the "seven dwarfs" list): sparse matrix-vector multiply (SpMV), the LBMHD lattice-Boltzmann code, a 3-D stencil, and 3-D FFT. Their OIs range from below 0.25 (SpMV) to between 1 and 2 (FFT).

Main findings:
- The roofline explains the measured performance of these kernels on all four machines, and the gap between a kernel and its roof is explained by the ceilings it hadn't broken through.
- Machines whose ridge point lies to the **left** (lots of bandwidth relative to compute) let low-OI kernels like SpMV come close to peak. Machines with a ridge point to the right leave those kernels memory-bound however well they're tuned.
- The paper ends with a "fallacies" section answering common objections to the model (for example that it ignores caches, or only applies to floating-point code). Read that section yourself; it's short and sharpens your understanding.

> I've kept per-machine numbers out of these notes on purpose. Look them up in the paper's figures, and don't quote numbers from memory.

## 6. Applying it to a modern GPU (A100)

Spec-sheet numbers for an NVIDIA A100 40 GB (dense, no sparsity; check the datasheet for your exact card):

| Resource | Peak | Ridge point (÷ 1,555 GB/s) |
|---|---|---|
| FP32 CUDA cores | 19.5 TFLOP/s | ≈ 12.5 FLOP/B |
| TF32 tensor cores | 156 TFLOP/s | ≈ 100 FLOP/B |
| FP16 tensor cores | 312 TFLOP/s | ≈ 200 FLOP/B |

What this tells you:

- **Tensor cores move the ridge far to the right.** A kernel needs ~200 FLOPs per byte to use them fully. Big matrix multiplies get there; almost nothing else does.
- **Softmax, LayerNorm, activation functions and element-wise ops have OI around 1 or less.** They're memory-bound and run at a tiny fraction of tensor-core peak.
- That's exactly why **FlashAttention** works: it doesn't reduce FLOPs, it **fuses** the attention steps so the big intermediate matrix never goes to HBM. Fewer bytes means higher OI, and the kernel moves right on the roofline. (Paper 09 in this series.)
- **Quantisation (FP8, INT4)** helps memory-bound LLM decoding mainly because each weight is fewer bytes, which raises OI. It also raises the compute roof on hardware with low-precision units.
- LLM **decode** (one token at a time, batch size 1) is a matrix-vector product: OI near 1 for fp16. That's why it's limited by bandwidth and why batching (raising OI) matters so much in serving systems like vLLM.

## 7. My experiment: a roofline for my own laptop

[`code/measure.py`](code/measure.py) measures a rough roofline with NumPy on an Apple M5 laptop (float32):

```
memory roof    :   117.3 GB/s   (streaming add, 3 x 256 MB arrays)
compute roof   :  2130.1 GFLOP/s (best float32 matmul)
ridge point    :    18.2 FLOP/byte
vector add     : OI 0.083  ->    9.78 GFLOP/s
dot product    : OI 0.250  ->   20.86 GFLOP/s
matmul n=64    : OI    10.7  ->   314.5 GFLOP/s
matmul n=256   : OI    42.7  ->  1513.7 GFLOP/s
matmul n=1024  : OI   170.7  ->  2102.4 GFLOP/s
matmul n=2048  : OI   341.3  ->  2130.1 GFLOP/s
matmul n=4096  : OI   682.7  ->  2068.5 GFLOP/s
```

![My machine](figures/my-machine.png)

What I read from it:

- **Vector add sits exactly on the slanted roof.** That's partly by construction (the bandwidth roof was measured with the same kernel), but it confirms the point: you can't make `c = a + b` faster with more compute. ~9.8 GFLOP/s on a chip that does 2,000+ GFLOP/s of matmul.
- **Dot product** is a little under its roof (~21 of ~29 GFLOP/s possible). The reduction adds a dependency chain, which is a compute-side ceiling showing up even in a memory-bound kernel.
- **Small matmuls (n = 64, 256) sit well below the roof** even though their OI is high. The roofline only bounds you; at small sizes, call overhead and not enough parallel work keep you under. Big matmuls reach the flat roof.
- The ridge point (~18 FLOP/B) means anything below ~18 FLOPs per byte is memory-bound on this machine.

Caveats: NumPy's matmul uses Apple's BLAS, which can use the matrix coprocessor, so this "peak" is "best attainable through NumPy", not the vendor peak. Timings for small sizes vary between runs. Byte counts assume ideal reuse.

Run it on your own machine:

```bash
cd 01-roofline/code
pip install numpy matplotlib
python kernels.py    # operational intensity table
python roofline.py   # A100 figure from spec numbers
python measure.py    # measures your machine (~30 s) and writes figures/my-machine.png
```

## 8. Limitations to keep in mind

- It's an **upper bound**, not a prediction. Being far below the roof tells you there's headroom, not how to get it.
- The basic model has **one memory level** (DRAM). Modern work uses **hierarchical rooflines** (L1, L2/shared memory, HBM) because a kernel can be bound by on-chip bandwidth too.
- It assumes computation and data movement **overlap** perfectly. Latency-bound code (pointer chasing, small kernels, launch overhead) sits below every roof for reasons the model doesn't show.
- It's built around FLOPs. For integer, branch-heavy or graph code you need a different "work" unit (the paper discusses this in its fallacies).
- Measuring OI exactly needs hardware counters (DRAM bytes). Hand counts like mine are estimates.

## 9. How this connects to my projects

- **CUDA GEMM project:** plot naive, shared-memory tiled and register-tiled versions on the GPU's roofline. Each optimisation should move the point right (higher OI) and up.
- **Nsight Compute** draws a roofline for every kernel automatically (the "GPU Speed Of Light Roofline Chart" section). After reading this paper, that chart makes sense.
- **Tiny Verilog GPU / NPU on FPGA:** compute the ridge point of your own design (MACs per cycle × clock ÷ memory bandwidth). It tells you how big the on-chip buffers must be for the array to be fully used.
- **Next papers:** TPU (a systolic array with a very high ridge point), Eyeriss (dataflow to cut data movement), FlashAttention (raising OI by fusion).

## 10. Self-test

1. A kernel does 2 FLOPs per 4-byte float it reads and writes nothing. What's its OI? *(0.5)*
2. On a GPU with 1 TB/s and 50 TFLOP/s, where is the ridge? Is a kernel with OI = 10 memory- or compute-bound? *(50 FLOP/B; memory-bound, max 10 TFLOP/s)*
3. Why does tiling raise operational intensity but not arithmetic intensity as the compiler sees it? *(Same loads in the code; fewer of them reach DRAM.)*
4. Why does fp16 GEMM have twice the OI of fp32 GEMM of the same size? *(Same FLOPs, half the bytes.)*
5. You add a second tensor core per SM. Which kernels speed up? *(Only those right of the old ridge point.)*

## 11. Glossary

| Term | Meaning |
|---|---|
| Operational intensity | FLOPs per byte of DRAM traffic |
| Ridge point | OI at which the memory roof meets the compute roof |
| Memory-bound | Limited by bandwidth; left of the ridge |
| Compute-bound | Limited by FLOP/s; right of the ridge |
| Ceiling | A lower roof that applies until a specific optimisation is done |
| STREAM | The standard benchmark for measuring sustainable memory bandwidth |
| FMA | Fused multiply-add: `a*b + c` as one instruction (counted as 2 FLOPs) |

## 12. हिंदी में सार (summary in Hindi)

**मूल विचार:** कोई भी प्रोग्राम दो सीमाओं में से छोटी सीमा से तेज़ नहीं चल सकता: (1) चिप की **गणना क्षमता** (peak FLOP/s) और (2) **मेमोरी बैंडविड्थ × परिचालन तीव्रता** (operational intensity, यानी मेमोरी से लाए गए प्रति बाइट पर कितनी गणनाएँ)। log-log ग्राफ़ पर यह एक "छत" (roof) जैसा दिखता है: पहले एक तिरछी रेखा (मेमोरी की सीमा) और फिर एक सपाट रेखा (गणना की सीमा)।

**यह पेपर क्यों लिखा गया:** 2005 के आसपास घड़ी की गति (clock speed) बढ़ना रुक गई, इसलिए कंपनियों ने एक चिप पर कई कोर लगाने शुरू किए, और हर कंपनी ने अलग तरीका अपनाया (Intel, AMD, Sun Niagara, IBM Cell)। प्रोग्रामरों के पास यह समझने का आसान तरीका नहीं था कि उनका कोड किसी मशीन पर धीमा क्यों है। रूफ़लाइन मॉडल इसका सरल, चित्र-आधारित उत्तर देता है।

**रिज पॉइंट (ridge point):** जहाँ तिरछी रेखा सपाट रेखा से मिलती है। इसके बाईं ओर के प्रोग्राम मेमोरी से सीमित (memory-bound) हैं, इन्हें तेज़ करने के लिए डेटा की आवाजाही घटानी होगी (tiling, fusion, कम बिट वाले नंबर)। दाईं ओर के प्रोग्राम गणना से सीमित (compute-bound) हैं, इनके लिए SIMD, FMA या tensor cores मदद करते हैं। जिस मशीन का रिज पॉइंट जितना दाईं ओर हो, उसका पूरा उपयोग करना उतना ही कठिन होता है।

**सीलिंग (ceilings):** छत के नीचे की रेखाएँ, जो बताती हैं कि कोई ख़ास optimisation (जैसे सभी कोर का उपयोग, SIMD, prefetching) न करने पर आप कहाँ अटके रहेंगे। इससे ग्राफ़ एक "क्या पहले सुधारें" की सूची बन जाता है।

**परीक्षण:** लेखकों ने चार अलग-अलग मल्टीकोर मशीनों पर चार वैज्ञानिक प्रोग्राम (SpMV, LBMHD, Stencil, 3-D FFT) चलाकर दिखाया कि मॉडल वास्तविक प्रदर्शन को अच्छी तरह समझाता है।

**आज का महत्व:** आज के GPU और AI चिप्स में tensor cores के कारण गणना क्षमता बहुत बढ़ गई है, पर मेमोरी बैंडविड्थ उतनी नहीं बढ़ी। इसलिए ज़्यादातर AI काम memory-bound हैं, और FlashAttention, quantisation (FP8, INT4) और batching जैसी तकनीकें असल में operational intensity बढ़ाने के तरीके हैं। सेमीकंडक्टर डिज़ाइन और भारत के सेमीकंडक्टर मिशन जैसे विषयों को समझने के लिए भी यह मूल अवधारणा है।

---

*Notes by Shreyanshi Dwivedi. Errors are mine; corrections welcome via issues or pull requests. Read the original paper for exact figures and numbers.*
