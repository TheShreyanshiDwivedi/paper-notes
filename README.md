# Paper Notes: Hardware, GPUs and AI Systems, Explained

Plain-language notes on the research papers behind modern chips, GPUs and AI systems. Each paper gets:

- a heading in the form **Research Paper — (paper name)**,
- a detailed **summary**: why the paper was written, the core idea, how it was tested, and why it still matters,
- **worked examples** with real numbers,
- a **small runnable experiment** so the idea isn't just theory,
- **limitations**, a **self-test**, a **glossary**, and a short **Hindi summary**.

I'm a B.Tech ECE student heading toward VLSI and GPU software. I write these to learn properly, and I hope they help other students who find the original papers hard to start with.

## Papers

| # | Paper | Area | Status |
|---|---|---|---|
| 01 | [Research Paper — Roofline: An Insightful Visual Performance Model](01-roofline/) (Williams, Waterman & Patterson, CACM 2009) | Architecture | ✅ Done |
| 02 | NVIDIA Tesla: A Unified Graphics and Computing Architecture (IEEE Micro 2008) | GPU | ⏳ Next |
| 03 | In-Datacenter Performance Analysis of a TPU (ISCA 2017) | Accelerators | Planned |
| 04 | Eyeriss: Energy-Efficient Reconfigurable Accelerator for DNNs (ISSCC 2016) | Accelerators | Planned |
| 05 | Instruction Sets Should Be Free: The Case for RISC-V (2014) | ISA | Planned |
| 06 | A New Golden Age for Computer Architecture (CACM 2019) | Architecture | Planned |
| 07 | Attention Is All You Need (NeurIPS 2017) | AI | Planned |
| 08 | Triton: An IL and Compiler for Tiled NN Computations (MAPL 2019) | GPU compilers | Planned |
| 09 | FlashAttention: Fast and Memory-Efficient Exact Attention (NeurIPS 2022) | GPU kernels | Planned |
| 10 | PagedAttention / vLLM (SOSP 2023) | LLM serving | Planned |
| 11 | FP8 Formats for Deep Learning (2022) | Number formats | Planned |
| 12 | GPTQ: Post-Training Quantization for GPTs (ICLR 2023) | Quantisation | Planned |
| 13 | Fast Inference via Speculative Decoding (ICML 2023) | LLM inference | Planned |
| 14 | LoRA: Low-Rank Adaptation of LLMs (ICLR 2022) | Fine-tuning | Planned |
| 15 | Chisel: Constructing Hardware in a Scala Embedded Language (DAC 2012) | HDL | Planned |
| 16 | Toward an Open-Source Digital Flow: OpenROAD (DAC 2019) | EDA | Planned |
| 17 | A Graph Placement Methodology for Fast Chip Design (Nature 2021) | ML for EDA | Planned |
| 18 | Assessment of RL for Macro Placement (ISPD 2023) | ML for EDA | Planned |
| 19 | VerilogEval: LLMs for Verilog Generation (ICCAD 2023) | LLM for HW | Planned |
| 20 | ChipNeMo: Domain-Adapted LLMs for Chip Design (2023) | LLM for HW | Planned |
| 21 | Retrieval-Augmented Generation (NeurIPS 2020) | AI systems | Planned |
| 22 | ReAct: Reasoning and Acting in LMs (ICLR 2023) | Agents | Planned |

The order goes roughly from foundations to applications: the roofline first, because nearly every later paper is about moving a kernel on it.

## Folder layout

```
NN-short-name/
  README.md      the notes
  code/          small experiments (Python unless the paper needs CUDA/Verilog)
  figures/       plots produced by the code
```

## How to use these notes

1. Skim the TL;DR, then read the original paper (link at the top of each note).
2. Come back to the notes for the parts that didn't click.
3. Run the code and change one thing.
4. Try the self-test without looking.

## Contributing

Found a mistake or a clearer way to explain something? Open an issue or a pull request. Corrections with a page or figure reference from the paper are most helpful.

## Licence

Notes and figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code: [MIT](LICENSE). The papers belong to their authors and publishers; this repo only links to them.
