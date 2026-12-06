/* Single-candidate AVR lowering for every op of both paths: the ML path
 * (Input, Const, MatMul, Add, Relu, Requantize, Output -- the naive
 * baseline) and the DSP path (Window, BitReverse, FftButterfly, Magnitude,
 * PeakExtract, with counted loops). lower_op always produces exactly one real,
 * correct candidate per op, reading every input from SRAM and storing every
 * output to SRAM; it does not consult the reuse analysis. candidates.c adds
 * the one register-caching alternative (MatMul). The graph must have passed
 * ir_verify. */
#ifndef OPTIFINE_WORKLOAD_LOWER_H
#define OPTIFINE_WORKLOAD_LOWER_H

#include <stddef.h>
#include <stdint.h>

#include "optifine/workload/candidates.h"
#include "optifine/workload/reuse_analysis.h"
#include "optifine/backend/instr_buf.h"
#include "optifine/workload/sram_layout.h"
#include "optifine/backend/cost_model.h"
#include "optifine/workload/ir.h"

/* One-time, program-global initialization: `clr r2`. r2 is used as an
 * always-zero register for carry propagation in Requantize's wide
 * multiply (see lower_requantize.c) -- mul/muls/mulsu only ever write r0:r1, so r2
 * stays zero for the whole program once cleared here. Must be emitted
 * exactly once, before any op's lowering. */
int lower_init_zero_reg(const CostModel *cost_model, Candidate *out);

/* Pre-pass: evaluates the real forward pass for `demo_input` (the one
 * fixed, compile-time-known input this ML program actually runs) in
 * host int64 arithmetic, using the same fixed-point Requantize logic
 * lower_op's generated AVR code uses. Must be called once, before any
 * lower_op call, so a Requantize overflow is caught before any codegen is
 * emitted. Returns 0 if every Requantize stage stays within int8 range for
 * this input, non-zero (with an error already printed to stderr)
 * otherwise -- this project does not saturate at runtime, it refuses to
 * compile instead (see lower_requantize.c for why a static worst-case-over-all-inputs
 * bound is not used: it is mathematically infeasible to satisfy for
 * MinMax-calibrated per-tensor quantization on unbounded-support inputs). */
int lower_verify_demo_forward_pass(const IrGraph *graph, const int8_t *demo_input, size_t demo_input_len);

/* Lowers a single IrOp (graph->ops[op_id]) of a verified graph into exactly
 * one naive, correct Candidate. `reuse` is accepted for signature symmetry
 * with candidates_generate and ignored. `demo_input`/`demo_input_len` are
 * only read when graph->ops[op_id].kind == OP_INPUT.
 *
 * Returns 0 on success. Returns non-zero (with an error already printed to
 * stderr) when the embedded input's length does not match the Input tensor,
 * a Requantize scale ratio has no supported fixed-point multiplier (its shift
 * would fall outside [0, 40], lower_requantize.c), PeakExtract's selected[]
 * does not fit the DSP scratch arena, or memory runs out. Whether a
 * Requantize output fits int8 is not decided here: it is checked once, for
 * the one embedded input, by lower_verify_demo_forward_pass. */
int lower_op(const IrGraph *graph, size_t op_id,
             const SramLayout *layout, const ReuseAnalysis *reuse,
             const CostModel *cost_model,
             const int8_t *demo_input, size_t demo_input_len,
             Candidate *out);

/* Test-only seam for test_dsp_lower.c -- see lower_dsp.c's lower_fixed_mul_q15
 * comment. Not part of the codegen pipeline's real call path. */
int lower_fixed_mul_q15_test_hook(uint16_t a_addr, uint16_t b_addr, uint16_t out_addr,
                                   const CostModel *cost_model, Candidate *out);

/* The FFT's canonical twiddle table: DSP_TWIDDLE_ENTRIES (W^k, k < N/2)
 * Q15 real/imaginary pairs in program memory under DSP_TWIDDLE_LABEL. */
#define DSP_TWIDDLE_LABEL ".Ltw"
#define DSP_TWIDDLE_ENTRIES 32

/* Canonical Q15 twiddle, shared by the table emitter and the tests' oracle. */
void dsp_twiddle_q15(int k, int16_t *wr, int16_t *wi);
/* Emits the 32-entry canonical twiddle table as program-memory data. Must be
 * placed where control flow cannot reach it. */
void dsp_emit_twiddle_table(InstrBuf *buf);

int lower_fft_stage0_test_hook(const IrGraph *graph, size_t op_id,
                                const SramLayout *layout, const CostModel *cost_model,
                                Candidate *out);

/* Test seam: the end of a DSP program as one candidate -- the terminating
 * `break`, priced like any other instruction (1 cycle), then, only if the
 * graph has FFT stages, the canonical twiddle table they read through lpm.
 * Real programs get the same two pieces from codegen_emit_dsp_program (the
 * break) and the MIR backend's constant data (the table). The table must follow the
 * break so control flow can never reach it, and must be emitted exactly once
 * per assembly unit (EmitUnit refuses a second .Ltw). */
int lower_dsp_program_end(const IrGraph *graph, const CostModel *cost_model, Candidate *out);

/* FFT stages first_stage..last_stage (0-based, inclusive) followed by break
 * and the twiddle table, as one self-contained program. */
int lower_fft_stages_test_hook(const IrGraph *graph, int first_stage, int last_stage,
                               const SramLayout *layout, const CostModel *cost_model,
                               Candidate *out);

/* Test seam for OP_BIT_REVERSE's permutation (see lower_dsp.c). */
size_t dsp_bit_reverse_index_test_hook(size_t i, int bits);

#endif /* OPTIFINE_WORKLOAD_LOWER_H */
