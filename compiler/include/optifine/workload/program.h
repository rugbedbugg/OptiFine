/* Emits whole programs for a verified workload graph. Every region goes
 * workload HIR -> MIR (hir_to_mir.h) -> AVR selection (avr_mir.h) ->
 * EmitUnit; each region builds only the MIR function it emits. Kernel ops
 * reach MIR as the candidate select_min_energy picked (a real cost-based
 * choice where candidates_generate returns more than one, a pass-through
 * otherwise). There is no locality or scheduling pass. Costs are accumulated
 * per HIR op, in graph order. */
#ifndef OPTIFINE_WORKLOAD_PROGRAM_H
#define OPTIFINE_WORKLOAD_PROGRAM_H

#include <stdint.h>
#include <stdio.h>

#include "optifine/workload/reuse_analysis.h"
#include "optifine/workload/sram_layout.h"
#include "optifine/backend/cost_model.h"
#include "optifine/backend/emit.h"
#include "optifine/workload/ir.h"

typedef struct {
    double prologue_energy_nj; /* OP_INPUT + OP_CONST loading, plus the one-time zero-register init */
    uint32_t prologue_cycles;
    double body_energy_nj;     /* everything else -- the actual inference computation */
    uint32_t body_cycles;
} ProgramCost;

typedef struct {
    double energy_nj;
    uint32_t cycles;
} ProgramRegionCost;

/* Emits the reusable one-time classifier setup: zero-register initialization
 * followed by OP_INPUT and OP_CONST operations. It does not emit complete-
 * program wrapper or termination instructions. */
int codegen_emit_initialization(const IrGraph *graph, const SramLayout *layout,
                                const ReuseAnalysis *reuse, const CostModel *cost_model,
                                const int8_t *demo_input, size_t demo_input_len,
                                int use_real_candidates,
                                EmitUnit *unit, FILE *out, ProgramRegionCost *out_cost);

/* Emits the reusable inference operations: every operation except OP_INPUT
 * and OP_CONST. It does not emit complete-program wrapper or termination
 * instructions.
 *
 * Both take the EmitUnit of the .s file being written, so labels stay unique
 * when a caller emits the two regions into one program (see emit.h). */
int codegen_emit_inference_body(const IrGraph *graph, const SramLayout *layout,
                                const ReuseAnalysis *reuse, const CostModel *cost_model,
                                const int8_t *demo_input, size_t demo_input_len,
                                int use_real_candidates,
                                EmitUnit *unit, FILE *out, ProgramRegionCost *out_cost);

/* Writes a complete AVR .s program for `graph` to `out`, wrapped with the
 * .arch/.section/_start:/break boilerplate. `demo_input`/`demo_input_len`
 * feed OP_INPUT (see codegen/lower.h). `use_real_candidates` selects the
 * kernel lowering: 0 takes lower_op's single candidate (the naive
 * baseline); 1 takes the cheapest of candidates_generate's candidates
 * (active-mode optimization). The final `break` is written by the epilogue and
 * not priced, so ProgramCost covers everything but that one cycle. Returns 0 on success, non-zero (with an error
 * already printed to stderr) if any op fails to lower. */
int codegen_emit_program(const IrGraph *graph, const SramLayout *layout,
                          const ReuseAnalysis *reuse, const CostModel *cost_model,
                          const int8_t *demo_input, size_t demo_input_len,
                          int use_real_candidates,
                          FILE *out, ProgramCost *out_cost);

/* Emits the graph's program-memory constant data (the DSP twiddle table) as
 * part of `unit`, for a program whose code ends elsewhere -- the periodic
 * wrapper places it after its interrupt handler's reti, where control never
 * falls. Writes nothing for a graph with no such data (every ML graph), so ML
 * output is unaffected. */
int codegen_emit_constant_data(const IrGraph *graph, const CostModel *cost_model,
                               EmitUnit *unit, FILE *out);

/* The DSP path's complete program (graph from dsp_build_pipeline): one
 * assembly unit holding the zero-register init, OP_INPUT (the samples,
 * embedded at compile time exactly as the ML path embeds its demo input) and
 * OP_CONST, then every remaining op in graph order, then the break and the
 * program-memory constants (the twiddle table).
 *
 * Unlike codegen_emit_program's ML epilogue, the break here is priced, so
 * initialization + body + termination is the whole executed region: the
 * number Avrora reports. There is no candidate diversity on the DSP path, so
 * every op takes lower_op's single candidate. */
typedef struct {
    ProgramRegionCost initialization; /* clr r2, OP_INPUT, OP_CONST */
    ProgramRegionCost body;           /* Window .. Output */
    ProgramRegionCost termination;    /* break (the table is data: no cycles) */
} DspProgramCost;

int codegen_emit_dsp_program(const IrGraph *graph, const SramLayout *layout,
                             const ReuseAnalysis *reuse, const CostModel *cost_model,
                             const int8_t *input_bytes, size_t input_len,
                             FILE *out, DspProgramCost *out_cost);

#endif /* OPTIFINE_WORKLOAD_PROGRAM_H */
